# review-agent

本地代码审查 agent：读 git diff，找出改动中的正确性 bug。logic_api（逻辑与边界、接口约定）和 security_concurrency（安全、并发与资源泄漏）两个视角并行审查，每条候选再由 verifier 复核，模型用 DeepSeek（`deepseek-v4-pro`）。

设计文档：[docs/design.md](docs/design.md)

## 安装与运行

```bash
uv sync
# 在环境变量或当前目录的 .env 里设置 DEEPSEEK_API_KEY=...

uv run review                       # 工作区未提交的改动（相对 HEAD）
uv run review --staged              # 暂存区
uv run review main...HEAD           # 两个 ref 之间
uv run review --commit a1b2c3d      # 单个提交
uv run review --repo ../other-repo  # 审查别的仓库
uv run review --json                # 输出 JSON
uv run review --lens logic_api      # 只跑这个视角（默认两个都跑）
uv run review -v                    # 显示工具调用、被丢弃的候选和验证依据
uv run review --show-plausible      # 同时展示 verifier 判为“可能成立”的问题（默认不展示）
uv run review --log-file calls.jsonl  # 把每次模型调用记到文件里（格式见“跑评测”一节的调用日志）
```

退出码：0 = 没有 important 问题；1 = 有 important 问题；2 = 审查没能完成。

审查时会把 diff 和模型读到的代码发送给 DeepSeek API。`.env`、`*.pem`、`*.key` 等文件不会被读取，diff 中疑似密钥的内容会在发送前打码。

## Eval 数据集

历史修复和干净改动两类样本从 smash_mate 的提交历史里生成，分两步，中间人工确认：

```bash
# 1. 生成候选：eval/data/candidates/history.json、clean.json
uv run python -m eval.build_dataset --repo /home/shaopeng/smash_mate

# 2. 在候选文件里把要用的标成 "keep": true，必要时拆分或改写 bugs（重新生成会保留这些修改）

# 3. 检查并写入 eval/data/history.jsonl、clean.jsonl，按固定种子把 1/3 划为 test
uv run python -m eval.build_dataset --repo /home/shaopeng/smash_mate --finalize
```

历史修复候选用 `git blame` 把 fix 提交删改的行追溯到引入它们的提交，样本审查的是那个提交中、修复涉及的文件。已经分好的样本再次 finalize 时不换组。

植入 bug 候选另有一个脚本生成（需要下面的测试库在运行，一次约半小时到一小时）：

```bash
# 写 eval/data/candidates/injected.json；之后同样标 keep，再运行上面的 --finalize，生成 eval/data/injected.jsonl
uv run python -m eval.inject_bugs --repo /home/shaopeng/smash_mate
```

至今没修的 bug 没有修复提交，追溯不到引入它的提交，要手工写进 `eval/data/candidates/manual.json`。每条写明：

- 引入 bug 的提交（`origin.sha`）和要审查的文件（`paths`）；
- bug 的描述，以及它在那个提交里的行号；
- `found_by`：谁、怎么发现的这个 bug。

同样标 keep 后运行 `--finalize`，样本会并进 `history.jsonl`，bug id 是 `<提交>-m<n>`。被测的 review-agent 自己找到的 bug 不要放进来，否则召回会虚高。

植入脚本在 `eval/workspace/smash_mate`（smash_mate 的克隆，`node_modules` 链接到原仓库）里，对 `server/modules/*/service.ts`、`repository.ts` 逐个尝试 5 类植入：off-by-one、条件取反、漏掉 null 检查、返回值未使用、错误的默认值。只保留类型检查发现不了、而且让原本通过的测试失败的植入，再把这处改动放进最初写那几行代码的提交的副本里，作为样本审查的提交。原仓库不会被改动。工作副本删掉后，用 `--restore` 可以按候选文件重建出 sha 相同的提交。

## 跑评测

每次运行都会花真实的 API 费用，并把样本代码发送到 DeepSeek API。调 prompt 时先跑 10 个样本，确定改动后再跑全量；最终结论只看 test 集。

```bash
uv run python -m eval.run --repo /home/shaopeng/smash_mate --split train --limit 10 --dry-run   # 先看要跑哪些、粗估费用
uv run python -m eval.run --repo /home/shaopeng/smash_mate --split train --limit 10 --note "改了 X"
uv run python -m eval.run --repo /home/shaopeng/smash_mate --split train --no-verify            # 对比 verifier 的作用
uv run python -m eval.run --repo /home/shaopeng/smash_mate --split train --limit 10 --lens logic_api # 只跑 logic_api 视角（默认两个视角都跑，费用约 2 倍）
uv run python -m eval.run --repo /home/shaopeng/smash_mate --ids history-0daf0ba --repeat 3      # 同一个样本审查 3 次，看结果稳不稳
uv run python -m eval.run --resume eval/results/<文件>.json   # 中断或有样本失败时继续
uv run python -m eval.run --score eval/results/<文件>.json    # 人工判定后重新算分（不调用 API）
uv run python -m eval.run --reverify eval/results/<文件>.json # 改了 verifier 后，只重跑 verifier 复核同一批候选
```

- 每个样本按 `review --commit <提交> --paths <文件>` 审查：history 和 clean 在 `--repo` 里，injected 在 `eval/workspace/smash_mate` 里。评测时 `git_show` 只能看被审查的提交及更早的提交，看不到后来的修复。
- 一条问题和标准答案在同一文件、行号相差不超过 5 行时，再调一次 `low` 强度的模型判断两者是不是同一个缺陷。被 verifier 驳回的问题也参与匹配，所以报告里同时有“最终报告”和“reviewer 候选”两个召回。
- 同一个样本每次审查的结果可能不同。`--repeat N` 让每个样本审查 N 次（费用也是 N 倍），召回和精度按所有次数合计，报告里另列每个 bug 在 N 次里命中了几次。比较两版 prompt 时，用命中率比，不要只看一次的结果。
- 结果写到 `eval/results/<时间戳>.json`，每跑完一个样本就保存一次，报告末尾和上一次同划分的结果比较。
- 每次审查都在 `reviewer_calls` 里按顺序记下 reviewer 的工具调用：第几轮、哪个工具、参数、返回了多少字符、是否出错或被截断。不存工具的输出，按提交和参数可以重新得到。reviewer 用满轮数没有提交时，看这里它把轮数花在了哪里。
- 每次模型调用（reviewer、verifier、匹配判定）都记在结果文件旁边的 `<时间戳>.calls.jsonl` 里，一次请求一行，`--resume` 接着往同一个文件里写。
  - 每行有：`sample`、`run`、`stage`（reviewer / verifier / judge），verifier 还有 `candidate`（对应结果文件里 `findings` 的下标）和 `where`，匹配判定有 `finding` 和 `bug`。
  - `conversation` 区分每一次 agent 运行，`turn` 是这次运行里的第几次请求，和 `reviewer_calls` 的轮次一致。
  - `messages` 是这次请求新加进对话的消息，`reply` 是模型的完整回复，包括思考过程 `reasoning_content`。另外还有 `usage`、`finish_reason`、`elapsed`，出错时有 `error`。
  - 每段对话的第一行还带上 system prompt、user 消息和工具定义。所以按 `conversation` 把各行的 `messages` 和 `reply` 依次接起来，就是模型看到的完整对话。
  - 内容和发给 DeepSeek API 的完全一样，包括样本代码。目录已经被 gitignore。按上次完整 train 集的用量估算，一次大约 10–15 MB。
- 改 verifier 时用 `--reverify`：不重跑 reviewer，用当前的 verifier 复核原结果里的候选，沿用原来的匹配判定和人工判定，报告和原结果比较。这样比较的是同一批候选，不受 reviewer 每次结果不同的影响，也只花 verifier 的费用。只有原来被驳回、这次放行的候选需要补判定。
- verifier 判为 plausible 的问题默认不进报告（`review` 加 `--show-plausible` 才展示）。eval 把它们记为 `stage: "plausible"`，不计入精度。报告里单独列出被驳回和判为 plausible 的候选中有几条是真问题（命中标准答案，或人工判为真），也就是被 verifier 挡掉的真问题。
- 精度要人工判定：没命中标准答案的问题（clean 集上的全部问题）在报告末尾列出，在结果文件里给它们填 `"label": "real"` 或 `"false"`，再用 `--score` 重新算分；判定前精度显示为一个范围。模型判断错了，就直接改对应 judgment 的 `verdict`。

## smash_mate 测试库（eval 用）

eval 在 smash_mate 上植入 bug 后，要跑它的测试确认 bug 生效。测试库是 PostgreSQL 16，用 Ubuntu 的安装包解压到 `~/.local/pg16` 运行，不需要 sudo 和 Docker，对应 smash_mate docker-compose 里的 `postgres-test`（端口 5433）：

```bash
scripts/test-db.sh init     # 首次：下载解压、建库（已完成）
scripts/test-db.sh start    # 重启机器后需要手动启动
scripts/test-db.sh status
scripts/test-db.sh stop
```

## 测试

```bash
uv run pytest
```

测试使用脚本化的假模型和临时 git 仓库，不调用真实 API。
