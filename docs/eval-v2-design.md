# Eval v2 设计：harbor_ledger 与 orbit_forge

2026-12-08。v2 取代 [design.md](design.md)「Eval 方案」里以 smash_mate 为主的数据集，smash_mate 降为冒烟测试。

## 为什么换

smash_mate 只有 18 天历史，需求文档没写清的地方很多。判定一条发现是真是假时，常常变成讨论需求，而不是评估 agent（见 [eval-2026-12-08.md](eval-2026-12-08.md)）。v2 要满足三点：

- 标准答案由测试确认，不靠人判断。
- 规格写在文档里，判定误报有据可依。
- 覆盖 Python 和 TypeScript。

## 数据来源

|  | harbor_ledger | orbit_forge |
| --- | --- | --- |
| 内容 | 多租户计费：预付钱包、计量、账单、退款、webhook | CI/CD 编排：DAG、Worker 租约、制品存储、Cron 调度 |
| 语言与运行时 | TypeScript：Node 原生执行 `.ts`，加 `node:sqlite`，无外部依赖 | Python 3.12 标准库加 SQLite，无外部依赖 |
| 提交 | 51 个：feat 29、fix 17、refactor 3、docs 和 chore 各 1 | 同左 |
| 受版本控制的文件（HEAD） | 99 个，7490 行 | 98 个，6182 行 |
| 测试 | `node --test tests/*.test.ts`，35 个，约 5 秒 | `unittest`，74 个，约 4 秒 |
| 文档 | CLAUDE.md，docs/ 下 4 篇共 110 行 | CLAUDE.md，docs/ 下 4 篇共 74 行 |

### 核实结果（2026-12-08）

- **34 个 fix 都由测试确认。** 把 fix 新增的测试放到修复前的代码上会失败，修复后通过。失败都是 bug 本身的表现，比如断言失败、SDK 字段名错导致服务端返回 400、遍历时字典被修改。没有一个是导入错误或语法错误。
- **都能追溯到引入提交。** 每个 fix 改动的行都能用 `git blame` 追溯到唯一一个 feat 提交。34 个引入提交互不重复，与对应的 fix 相隔 3 到 7 个提交。
- **改动都不大。** 引入提交的源码改动在 40 到 400 行之间，远低于 review 的 1500 行上限。
- **注释里没有答案。** 引入提交里的注释只有模块级说明，没有写出正确的行为。
- **审查时看不到修复。** 审查按被审提交的快照读文件，`confine_history` 也挡住了之后的提交，所以看不到修复后的代码和 fix 的提交说明。

### 来源特征与局限

这两个仓库看起来是生成的，依据如下：

- 文件都是 2026-12-08 创建的，提交时间却倒填到 11 月。
- 每个仓库只有一个作者，域名是虚构的。
- 每个 fix 都带测试。
- CLAUDE.md 在第一个提交里就写好了，内容是后来才修的那些 bug。

这带来三点影响：

- **bug 是有意埋的"教科书型"缺陷。** 例如 `.some` 和 `.every` 用错、用了本地时区、句柄泄漏、越权、先检查后写入的竞态。让 LLM 找 LLM 埋的 bug，可能比找真实 bug 容易。所以绝对召回率不能推广到真实项目，但用来比较两版 prompt 或流程没有问题。
- **不会出现在模型的训练数据里。** 成熟开源库则有这个污染风险。
- **代码规模小。** 同一个仓库的样本共用大量上下文。

## 清理文档

### 问题

CLAUDE.md 和 docs/ 都写在第一个提交里，之后没再改过，所以每个被审提交里都有它们。pipeline 会把 CLAUDE.md 放进 reviewer 的 prompt（`<repo_conventions>`，见 `src/review_agent/pipeline.py`），而原文写的恰恰是后来那些 bug 的具体修法。例如：

- "Multi-scope endpoint guards MUST require `.every(...)` scope rather than `.some(...)`"，对应 28d1be8。
- "must preserve `exit_code == 0` (testing `is not None`)"，对应 69bbf28。

harbor_ledger 的 17 个 fix 里，有 11 个能在 CLAUDE.md 找到对应的原文，另有 1 个部分对应。orbit_forge 的 17 个里有 12 个。不清理的话，recall 测的只是 reviewer 能不能对着清单查代码。

### 规则

- **CLAUDE.md**（每次审查都会自动注入）：
  - 删掉陈述某个 fix 所恢复的性质的句子，以及只为说明这条性质而写的定义。
  - 其余内容保留，比如运行时、import 规则、金额用整数分、响应格式、角色列表。
- **docs/**（reviewer 要自己去读）：
  - 保留产品层面的规格。规格是正当的契约，也是判定误报的依据。
  - 只删实现层面的写法，比如函数名、表达式、SQL 条件。
  - 规格本身还要保留的，改写成意思相同的文字。
- **不改**代码、测试、README 和提交说明。

### 改动清单

| 仓库 / 文件 | 改动 | 对应 fix |
| --- | --- | --- |
| harbor CLAUDE.md | 删掉"冻结必须在 UPDATE 里原子检查余额"和"实扣（含部分实扣）必须解冻全额" | 8d1780b |
| | 删掉第 3 条"阶梯计费"整条（1-based 定义和公式） | 39cb5c7 |
| | 删掉第 4 条整条：固定额优惠券的上限、结算在同一事务里、累计退款上限 | c9d0ec4、f953c25、8a2f6a9 |
| | 删掉第 5 条整条：资源按 workspaceId 隔离并校验归属、多 scope 用 `.every`、轮换时继承原 scopes | dfdec8b、9f84b74、28d1be8 |
| | 删掉"计量按 UTC 分桶"，以及"分页结构和 nextCursor 取 items 最后一项"那句 | 6d446f7；e82db3f、fa185ff |
| | 删掉验签的两条要求：时间戳差取绝对值、先比长度再比较 | c1ad54b |
| harbor docs/billing-rules.md | 删掉"每档单位数"的公式 | 39cb5c7 |
| | 把 `Math.min(amountOffCents, subtotalCents)` 改成"never exceed `subtotalCents`" | c9d0ec4 |
| | 把退款公式改成文字："累计退款不超过 `paidCents`" | 8a2f6a9 |
| | 删掉"using `Date.UTC` and `getUTC*`" | 6d446f7 |
| harbor docs/architecture.md | 删掉"条件 UPDATE"的两个例子（冻结时的余额条件、webhook 领取时的 status 条件），保留这个模式本身 | 8d1780b、3ced77c |
| orbit CLAUDE.md | 删掉"哪些角色能看机密明文"和"日志脱敏按长度从长到短替换" | c0bd431 |
| | 删掉 "DAG Execution" 整节：环检测、重试次数、终态判定、并发组事务、取消 | 5093708、a965399、7d4e47a、d04d6f6 |
| | 删掉"完成和心跳要校验租约 epoch"和"过期回收受重试上限约束" | d2a5f0b |
| | 删掉"制品与 tar 安全"整节 | 5da2514、5a000f2、b8d09eb |
| | 删掉 "HTTP API Contracts" 整节 | f8aa078、ca287f7、69bbf28 |
| | 两个标题去掉已删内容对应的部分（Secret Masking、Fencing） | |
| orbit docs/api-and-security.md | 把 `artifact.project_id == project_id` 改成文字"制品属于请求里的项目" | f8aa078 |
| | 把 "via `Path.is_relative_to`" 改成"拒绝解析到 `dest_root` 之外的条目" | b8d09eb |
| | 删掉"上传失败时关闭句柄、删除临时文件" | 5da2514 |

清理后，在引入提交上注入的 conventions 从原来的全文降到 harbor 约 1.9k 字符、orbit 约 0.9k 字符，原来那些修法的关键词一个都不剩。

### 有意保留的提示

下面这些是文档写明的契约，按规则保留：

- **harbor**
  - docs/api-contract.md：分页结构，nextCursor 等于 items 最后一项的游标（e82db3f、fa185ff）；退款接口请求和响应的字段（936e072）。
  - docs/billing-rules.md：阶梯是从 1 开始的闭区间（39cb5c7）。
  - docs/prd.md：实扣后释放未用的冻结额（8d1780b）；幂等键按租户区分（9f84b74）。
  - CLAUDE.md："Releasing or expiring a hold MUST subtract the full `hold.amountCents`"。没有 fix 对应这一句，但它会间接提示：实扣时也应该解冻全额（8d1780b）。
- **orbit**
  - docs/dag-and-execution.md 整篇：终态判定、重试次数、租约 epoch（a965399、d2a5f0b）。
  - docs/api-and-security.md：运行列表的字段和 `duration_ms`（ca287f7）；步骤完成接口的 `exit_code` 和 `outputs`（69bbf28）；reader 看到的机密要打码（c0bd431）。

这些提示只有 reviewer 主动去读 docs 才能用上，测的正是它会不会查文档。以后可以加一次"去掉 docs"的对照（见"待定问题"）。

### 实现

- **输入** `eval/sanitize/<仓库名>/`：存放清理后的文件（路径和仓库里一致），以及 `manifest.json`，记下每个文件替换的是哪个原文 blob。
- **命令** `python -m eval.sanitize_repos --repo /home/shaopeng/harbor_ledger /home/shaopeng/orbit_forge`：改写每个提交里的这些文件，提交的其余部分（作者、提交者、时间、说明）逐字节保留，所以同样的输入总是得到同样的 sha。
  - 某个提交里的这些文件如果不是 manifest 记的原文（说明仓库后来改过），脚本会报错，不会悄悄覆盖。
  - 源仓库只读，不会被修改。
- **输出**
  - `eval/repos/<仓库名>`（已加入 gitignore）：只有改写后的分支，没有 remote，也没有原来的提交和原文 blob。
  - `eval/repos/<仓库名>.json`：新旧 sha 的对应表。
- **2026-12-08 运行结果**：两个仓库的 51 个提交全部改写，新 HEAD 分别是 55dbbda 和 e0632cf。核实了以下几点：
  - 每对新旧提交只在清理过的文件上不同，作者、时间和说明完全一致。
  - HEAD 上的测试全部通过。
  - 在副本上，34 个 fix 仍然都由测试确认。

数据集里的 sha 都指副本里的提交。本文提到的 sha 是源仓库里的，两边提交说明相同，换算见 `eval/repos/<仓库名>.json`。

## 数据集

| 数据集 | 构造 | 规模（2026-12-08 finalize） |
| --- | --- | --- |
| history | 沿用 build_dataset：用 SZZ 把 fix 回溯到引入提交；一个 fix 修了几处，就拆成几个 bug | 34 个样本，48 个 bug |
| injected | v2 不做（2026-12-08 决定，见下） | — |
| clean | 没被任何 fix 追溯到的 feat 和 refactor 提交，改动 1 到 400 行 | 30 个样本 |

数据在 `eval/data/v2/history.jsonl` 和 `clean.jsonl`；整理过的候选在 `eval/data/v2/candidates/`。

### history

Claude 逐个读了 34 个 fix 的改动后整理，2026-12-08 经人确认：

| 仓库 | logic | security | concurrency | resource | 合计 |
| --- | --- | --- | --- | --- | --- |
| harbor_ledger | 15 | 5 | 3 | 2 | 25 |
| orbit_forge | 13 | 5 | 3 | 2 | 23 |

整理的做法：

- **拆分**：一个 fix 修了几个独立的缺陷，就拆成几个 bug，共有 14 个 fix 被拆成两个。同一个漏洞出现在两个接口里也算两个，比如冻结单的查询和释放接口都没校验工作区归属。
- **描述**：写明缺陷是什么、什么输入会出错、出什么错，例如"1-10/3 应得到 1、4、7、10，实际得到 3、6、9"。
- **位置**：沿用 blame 追溯到的行；拆分后按缺陷分开。少数缺陷的位置是补的，比如 904b755 的"先检查余额、再无条件冻结"补上了检查余额那几行。
- **最弱的标准答案**：c74c4d7-2（切换工作区时没失效旧工作区的缓存）。fix 的测试确认了它，但文档没写这个要求，只能从"传进了 cache 却没用"推断。确认时决定保留。
- **clean**：30 个候选都是正常的 feat 或 refactor 提交，全部保留。

- logic 视角的说明里包含"与调用方的约定不一致：返回结构、单位、时区"，所以字段名、单位、时区这类契约不一致归为 logic。
- security 包括越权、跨租户、路径穿越和重放。concurrency 包括竞态和租约 fencing。resource 是句柄、定时器和临时文件的泄漏。
- 每个 bug 记下 fix 的测试文件，标签随时可以复现。

### injected：v2 不做

2026-12-08 决定 v2 不做植入集，评测集只有 history 和 clean。

**植入集当初的用途**（smash_mate 时期）：真实 bug 太少，标准答案又常有争议；植入的 bug 数量不受限，位置和错法都确定，还能按 bug 类型统计召回。

**v2 不需要它的理由：**

- history 有约 46 个由测试确认的真实 bug，标准答案已经客观。
- v2 的目标（精度、clean 的误报、history 的 logic 召回）都不用植入集。
- 植入的 bug 大多只改一个符号，比如 `<=` 改成 `<`。在它们上面的召回，预测不了在真实 bug 上的表现。
- 移植有问题。两个仓库的 32 个 feat/refactor 提交，每一个都已经是 history 的引入提交或 clean 候选。按"不能放进已有样本的提交"这条规则，植入只能放进 fix 提交和初始化提交：
  - harbor 401 个变体只有 32 个能放，orbit 387 个只有 44 个。
  - 放进 fix 提交的样本，diff 里带着那个 fix，等于给出了对应 history 样本的答案。
  - fix 提交改动小，植入的 bug 也更容易找。

**工具留着**，以后要用时可以直接跑：

- inject_bugs 已经支持这两个仓库（见"工具改动"）。2026-12-08 按现有规则试跑过一次，harbor 生效 8 个、orbit 生效 9 个，候选移到了 `eval/data/v2/unused/injected.json`，没有进数据集。
- 要正式启用，需要先改移植规则：允许 clean 提交做宿主，只挡 history 的引入提交（这样能放的变体是 harbor 202 个、orbit 151 个）。同时让植入样本和宿主对应的 history 或 clean 样本分在同一个 split。

### clean

清理后的副本里的 sha（历史改写后和原仓库不同）：

- harbor_ledger：682eb3b、507179e、b43eb84、b7d0078、85887de、2b955e3、9853624、4502f40、0e1b43a、6fa68f9、4e654fa、93e4c21、b050532、fd2e8a1、55dbbda
- orbit_forge：53a1a32、5aaa1e6、aee9c59、f0b471d、c82b667、101092f、48aec19、eef1efb、6bf61da、d32b555、aead4e7、96ab264、154ce6e、14546c5、e0632cf

这里的"干净"只代表生成时没打算埋 bug，后面也没有修过，是弱标签。其中报出的问题按下面的标签规则判定。

## 标签

只有新发现的问题需要打标签，也就是和任何标准答案都对不上的发现。它们来自两处：

- history 样本里，标准答案之外报出的问题。
- clean 样本里报出的所有问题（clean 没有标准答案）。

命中标准答案的发现不用打标签。history 的标准答案本来就由测试确认，直接记作报对。

新发现的问题，把它的 `failure_scenario` 写成测试，在被审的提交上运行，按结果定标签：

| 标签 | 怎么判 | 算不算精度 |
| --- | --- | --- |
| `real` | 测试失败，说的那种失败确实会发生 | 算，记作报对 |
| `false` | 测试通过，说的那种失败没有发生；或者说的是文档写明的预期行为或已知限制（以清理后的文档为准） | 算，记作误报 |
| `unclear` | 写不成测试，文档也没规定是不是预期行为 | 不算，单独列出条数 |

- **写不成测试不等于误报。** 这样的发现标 `unclear`，不会冤枉 agent。
- **还没判定的发现**，标签是空的（`null`），这时精度显示为一个区间。
- **同一个问题在多次运行里重复出现**，只写一次测试，后面沿用同一个标签。
- **确认为 `real` 的新问题只用来算精度**，不补进标准答案，也不算召回。被测 agent 自己找到的 bug 如果算进召回，召回会虚高（与 smash_mate 的规则一致）。
- **测试放在 `eval/data/v2/repro/`**，记下对应的样本、发现和运行命令。Claude 写测试并给出标签，人来确认；测试几秒就能跑完，核对时跑一下就行，不用信 Claude 的判断。
- **沿用 smash_mate 定下的规则**：还没接入的代码，按接入后的效果来审。

**和 smash_mate 的区别**只在新发现的问题怎么判：smash_mate 是 Claude 读代码后提出 real 或 false、人批准，v2 改由测试结果决定，并新增 `unclear`。标准答案、匹配、指标和运行方式都不变。smash_mate 现在只做冒烟测试，继续用原来的标签方式。

## 划分

- 按固定种子划出 1/3 作为 test 集，按仓库和数据集分层抽取。
- history 还按每个样本的 logic bug 数分层：含 0、1、2 个 logic bug 的样本各有约 1/3 进 test。只按样本随机抽时，test 只分到 5 个 logic bug（应有约 9 个），所以 2026-12-08 在没有跑过任何评测之前改成了分层抽取。
- 不把整个仓库留作 test，否则 test 集只剩一种语言。

| | 样本 | logic | security | concurrency | resource |
| --- | --- | --- | --- | --- | --- |
| history train | 22 | 20 | 8 | 2 | 2 |
| history test | 12 | 8 | 2 | 4 | 2 |
| clean train | 20 | | | | |
| clean test | 10 | | | | |

## 指标与目标

- **沿用 [design.md](design.md) 的目标值**：
  - 精度 ≥ 90%。
  - 干净改动上，每个样本的误报 ≤ 0.3 条。
  - history 在 test 集上的 logic 召回 ≥ 60%。
- **报告按仓库和缺陷类别分开统计**；`unclear` 的条数单列。
- **其他类别的召回只报告，不设目标**：security、concurrency、resource 要等 M2 有了对应视角再定。视角已经有了（2026-12-08 四个，12-09 合并成两个），目标等第一次两视角的 train 集结果出来再定。

### 样本量的局限

test 集有 12 个 history 样本（8 个 logic bug）和 10 个 clean 样本。用 8 个 bug 衡量召回，每个 bug 就占 12.5 个百分点：测出 5/8 = 63% 时，95% 置信区间是 31% 到 86%。所以 test 集只能发现大的退步，分不清 60% 和 70% 这样的差距。应对办法：

- 报告里给召回、精度和 clean 的误报加上 95% 置信区间。
- 调 prompt 只看 train 集，用 `--repeat` 比较命中率。
- test 集只在最后跑一次。
- 要分清更小的差距，只能增加仓库。

## 成本

- 预计约 64 个样本：history 34、clean 约 30。
- 按 2026-12-08 smash_mate 完整 train 集的单价估算（28 个样本 $5.29，每个约 $0.19）：
  - 全量一次约 $12。
  - 只跑 train 集（约 42 个样本）约 $8。
- 两个仓库的 diff 比 smash_mate 小，所以这是偏高的估计。
- 上面是只跑 logic 一个视角的价格。现在 eval 默认跑两个视角（logic_api、security_concurrency；2026-12-09 由 M2 的四个合并而来，四个时 `--dry-run` 给出 $34），reviewer 的费用约是 2 倍，候选也更多。`--dry-run` 按视角数线性放大，train 集（42 个样本）给出 $17；两个 reviewer 共享缓存前缀，实际应低于这个数，第一次跑完再校准。只跑一个视角用 `--lens logic_api`。

## smash_mate 的角色

smash_mate 降为冒烟测试：每次改 prompt 或流程后，跑那 10 个固定的 train 样本（`--limit 10`，约 $1.6），用来发现明显的退步。它的数字不再用于下结论。现有数据和结果保留在 `eval/data/` 和 `eval/results/`。

## 工具改动

全部完成（2026-12-08），单元测试都通过。

1. ✅ **build_dataset**：
   - `is_source` 支持 `.py`。
   - 无意义行的判断支持 `#` 注释、`from x import` 和只有 docstring 的行。
   - 数据写到 `--data-dir eval/data/v2`。
   - 样本带 `repo` 字段（相对本项目的路径，如 `eval/repos/harbor_ledger`）。
   - 两个仓库的扫描结果合并到同一组候选文件。只重扫一个仓库时，另一个仓库的候选和人工决定保持不变。
   - finalize 不需要 `--repo`，每个候选用自己的 `repo`；train/test 在每个仓库内部各按 1/3 划分。
2. ✅ **run.py**：
   - history 和 clean 样本从 `repo` 字段取仓库，`--repo` 只给旧数据用。
   - 数据集目录里没有 `injected.jsonl` 时只跑 history 和 clean（v2 就是这样）。
   - 样本来自多个仓库时，报告多一张按仓库分组的表（召回、history logic 召回、精度）。
   - 支持 `unclear` 标签，它不计入精度的分母，单独计数。finding 可以带 `repro` 字段，记录复现测试的路径。
3. ✅ **inject_bugs**（v2 暂不用，见"injected：v2 不做"）：
   - 按仓库配置（`PROFILES`，按源目录名选，也可以用 `--profile` 指定）：植入目标、测试命令、类型检查、工作副本的准备步骤。
   - harbor 跑 `node --test`，用工作副本里安装的 tsc 做类型检查；orbit 跑 unittest。两者共用 `eval/testrun.py`，它把每个测试的结果读出来，并认出加载失败的测试文件。
   - Python 算子用 ast 实现（`eval/py_mutants.py`）。
   - 这两个仓库不需要 Postgres。
4. ✅ **复现测试**（`eval/repro.py`）：
   - 复现测试放在 `eval/data/v2/repro/<样本 id>/`，工具从路径推出样本，再从样本找到仓库和提交。
   - 用 `git archive` 把被审提交导出到临时目录，把测试放进 `tests/` 后用仓库自己的测试命令运行。仓库本身不动。
   - 测试失败记为 real，通过记为 false，加载失败则没有结论。
   - 加 `--result <结果文件> --finding N` 会把结论和测试路径写进那条 finding。

   ```
   uv run python -m eval.repro eval/data/v2/repro/history-xxxxxxx/refund-cap.test.ts \
       --result eval/results/<文件>.json --finding 2
   ```

## 步骤

1. ✅ 清理文档、生成副本（2026-12-08）。
2. ✅ 完成工具改动并补上单元测试（2026-12-08）。
3. ✅ 扫描两个副本得到候选，Claude 整理（拆分 bug、定类别、写描述）并 finalize（2026-12-08）。整理结果已确认；以后改了候选，重新 finalize 即可，划分不变。
4. 先在 2 到 3 个样本上试跑，确认流程没问题（不到 $1），再跑完整 train 集（约 $8）。每次运行都要先征得同意。
   - ✅ 2026-12-08 试跑（`eval/results/20261208-133538.json`，3 个 train 样本，约 $0.32）：两种语言和 clean 都跑通。召回 2/4，报告 3 条都真（其中 1 条是新问题，复现测试确认），clean 没有误报。
   - 发现一个 verifier 的问题：d8abfdd-2（读退款响应用错字段名）被驳回，理由是同一改动里的 d8abfdd-1（请求字段名错）让请求必定 400，走不到读响应那一步。两个缺陷互相遮挡时，修好一个另一个就暴露，fix 提交也是两个一起修的，所以不该因此驳回。
5. 只在 train 集上调；test 集只在最后跑一次。

## 待定问题

- [ ] 这两个仓库是不是生成的？如果有生成时的埋点清单（包括没修的 bug），可以直接用作 clean 的标准答案，clean 的标签就不用靠推断了。
- [x] 新发现的问题怎么判：由复现测试决定 `real` 或 `false`，写不成测试标 `unclear`（2026-12-08 确定，见"标签"）。
- [ ] 要不要做一次"去掉 docs"的对照，看 reviewer 用文档的程度？这要多跑一次全量。
- [x] 要不要植入集：v2 不做（2026-12-08 确定，见"injected：v2 不做"）。
