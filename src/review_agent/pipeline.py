"""代码审查主流程：收集 diff → 准备上下文 → 多视角并行审查 → 规则校验 → 并行验证 → 级别调整与去重。

审查阶段会为每个视角并行启动一个 reviewer。整个流程中只有以下三处会调用大模型：
1. 各视角的 reviewer（发现候选问题）；
2. 针对候选问题的 verifier（核实问题是否成立）；
3. 跨视角去重 dedupe（仅当不同视角在相近位置报告了问题时才触发一次）。
其余步骤均为纯代码逻辑。``verify_candidates`` 用于跳过审查阶段，直接对已有候选列表执行验证与后处理。
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from .agent_loop import AgentResult, CallRecord, Logger
from .calllog import Trace
from .dedupe import find_duplicates
from .diff import DiffSpec, FileDiff, get_diff, parse_diff, redact_secrets, render_for_model, skip_reason
from .llm import LLMClient, Usage
from .models import Finding, FindingDraft
from .prompts import LENS_NAMES, MAX_FINDINGS_PER_LENS, build_context
from .repo import AccessDenied, GitError, RepoView, Snapshot
from .reviewer import review
from .tools import build_read_tools
from .verifier import verify

# 自动加载并附带给模型的项目规范文件名（按顺序尝试读取）
CONVENTION_FILES = ("CLAUDE.md", "AGENTS.md", "CONTRIBUTING.md")
# 单个规范文件最多保留的字符数，超出部分会被截断
CONVENTION_MAX_CHARS = 6_000
# 同文件同类别问题判定为“近邻重复”的最大行号差
DEDUPE_LINE_WINDOW = 2
# 判断 important 问题是否位于改动附近的行号容差（超出则降级为 pre_existing）
CHANGE_SLACK_LINES = 3
# 严重程度自动降级时附加到 Finding.note 中的提示文案
SEVERITY_DOWNGRADE_NOTE = "行号不在改动附近，已从 important 调整为 pre_existing"


T = TypeVar("T")


class ReviewAborted(Exception):
    """审查无法启动时抛出的异常：无可审查改动、diff 超出上限、配置非法或 git 执行失败。"""


@dataclass
class ReviewConfig:
    """代码审查流水线的运行配置。"""

    lenses: tuple[str, ...] = LENS_NAMES  # 启用的审查视角列表，每个视角各起一个 reviewer 并行审查
    effort: str = "high"  # 模型推理强度等级
    max_tokens: int = 16_000  # 单次模型调用的最大输出 token 数
    reviewer_max_turns: int = 30  # 单个 reviewer 允许的最大交互轮数
    # 单个 verifier 允许的最大交互轮数（15 轮会导致约 1/12 的候选未完成验证，而未验证项会直接放行进报告）
    verifier_max_turns: int = 25
    verify: bool = True  # 是否启用 verifier 验证阶段
    show_nits: bool = False  # 是否在报告中展示 nit 级别的轻微问题
    # plausible 表示触发路径成立，但依赖代码中无法确认的外部事实；默认隐藏以保证准确率优先
    show_plausible: bool = False
    verifier_concurrency: int = 4  # verifier 并行验证的最大线程数
    strict_tools: bool = True  # 是否对工具调用参数启用严格 Schema 校验
    max_diff_lines: int = 1_500  # 允许审查的最大改动总行数（新增 + 删除），超出则中止
    # 为 True 时，限制 git_show 只能访问被审查 commit 及其祖先提交（评测集用于防止泄露未来历史）
    confine_history: bool = False


@dataclass
class Dropped:
    """被校验、验证或去重阶段过滤掉的候选问题记录。"""

    finding: Finding  # 被丢弃的问题
    reason: str  # 丢弃原因说明
    kept: Finding | None = None  # 若因重复被丢弃，指向当时保留的那条问题（该问题后续仍可能被其他规则丢弃）


@dataclass
class Incomplete:
    """记录流程中未正常完成的子阶段（如超轮数、出错等），用于在报告中提示审查不完整。"""

    stage: str  # 阶段标识，如 "reviewer:logic_api"、"verifier"、"dedupe"
    status: str  # 结束状态（如 "max_turns"、"error"）
    error: str  # 错误详情
    finding: Finding | None = None  # 关联的候选问题（仅 verifier 阶段存在）


@dataclass
class LensRun:
    """单个审查视角（lens）对应的 reviewer 运行统计。"""

    lens: str  # 视角名称
    status: str  # 运行状态（"ok" 表示正常完成）
    error: str = ""  # 失败或异常时的错误信息
    turns: int = 0  # 实际交互轮数
    tool_calls: int = 0  # 工具调用总次数
    submitted: int = 0  # 代码规则校验前提交的原始候选数量
    usage: Usage = field(default_factory=Usage)  # 该视角的模型 token 用量
    # 按调用顺序记录的每次工具调用详情，便于排查因耗尽轮数等原因导致的未完成审查
    calls: list[CallRecord] = field(default_factory=list)


@dataclass
class ReviewResult:
    """一次完整审查（或复验）的输出结果汇总。"""

    description: str  # 审查范围描述（来自 diff 来源）
    snapshot: Snapshot  # 被审查代码对应的仓库快照标识
    model: str  # 使用的模型名称
    files: list[FileDiff]  # 实际纳入审查的文件 diff 列表
    skipped: list[tuple[str, str]]  # 被跳过的文件及其跳过原因列表，格式为 (路径, 原因)
    redactions: int  # 脱敏处理替换掉的敏感信息总次数
    findings: list[Finding] = field(default_factory=list)  # 最终输出到报告中的问题列表
    hidden_nits: int = 0  # 因 show_nits=False 而隐藏的 nit 问题数量
    hidden_plausible: list[Finding] = field(default_factory=list)  # 因 show_plausible=False 而隐藏的 plausible 问题
    # 进入验证阶段的全部候选问题，保持 reviewer 产出的顺序；与上方列表共享同一批 Finding 对象
    candidates: list[Finding] = field(default_factory=list)
    dropped: list[Dropped] = field(default_factory=list)  # 所有被丢弃的问题及原因
    incomplete: list[Incomplete] = field(default_factory=list)  # 未正常完成的阶段记录
    usage: Usage = field(default_factory=Usage)  # 全流程累计的模型 token 用量
    elapsed: float = 0.0  # 全流程耗时（秒）
    # 每个视角的运行记录，按配置顺序排列；仅跑验证（verify_candidates）时为空
    reviewers: list[LensRun] = field(default_factory=list)

    @property
    def reviewer_ok(self) -> bool:
        """所有视角的 reviewer 是否都正常完成；只要有一个未完成，报告就会提示本次审查不完整。"""
        return all(r.status == "ok" for r in self.reviewers)

    @property
    def reviewer_turns(self) -> int:
        """所有视角中耗时最多（轮数最大）的轮次；因为各视角并行执行，总轮深取决于最慢的那个。"""
        return max((r.turns for r in self.reviewers), default=0)

    @property
    def reviewer_tool_calls(self) -> int:
        """所有视角 reviewer 累计的工具调用总次数。"""
        return sum(r.tool_calls for r in self.reviewers)

    @property
    def additions(self) -> int:
        """纳入审查文件的总新增行数。"""
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        """纳入审查文件的总删除行数。"""
        return sum(f.deletions for f in self.files)


@dataclass
class _Prepared:
    """准备阶段（_prepare）产出的内部数据结构，供后续审查与验证阶段共享。"""

    result: ReviewResult  # 已填充基础元信息的 ReviewResult 对象
    context: str  # 拼接并脱敏后的模型上下文（diff、提交信息、项目规范）
    read_tools: list  # 提供给 reviewer/verifier 使用的仓库只读工具列表
    by_path: dict[str, FileDiff]  # 文件路径到 FileDiff 的索引（不包含已删除文件）
    view: RepoView  # 基于当前快照的只读仓库视图
    stop: threading.Event = field(default_factory=threading.Event)  # 等待被提前中断时置位，用于通知在途 agent 停止


def _prepare(root: Path, spec: DiffSpec, llm: LLMClient, config: ReviewConfig, log: Logger) -> _Prepared:
    """步骤 1：收集并解析 diff，过滤无需审查的文件、做敏感信息脱敏，构建模型可见上下文。

    若无法获取 diff、没有可审查的文本改动或改动行数超过上限，则抛出 ``ReviewAborted``。
    """
    try:
        raw = get_diff(root, spec)
    except (GitError, AccessDenied) as exc:
        raise ReviewAborted(str(exc)) from exc

    # 解析 diff，分离出需要审查的文件与应跳过的文件（如二进制、锁文件、生成产物等）
    kept: list[FileDiff] = []
    skipped: list[tuple[str, str]] = []
    for f in parse_diff(raw.text):
        reason = skip_reason(f)
        if reason:
            skipped.append((f.path, reason))
        else:
            kept.append(f)
    if not kept:
        raise ReviewAborted(f"{raw.description}：没有需要审查的文本改动")

    # 检查总改动行数是否超过配置阈值，避免将过大的 diff 直接送入模型
    changed = sum(f.additions + f.deletions for f in kept)
    if changed > config.max_diff_lines:
        raise ReviewAborted(
            f"改动共 {changed} 行，超过上限 {config.max_diff_lines} 行。请缩小范围（例如用 --paths 只审查部分文件），"
            "或用 --max-diff-lines 调高上限。"
        )

    # 构建只读仓库视图，并对送入模型的 diff、提交信息和项目规范统一进行密钥/敏感信息脱敏
    view = RepoView(root, raw.snapshot, confine_history=config.confine_history)
    diff_text, n_diff = redact_secrets(render_for_model(kept))
    commit_message, n_msg = redact_secrets(raw.commit_message)
    conventions, n_conv = redact_secrets(_load_conventions(view))
    result = ReviewResult(
        description=raw.description,
        snapshot=raw.snapshot,
        model=getattr(llm, "model", "?"),
        files=kept,
        skipped=skipped,
        redactions=n_diff + n_msg + n_conv,
    )
    log(f"审查范围：{raw.description}，{len(kept)} 个文件，+{result.additions}/-{result.deletions} 行")
    return _Prepared(
        result=result,
        context=build_context(diff_text, commit_message, conventions),
        read_tools=build_read_tools(view),
        # 仅索引未删除的文件，因为已删除文件在新版本快照中不存在，无法定位行号
        by_path={f.path: f for f in kept if f.status != "deleted"},
        view=view,
    )


def run_review(
    root: Path,
    spec: DiffSpec,
    llm: LLMClient,
    config: ReviewConfig,
    log: Logger | None = None,
    tool_log: Logger | None = None,
    trace: Trace | None = None,
) -> ReviewResult:
    """执行一次完整的代码审查流程。

    参数说明：
    - ``log``：接收各阶段的进度日志；
    - ``tool_log``：接收 reviewer 的每一次工具调用日志；
    - ``trace``：记录每次大模型请求，并按所属阶段打上标签。
    """
    log = log or (lambda _msg: None)
    started = time.monotonic()

    # 校验视角配置：必须非空、全部在预定义视角内且不能重复
    lenses = config.lenses
    unknown = [x for x in lenses if x not in LENS_NAMES]
    if not lenses or unknown or len(set(lenses)) != len(lenses):
        raise ReviewAborted(f"视角要从 {'、'.join(LENS_NAMES)} 中选，不能重复，现在是 {'、'.join(lenses) or '空'}")

    # 步骤 1：准备 diff、上下文与只读工具
    p = _prepare(root, spec, llm, config, log)
    result = p.result

    # 步骤 2：多视角并行审查（每个视角启动一个独立 reviewer）
    if len(lenses) == 1:
        log(f"审查中（{lenses[0]} 视角）…")
    else:
        log(f"审查中（{len(lenses)} 个视角并行：{'、'.join(lenses)}）…")

    def one(lens: str) -> tuple[list[FindingDraft], AgentResult]:
        """运行单个视角的 reviewer；捕获意外异常以隔离故障，避免拖垮其他视角。"""
        lens_log = tool_log
        if tool_log and len(lenses) > 1:
            # 多视角并行时给工具日志加上视角前缀，方便区分输出归属
            lens_log = lambda msg: tool_log(f"  [{lens}] {msg.strip()}")  # noqa: E731
        try:
            return review(
                llm,
                p.read_tools,
                p.context,
                lens=lens,
                effort=config.effort,
                max_turns=config.reviewer_max_turns,
                max_tokens=config.max_tokens,
                strict_tools=config.strict_tools,
                log=lens_log,
                trace=trace.child(stage="reviewer", lens=lens) if trace else None,
                stop=p.stop,
            )
        except Exception as exc:
            return [], _crashed(exc)

    outcomes = list(_parallel(one, len(lenses), p.stop, lenses))

    # 步骤 3：在消耗 verifier 模型调用前，先做纯代码规则校验与前置过滤
    candidates: list[Finding] = []
    for lens, (drafts, rres) in zip(lenses, outcomes):
        result.usage.add(rres.usage)
        result.reviewers.append(LensRun(lens, rres.status, rres.error, rres.turns, rres.tool_calls, len(drafts),
                                        rres.usage, rres.calls))
        if rres.status != "ok":
            result.incomplete.append(Incomplete(f"reviewer:{lens}", rres.status, rres.error))
        where = f"{lens}：" if len(lenses) > 1 else ""
        state = "" if rres.status == "ok" else f"，未完成：{rres.status} {rres.error}".rstrip()
        log(f"{where}候选问题 {len(drafts)} 条（{rres.turns} 轮，{rres.tool_calls} 次工具调用{state}）")
        for i, draft in enumerate(drafts):
            finding = Finding.from_draft(draft, lens)
            # 限制单个视角最多提交的候选数量，防止输出过多噪音
            if i >= MAX_FINDINGS_PER_LENS:
                result.dropped.append(Dropped(finding, f"超过每个视角 {MAX_FINDINGS_PER_LENS} 条的上限"))
                continue
            # 校验文件和行号是否落在本次 diff 的有效范围内
            reason = _location_problem(finding, p.by_path, p.view)
            if reason:
                result.dropped.append(Dropped(finding, reason))
                continue
            # 不展示 nit 时直接计入隐藏数，不再送入后续验证阶段以节省成本
            if finding.severity == "nit" and not config.show_nits:
                result.hidden_nits += 1
                continue
            candidates.append(finding)

    # 步骤 4 & 5：验证候选问题、调整严重度、去重并排序
    _finish(llm, p, candidates, config, log, trace)
    result.elapsed = time.monotonic() - started
    return result


def verify_candidates(
    root: Path,
    spec: DiffSpec,
    llm: LLMClient,
    config: ReviewConfig,
    drafts: list[tuple[FindingDraft, str]],
    log: Logger | None = None,
    trace: Trace | None = None,
) -> ReviewResult:
    """跳过 reviewer 阶段，直接对给定的候选问题执行验证、严重度调整与去重。

    主要用于评测场景下针对同一批候选对比不同 verifier 提示词（如 ``eval --reverify``）。
    ``drafts`` 为先前审查同一 ``spec`` 时送入验证的候选及对应视角列表，``result.candidates``
    会保持其原始顺序。若某条候选的位置已不再匹配当前 diff，则抛出 ``ReviewAborted``。
    """
    log = log or (lambda _msg: None)
    started = time.monotonic()
    p = _prepare(root, spec, llm, config, log)
    candidates = [Finding.from_draft(d, lens) for d, lens in drafts]
    # 逐条核对候选位置在当前 diff 中仍然合法，避免基于错位的代码快照做验证
    for f in candidates:
        reason = _location_problem(f, p.by_path, p.view)
        if reason:
            raise ReviewAborted(f"{f.file}:{f.line} 不是这次 diff 里的有效位置：{reason}")
    _finish(llm, p, candidates, config, log, trace)
    p.result.elapsed = time.monotonic() - started
    return p.result


def _finish(llm: LLMClient, p: _Prepared, candidates: list[Finding], config: ReviewConfig, log: Logger,
            trace: Trace | None) -> None:
    """步骤 4 和步骤 5：验证候选、调整严重度、分离隐藏项、去重并排序。

    注意：必须在去重前把不展示的 ``plausible`` 问题先分离出去。否则，如果某条隐藏的
    ``plausible`` 问题与同一位置的可见问题重复，且隐藏项严重度更高（排序靠前），去重时会保留
    隐藏项而丢弃可见项，导致真实缺陷从最终报告中消失。
    """
    result = p.result
    result.candidates = candidates

    # 步骤 4：对所有候选问题并行执行验证
    if config.verify and candidates:
        _verify_all(llm, p.read_tools, p.context, candidates, config, result, log, trace, p.stop)

    # 步骤 5a：剔除已被 verifier 证伪（refuted）的问题
    survivors = [f for f in candidates if f.verdict != "refuted"]

    # 步骤 5b：位置校准——若 important 问题不在本次改动行附近，降级为 pre_existing（历史遗留问题）
    for f in survivors:
        if f.severity == "important" and not p.by_path[f.file].near_change(f.line, CHANGE_SLACK_LINES):
            f.severity = "pre_existing"
            f.note = _join(f.note, SEVERITY_DOWNGRADE_NOTE)

    # 步骤 5c：将需隐藏的 plausible 问题与最终展示的问题拆开，再分别去重
    hidden = [f for f in survivors if f.verdict == "plausible" and not config.show_plausible]
    shown = [f for f in survivors if not (f.verdict == "plausible" and not config.show_plausible)]
    result.hidden_plausible = _dedupe_nearby(hidden, result)
    # 展示组先做纯代码的同类别近邻去重，再做基于模型的跨视角语义去重
    result.findings = _dedupe_across_lenses(llm, _dedupe_nearby(shown, result), config, result, log, trace)


def _dedupe_nearby(findings: list[Finding], result: ReviewResult) -> list[Finding]:
    """按优先级排序并去除近邻重复项。

    排序后若某条问题与已保留问题处于同一文件、同一类别且行号间距不超过 ``DEDUPE_LINE_WINDOW``，
    则丢弃当前排名靠后的问题，保留优先级更高的那条。
    """
    kept: list[Finding] = []
    for f in sorted(findings, key=Finding.sort_key):
        dup = next(
            (k for k in kept if k.file == f.file and k.category == f.category and abs(k.line - f.line) <= DEDUPE_LINE_WINDOW),
            None,
        )
        if dup:
            result.dropped.append(Dropped(f, f"与 {dup.file}:{dup.line} 重复", dup))
        else:
            kept.append(f)
    return kept


def _dedupe_across_lenses(llm: LLMClient, findings: list[Finding], config: ReviewConfig, result: ReviewResult,
                          log: Logger, trace: Trace | None) -> list[Finding]:
    """执行跨视角去重：合并不同视角在相近位置报告的同一个问题。

    若模型调用失败或发生异常，采取保守策略全部保留，避免误删有效问题。
    """
    try:
        dupes, run = find_duplicates(llm, findings, strict_tools=config.strict_tools,
                                     trace=trace.child(stage="dedupe") if trace else None)
    except Exception as exc:
        dupes, run = [], _crashed(exc)

    # run 为 None 表示不存在跨视角相近候选，无需调用模型，直接原样返回
    if run is None:
        return findings

    result.usage.add(run.usage)
    if run.status != "ok":
        result.incomplete.append(Incomplete("dedupe", run.status, run.error))
        log(f"跨视角去重未完成（{run.status}：{run.error}），位置相近的问题都保留")
        return findings

    # 记录被合并丢弃的问题对象 id，并在保留项的备注中标注另一视角也有发现
    gone = set()
    for d in dupes:
        gone.add(id(d.dropped))
        reason = f"与 {d.kept.file}:{d.kept.line}（{d.kept.lens} 视角）是同一个问题"
        result.dropped.append(Dropped(d.dropped, f"{reason}：{d.reason}" if d.reason else reason, d.kept))
        d.kept.note = _join(d.kept.note, f"{d.dropped.lens} 视角也报告了这个问题")
    log(f"跨视角去重：合并 {len(dupes)} 条重复")
    return [f for f in findings if id(f) not in gone]


def _verify_all(
    llm: LLMClient,
    read_tools: list,
    context: str,
    candidates: list[Finding],
    config: ReviewConfig,
    result: ReviewResult,
    log: Logger,
    trace: Trace | None,
    stop: threading.Event,
) -> None:
    """并发调用 verifier 对所有候选问题逐一核验，并原地回填 verdict / evidence。"""
    total = len(candidates)
    log(f"验证中：{total} 条候选，并发 {min(config.verifier_concurrency, total)}")

    def one(i: int, finding: Finding) -> tuple[Finding, object, AgentResult]:
        """对单条候选问题执行验证；屏蔽异常以防单条失败中断其余候选的验证。"""
        # 仅提取 FindingDraft 字段传给 verifier，避免带入视角等无关运行时字段
        draft = FindingDraft(**finding.model_dump(include=set(FindingDraft.model_fields)))
        # candidate 为该问题在 result.candidates 中的下标（按 reviewer 输出顺序）
        tagged = trace.child(stage="verifier", candidate=i, where=f"{finding.file}:{finding.line}") if trace else None
        try:
            verdict, vres = verify(
                llm,
                read_tools,
                context,
                draft,
                effort=config.effort,
                max_turns=config.verifier_max_turns,
                max_tokens=config.max_tokens,
                strict_tools=config.strict_tools,
                trace=tagged,
                stop=stop,
            )
        except Exception as exc:
            verdict, vres = None, _crashed(exc)
        return finding, verdict, vres

    # 按候选原始顺序依次处理并行验证结果
    for finding, verdict, vres in _parallel(one, max(1, config.verifier_concurrency), stop, range(total), candidates):
        result.usage.add(vres.usage)
        where = f"{finding.file}:{finding.line}"
        if verdict is None:
            # 验证未完成（如超时、超轮数或报错）：保留该候选并在备注与 incomplete 中标记
            finding.note = _join(finding.note, f"验证未完成（{vres.status}）")
            result.incomplete.append(Incomplete("verifier", vres.status, vres.error, finding))
            log(f"  {where} 验证未完成：{vres.status} {vres.error}")
            continue
        finding.verdict = verdict.verdict
        finding.evidence = verdict.evidence
        log(f"  {where} → {verdict.verdict}")
        if verdict.verdict == "refuted":
            result.dropped.append(Dropped(finding, "verifier 判定不成立"))


def _crashed(exc: Exception) -> AgentResult:
    """将 agent 运行过程中未捕获的异常封装为失败状态的 AgentResult。

    适用于代码 bug 或 LLM 客户端未转为 LLMError 的异常：仅令当前视角、候选或去重任务失败，
    从而保留其他已付费完成的子任务结果。注意：抛出异常前已发生的模型调用用量不会被计入。
    """
    return AgentResult(status="error", error=f"{type(exc).__name__}: {exc}")


def _parallel(fn: Callable[..., T], workers: int, stop: threading.Event, *items: Iterable) -> Iterator[T]:
    """使用线程池并发对 ``items`` 执行 ``fn``，并严格按输入顺序产出结果。

    当等待被提前中断（如收到 Ctrl-C，或任意子任务直接抛出异常）时，会立刻置位 ``stop``
    通知仍在运行的 agent 在下一轮前尽快结束，且不阻塞等待它们完成，使被中断的审查能立即返回。
    （注意：工作线程中正在进行的单次模型 HTTP 请求仍需等该次调用返回后，进程才能完全退出。）
    """
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(fn, *args) for args in zip(*items)]
        index = {f: i for i, f in enumerate(futures)}
        done: dict[int, T] = {}  # 暂存已提前完成、但前方序号尚未就绪的结果
        n = 0  # 下一个应按序 yield 的任务序号
        for future in as_completed(futures):
            done[index[future]] = future.result()  # 若有异常立即抛出，无需等待前面的任务结束
            while n in done:
                yield done.pop(n)
                n += 1
    except BaseException:
        # 通知所有仍在执行中的 agent 尽快终止
        stop.set()
        raise
    finally:
        # 不等待在途线程结束，并取消尚未开始执行的任务
        pool.shutdown(wait=False, cancel_futures=True)


def _location_problem(finding: Finding, by_path: dict[str, FileDiff], view: RepoView) -> str | None:
    """校验问题指向的文件与行号是否合法；若无效则返回中文原因，有效则返回 None。"""
    if finding.file not in by_path:
        return "文件不在本次 diff 中"
    count = view.line_count(finding.file)
    if count is None:
        return "无法读取该文件"
    if not 1 <= finding.line <= count:
        return f"行号超出文件范围（共 {count} 行）"
    return None


def _load_conventions(view: RepoView) -> str:
    """读取仓库根目录下的项目规范文档（如 CLAUDE.md 等），拼接为 Markdown 文本供模型参考。"""
    parts = []
    for name in CONVENTION_FILES:
        try:
            text = view.read_text(name)
        except (AccessDenied, FileNotFoundError, GitError):
            # 规范文件是可选的，不存在或不可读时静默跳过
            continue
        if len(text) > CONVENTION_MAX_CHARS:
            text = text[:CONVENTION_MAX_CHARS] + "\n…[已截断]"
        parts.append(f"## {name}\n{text.strip()}")
    return "\n\n".join(parts)


def _join(a: str, b: str) -> str:
    """用中文分号拼接两段备注说明；若前一段为空则直接返回后一段。"""
    return f"{a}；{b}" if a else b
