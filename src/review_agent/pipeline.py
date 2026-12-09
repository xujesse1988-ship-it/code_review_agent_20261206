"""The review pipeline: collect → prepare → review → check → verify → adjust and dedupe.

The review step runs one reviewer per lens, in parallel. The model is called by the reviewers,
the verifiers and, only when two lenses report findings at nearly the same place, one dedupe
call; everything else is plain code. ``verify_candidates`` runs the last two steps alone, on
candidates from an earlier review.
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

CONVENTION_FILES = ("CLAUDE.md", "AGENTS.md", "CONTRIBUTING.md")
CONVENTION_MAX_CHARS = 6_000
DEDUPE_LINE_WINDOW = 2
CHANGE_SLACK_LINES = 3
SEVERITY_DOWNGRADE_NOTE = "行号不在改动附近，已从 important 调整为 pre_existing"


T = TypeVar("T")


class ReviewAborted(Exception):
    """The review cannot start: nothing to review, diff too large, or a git error."""


@dataclass
class ReviewConfig:
    lenses: tuple[str, ...] = LENS_NAMES  # one reviewer each, run in parallel
    effort: str = "high"
    max_tokens: int = 16_000
    reviewer_max_turns: int = 30
    verifier_max_turns: int = 25  # 15 left ~1 in 12 candidates unverified, and those pass through to the report
    verify: bool = True
    show_nits: bool = False
    # plausible = the failure hinges on a fact the code cannot confirm; hidden unless asked for (precision first)
    show_plausible: bool = False
    verifier_concurrency: int = 4
    strict_tools: bool = True
    max_diff_lines: int = 1_500
    # git_show may only reach the reviewed commit and its ancestors (the eval sets this)
    confine_history: bool = False


@dataclass
class Dropped:
    finding: Finding
    reason: str
    kept: Finding | None = None  # for a repeat: the finding kept in its place (it may be dropped later itself)


@dataclass
class Incomplete:
    stage: str
    status: str
    error: str
    finding: Finding | None = None


@dataclass
class LensRun:
    """How one lens's reviewer went."""

    lens: str
    status: str
    error: str = ""
    turns: int = 0
    tool_calls: int = 0
    submitted: int = 0  # findings it submitted, before any code check
    usage: Usage = field(default_factory=Usage)
    # every tool call in order, kept so a review that ran out of turns can be looked into
    calls: list[CallRecord] = field(default_factory=list)


@dataclass
class ReviewResult:
    description: str
    snapshot: Snapshot
    model: str
    files: list[FileDiff]
    skipped: list[tuple[str, str]]
    redactions: int
    findings: list[Finding] = field(default_factory=list)
    hidden_nits: int = 0
    hidden_plausible: list[Finding] = field(default_factory=list)
    # every finding that went on to verification, in the reviewer's order; the same objects as above
    candidates: list[Finding] = field(default_factory=list)
    dropped: list[Dropped] = field(default_factory=list)
    incomplete: list[Incomplete] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    elapsed: float = 0.0
    # one per lens, in the configured order; empty when only the verifier ran (verify_candidates)
    reviewers: list[LensRun] = field(default_factory=list)

    @property
    def reviewer_ok(self) -> bool:
        """Every lens finished. If one did not, the review is incomplete (the report says so)."""
        return all(r.status == "ok" for r in self.reviewers)

    @property
    def reviewer_turns(self) -> int:
        """The most turns any lens took: the lenses run side by side."""
        return max((r.turns for r in self.reviewers), default=0)

    @property
    def reviewer_tool_calls(self) -> int:
        return sum(r.tool_calls for r in self.reviewers)

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)


@dataclass
class _Prepared:
    result: ReviewResult
    context: str
    read_tools: list
    by_path: dict[str, FileDiff]
    view: RepoView
    stop: threading.Event = field(default_factory=threading.Event)  # set when the wait is interrupted


def _prepare(root: Path, spec: DiffSpec, llm: LLMClient, config: ReviewConfig, log: Logger) -> _Prepared:
    """Step 1: collect the diff and build what the model sees. Raises ReviewAborted."""
    try:
        raw = get_diff(root, spec)
    except (GitError, AccessDenied) as exc:
        raise ReviewAborted(str(exc)) from exc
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
    changed = sum(f.additions + f.deletions for f in kept)
    if changed > config.max_diff_lines:
        raise ReviewAborted(
            f"改动共 {changed} 行，超过上限 {config.max_diff_lines} 行。请缩小范围（例如用 --paths 只审查部分文件），"
            "或用 --max-diff-lines 调高上限。"
        )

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
    """Run one review. ``log`` gets stage progress; ``tool_log`` gets every reviewer tool call;
    ``trace`` gets every model request, tagged with its stage."""
    log = log or (lambda _msg: None)
    started = time.monotonic()
    lenses = config.lenses
    unknown = [x for x in lenses if x not in LENS_NAMES]
    if not lenses or unknown or len(set(lenses)) != len(lenses):
        raise ReviewAborted(f"视角要从 {'、'.join(LENS_NAMES)} 中选，不能重复，现在是 {'、'.join(lenses) or '空'}")
    p = _prepare(root, spec, llm, config, log)
    result = p.result

    # 2. review, one reviewer per lens
    if len(lenses) == 1:
        log(f"审查中（{lenses[0]} 视角）…")
    else:
        log(f"审查中（{len(lenses)} 个视角并行：{'、'.join(lenses)}）…")

    def one(lens: str) -> tuple[list[FindingDraft], AgentResult]:
        lens_log = tool_log
        if tool_log and len(lenses) > 1:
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

    # 3. code checks before spending verifier calls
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
            if i >= MAX_FINDINGS_PER_LENS:
                result.dropped.append(Dropped(finding, f"超过每个视角 {MAX_FINDINGS_PER_LENS} 条的上限"))
                continue
            reason = _location_problem(finding, p.by_path, p.view)
            if reason:
                result.dropped.append(Dropped(finding, reason))
                continue
            if finding.severity == "nit" and not config.show_nits:
                result.hidden_nits += 1
                continue
            candidates.append(finding)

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
    """Verify, adjust and dedupe the given candidates, without running the reviewers.

    For comparing verifier prompts on the same candidates (eval --reverify). ``drafts`` are what
    an earlier review of the same ``spec`` passed on to verification, each with its lens;
    ``result.candidates`` keeps their order. Raises ReviewAborted when a candidate's location no
    longer fits the diff.
    """
    log = log or (lambda _msg: None)
    started = time.monotonic()
    p = _prepare(root, spec, llm, config, log)
    candidates = [Finding.from_draft(d, lens) for d, lens in drafts]
    for f in candidates:
        reason = _location_problem(f, p.by_path, p.view)
        if reason:
            raise ReviewAborted(f"{f.file}:{f.line} 不是这次 diff 里的有效位置：{reason}")
    _finish(llm, p, candidates, config, log, trace)
    p.result.elapsed = time.monotonic() - started
    return p.result


def _finish(llm: LLMClient, p: _Prepared, candidates: list[Finding], config: ReviewConfig, log: Logger,
            trace: Trace | None) -> None:
    """Steps 4 and 5: verify, then adjust severity, set hidden plausible findings aside, dedupe and sort.

    Findings that will not be shown are set aside before dedupe: otherwise a hidden plausible finding
    could be kept in place of a shown one at the same place (it ranks first when it is more severe),
    and the defect would leave the report."""
    result = p.result
    result.candidates = candidates
    if config.verify and candidates:
        _verify_all(llm, p.read_tools, p.context, candidates, config, result, log, trace, p.stop)

    survivors = [f for f in candidates if f.verdict != "refuted"]
    for f in survivors:
        if f.severity == "important" and not p.by_path[f.file].near_change(f.line, CHANGE_SLACK_LINES):
            f.severity = "pre_existing"
            f.note = _join(f.note, SEVERITY_DOWNGRADE_NOTE)
    hidden = [f for f in survivors if f.verdict == "plausible" and not config.show_plausible]
    shown = [f for f in survivors if not (f.verdict == "plausible" and not config.show_plausible)]
    result.hidden_plausible = _dedupe_nearby(hidden, result)
    result.findings = _dedupe_across_lenses(llm, _dedupe_nearby(shown, result), config, result, log, trace)


def _dedupe_nearby(findings: list[Finding], result: ReviewResult) -> list[Finding]:
    """Sorted, without findings of the same category in the same file at most ``DEDUPE_LINE_WINDOW`` lines
    from a better-ranked one."""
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
    """Drop findings that repeat one from another lens. If the model call fails, keep them all."""
    try:
        dupes, run = find_duplicates(llm, findings, strict_tools=config.strict_tools,
                                     trace=trace.child(stage="dedupe") if trace else None)
    except Exception as exc:
        dupes, run = [], _crashed(exc)
    if run is None:
        return findings
    result.usage.add(run.usage)
    if run.status != "ok":
        result.incomplete.append(Incomplete("dedupe", run.status, run.error))
        log(f"跨视角去重未完成（{run.status}：{run.error}），位置相近的问题都保留")
        return findings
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
    total = len(candidates)
    log(f"验证中：{total} 条候选，并发 {min(config.verifier_concurrency, total)}")

    def one(i: int, finding: Finding) -> tuple[Finding, object, AgentResult]:
        draft = FindingDraft(**finding.model_dump(include=set(FindingDraft.model_fields)))
        # candidate = index in result.candidates (the reviewer's order)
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

    for finding, verdict, vres in _parallel(one, max(1, config.verifier_concurrency), stop, range(total), candidates):
        result.usage.add(vres.usage)
        where = f"{finding.file}:{finding.line}"
        if verdict is None:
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
    """An agent run that raised instead of returning: a bug, or an error the LLM client does not turn into
    an LLMError. It ends only its own lens, candidate or dedupe call, as a failed run does; the paid
    results of the others are kept. The calls it made before raising are not counted in the usage."""
    return AgentResult(status="error", error=f"{type(exc).__name__}: {exc}")


def _parallel(fn: Callable[..., T], workers: int, stop: threading.Event, *items: Iterable) -> Iterator[T]:
    """``fn`` over ``items`` on ``workers`` threads, yielding results in order. When the wait ends early
    (Ctrl-C, or ``fn`` raising, whichever item it was), ``stop`` tells the agents still running to end
    before their next turn, and nothing waits for them: an interrupted review returns at once instead of
    after every lens. Their threads still finish their model call before the process can exit."""
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(fn, *args) for args in zip(*items)]
        index = {f: i for i, f in enumerate(futures)}
        done: dict[int, T] = {}
        n = 0
        for future in as_completed(futures):
            done[index[future]] = future.result()  # raises at once, not after the items before it
            while n in done:
                yield done.pop(n)
                n += 1
    except BaseException:
        stop.set()
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _location_problem(finding: Finding, by_path: dict[str, FileDiff], view: RepoView) -> str | None:
    if finding.file not in by_path:
        return "文件不在本次 diff 中"
    count = view.line_count(finding.file)
    if count is None:
        return "无法读取该文件"
    if not 1 <= finding.line <= count:
        return f"行号超出文件范围（共 {count} 行）"
    return None


def _load_conventions(view: RepoView) -> str:
    parts = []
    for name in CONVENTION_FILES:
        try:
            text = view.read_text(name)
        except (AccessDenied, FileNotFoundError, GitError):
            continue
        if len(text) > CONVENTION_MAX_CHARS:
            text = text[:CONVENTION_MAX_CHARS] + "\n…[已截断]"
        parts.append(f"## {name}\n{text.strip()}")
    return "\n\n".join(parts)


def _join(a: str, b: str) -> str:
    return f"{a}；{b}" if a else b
