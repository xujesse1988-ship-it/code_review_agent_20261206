"""The review pipeline: collect → prepare → review → check → verify → adjust and dedupe.

Only the review and verify steps call the model; everything else is plain code.
``verify_candidates`` runs the last two steps alone, on candidates from an earlier review.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .agent_loop import AgentResult, CallRecord, Logger
from .calllog import Trace
from .diff import DiffSpec, FileDiff, get_diff, parse_diff, redact_secrets, render_for_model, skip_reason
from .llm import LLMClient, Usage
from .models import Finding, FindingDraft
from .prompts import MAX_FINDINGS_PER_LENS, build_context
from .repo import AccessDenied, GitError, RepoView, Snapshot
from .reviewer import review
from .tools import build_read_tools
from .verifier import verify

CONVENTION_FILES = ("CLAUDE.md", "AGENTS.md", "CONTRIBUTING.md")
CONVENTION_MAX_CHARS = 6_000
DEDUPE_LINE_WINDOW = 2
CHANGE_SLACK_LINES = 3
SEVERITY_DOWNGRADE_NOTE = "行号不在改动附近，已从 important 调整为 pre_existing"


class ReviewAborted(Exception):
    """The review cannot start: nothing to review, diff too large, or a git error."""


@dataclass
class ReviewConfig:
    lens: str = "logic"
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


@dataclass
class Incomplete:
    stage: str
    status: str
    error: str
    finding: Finding | None = None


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
    reviewer_ok: bool = True
    reviewer_turns: int = 0
    reviewer_tool_calls: int = 0
    # every reviewer tool call in order, kept so a review that ran out of turns can be looked into
    reviewer_calls: list[CallRecord] = field(default_factory=list)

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
    p = _prepare(root, spec, llm, config, log)
    result = p.result

    # 2. review
    log(f"审查中（{config.lens} 视角）…")
    drafts, rres = review(
        llm,
        p.read_tools,
        p.context,
        lens=config.lens,
        effort=config.effort,
        max_turns=config.reviewer_max_turns,
        max_tokens=config.max_tokens,
        strict_tools=config.strict_tools,
        log=tool_log,
        trace=trace.child(stage="reviewer", lens=config.lens) if trace else None,
    )
    result.usage.add(rres.usage)
    result.reviewer_turns, result.reviewer_tool_calls = rres.turns, rres.tool_calls
    result.reviewer_calls = rres.calls
    if rres.status != "ok":
        result.reviewer_ok = False
        result.incomplete.append(Incomplete(f"reviewer:{config.lens}", rres.status, rres.error))
    log(f"候选问题 {len(drafts)} 条（{rres.turns} 轮，{rres.tool_calls} 次工具调用）")

    # 3. code checks before spending verifier calls
    candidates: list[Finding] = []
    for i, draft in enumerate(drafts):
        finding = Finding.from_draft(draft, config.lens)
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
    drafts: list[FindingDraft],
    log: Logger | None = None,
    trace: Trace | None = None,
) -> ReviewResult:
    """Verify, adjust and dedupe the given candidates, without running the reviewer.

    For comparing verifier prompts on the same candidates (eval --reverify). ``drafts`` are what
    an earlier review of the same ``spec`` passed on to verification; ``result.candidates`` keeps
    their order. Raises ReviewAborted when a candidate's location no longer fits the diff.
    """
    log = log or (lambda _msg: None)
    started = time.monotonic()
    p = _prepare(root, spec, llm, config, log)
    candidates = [Finding.from_draft(d, config.lens) for d in drafts]
    for f in candidates:
        reason = _location_problem(f, p.by_path, p.view)
        if reason:
            raise ReviewAborted(f"{f.file}:{f.line} 不是这次 diff 里的有效位置：{reason}")
    _finish(llm, p, candidates, config, log, trace)
    p.result.elapsed = time.monotonic() - started
    return p.result


def _finish(llm: LLMClient, p: _Prepared, candidates: list[Finding], config: ReviewConfig, log: Logger,
            trace: Trace | None) -> None:
    """Steps 4 and 5: verify, then adjust severity, hide plausible findings, dedupe and sort."""
    result = p.result
    result.candidates = candidates
    if config.verify and candidates:
        _verify_all(llm, p.read_tools, p.context, candidates, config, result, log, trace)

    survivors = [f for f in candidates if f.verdict != "refuted"]
    for f in survivors:
        if f.severity == "important" and not p.by_path[f.file].near_change(f.line, CHANGE_SLACK_LINES):
            f.severity = "pre_existing"
            f.note = _join(f.note, SEVERITY_DOWNGRADE_NOTE)
    final: list[Finding] = []
    for f in sorted(survivors, key=Finding.sort_key):
        dup = next(
            (k for k in final if k.file == f.file and k.category == f.category and abs(k.line - f.line) <= DEDUPE_LINE_WINDOW),
            None,
        )
        if dup:
            result.dropped.append(Dropped(f, f"与 {dup.file}:{dup.line} 重复"))
        else:
            final.append(f)
    result.findings = [f for f in final if f.verdict != "plausible" or config.show_plausible]
    result.hidden_plausible = [f for f in final if f.verdict == "plausible" and not config.show_plausible]


def _verify_all(
    llm: LLMClient,
    read_tools: list,
    context: str,
    candidates: list[Finding],
    config: ReviewConfig,
    result: ReviewResult,
    log: Logger,
    trace: Trace | None,
) -> None:
    total = len(candidates)
    log(f"验证中：{total} 条候选，并发 {min(config.verifier_concurrency, total)}")

    def one(i: int, finding: Finding) -> tuple[Finding, object, AgentResult]:
        draft = FindingDraft(**finding.model_dump(include=set(FindingDraft.model_fields)))
        # candidate = index in result.candidates (the reviewer's order)
        tagged = trace.child(stage="verifier", candidate=i, where=f"{finding.file}:{finding.line}") if trace else None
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
        )
        return finding, verdict, vres

    with ThreadPoolExecutor(max_workers=max(1, config.verifier_concurrency)) as pool:
        for finding, verdict, vres in pool.map(one, range(total), candidates):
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
