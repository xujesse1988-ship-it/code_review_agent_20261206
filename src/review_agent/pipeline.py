"""The review pipeline: collect → prepare → review → check → verify → adjust and dedupe.

Only the review and verify steps call the model; everything else is plain code.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .agent_loop import AgentResult, Logger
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


class ReviewAborted(Exception):
    """The review cannot start: nothing to review, diff too large, or a git error."""


@dataclass
class ReviewConfig:
    lens: str = "logic"
    effort: str = "high"
    max_tokens: int = 16_000
    reviewer_max_turns: int = 30
    verifier_max_turns: int = 15
    verify: bool = True
    show_nits: bool = False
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
    dropped: list[Dropped] = field(default_factory=list)
    incomplete: list[Incomplete] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    elapsed: float = 0.0
    reviewer_ok: bool = True
    reviewer_turns: int = 0
    reviewer_tool_calls: int = 0

    @property
    def additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions for f in self.files)


def run_review(
    root: Path,
    spec: DiffSpec,
    llm: LLMClient,
    config: ReviewConfig,
    log: Logger | None = None,
    tool_log: Logger | None = None,
) -> ReviewResult:
    """Run one review. ``log`` gets stage progress; ``tool_log`` gets every reviewer tool call."""
    log = log or (lambda _msg: None)
    started = time.monotonic()

    # 1. collect and prepare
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
    context = build_context(diff_text, commit_message, conventions)
    read_tools = build_read_tools(view)

    result = ReviewResult(
        description=raw.description,
        snapshot=raw.snapshot,
        model=getattr(llm, "model", "?"),
        files=kept,
        skipped=skipped,
        redactions=n_diff + n_msg + n_conv,
    )
    log(f"审查范围：{raw.description}，{len(kept)} 个文件，+{result.additions}/-{result.deletions} 行")

    # 2. review
    log(f"审查中（{config.lens} 视角）…")
    drafts, rres = review(
        llm,
        read_tools,
        context,
        lens=config.lens,
        effort=config.effort,
        max_turns=config.reviewer_max_turns,
        max_tokens=config.max_tokens,
        strict_tools=config.strict_tools,
        log=tool_log,
    )
    result.usage.add(rres.usage)
    result.reviewer_turns, result.reviewer_tool_calls = rres.turns, rres.tool_calls
    if rres.status != "ok":
        result.reviewer_ok = False
        result.incomplete.append(Incomplete(f"reviewer:{config.lens}", rres.status, rres.error))
    log(f"候选问题 {len(drafts)} 条（{rres.turns} 轮，{rres.tool_calls} 次工具调用）")

    # 3. code checks before spending verifier calls
    by_path = {f.path: f for f in kept if f.status != "deleted"}
    candidates: list[Finding] = []
    for i, draft in enumerate(drafts):
        finding = Finding.from_draft(draft, config.lens)
        if i >= MAX_FINDINGS_PER_LENS:
            result.dropped.append(Dropped(finding, f"超过每个视角 {MAX_FINDINGS_PER_LENS} 条的上限"))
            continue
        reason = _location_problem(finding, by_path, view)
        if reason:
            result.dropped.append(Dropped(finding, reason))
            continue
        if finding.severity == "nit" and not config.show_nits:
            result.hidden_nits += 1
            continue
        candidates.append(finding)

    # 4. verify
    if config.verify and candidates:
        _verify_all(llm, read_tools, context, candidates, config, result, log)

    # 5. adjust severity, dedupe, sort
    survivors = [f for f in candidates if f.verdict != "refuted"]
    for f in survivors:
        if f.severity == "important" and not by_path[f.file].near_change(f.line, CHANGE_SLACK_LINES):
            f.severity = "pre_existing"
            f.note = _join(f.note, "行号不在改动附近，已从 important 调整为 pre_existing")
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
    result.findings = final
    result.elapsed = time.monotonic() - started
    return result


def _verify_all(
    llm: LLMClient,
    read_tools: list,
    context: str,
    candidates: list[Finding],
    config: ReviewConfig,
    result: ReviewResult,
    log: Logger,
) -> None:
    total = len(candidates)
    log(f"验证中：{total} 条候选，并发 {min(config.verifier_concurrency, total)}")

    def one(finding: Finding) -> tuple[Finding, object, AgentResult]:
        draft = FindingDraft(**finding.model_dump(include=set(FindingDraft.model_fields)))
        verdict, vres = verify(
            llm,
            read_tools,
            context,
            draft,
            effort=config.effort,
            max_turns=config.verifier_max_turns,
            max_tokens=config.max_tokens,
            strict_tools=config.strict_tools,
        )
        return finding, verdict, vres

    with ThreadPoolExecutor(max_workers=max(1, config.verifier_concurrency)) as pool:
        for finding, verdict, vres in pool.map(one, candidates):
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
