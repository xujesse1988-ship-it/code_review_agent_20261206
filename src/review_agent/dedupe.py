"""Cross-lens dedupe: two lenses may report one defect at nearly the same place.

Code picks the candidates: findings from different lenses in the same file, at most
``CROSS_LENS_WINDOW`` lines apart, linked into groups. One low-effort model call without
read tools says which of them describe the same defect; code keeps the best-ranked finding
of each such set and drops the rest. Two findings from the same lens never end up merged into
one, not even through a third finding or a chain of sets: the reviewer reported them as
separate problems (same-lens repeats are the pipeline's own code check).
"""

from __future__ import annotations

from dataclasses import dataclass

from .agent_loop import AgentResult, AgentSpec, run_agent
from .calllog import Trace
from .llm import LLMClient
from .models import Finding, SubmitDuplicates
from .prompts import DEDUPE_NUDGE, DEDUPE_SYSTEM, dedupe_user_message
from .tools import SUBMIT_DUPLICATES, SUBMIT_DUPLICATES_TOOL, ToolRegistry

CROSS_LENS_WINDOW = 5  # the same window the eval uses to pair a finding with a gold bug
DEDUPE_EFFORT = "low"
DEDUPE_MAX_TURNS = 2  # one answer, plus one reminder if it forgets to submit
DEDUPE_MAX_TOKENS = 8_000


@dataclass
class Duplicate:
    dropped: Finding
    kept: Finding
    reason: str


def nearby_groups(findings: list[Finding], window: int = CROSS_LENS_WINDOW) -> list[list[Finding]]:
    """Groups of two or more findings, linked by being in the same file, from different lenses and at
    most ``window`` lines apart. Groups and their members keep the order of ``findings``."""
    parent = list(range(len(findings)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(findings):
        for j in range(i + 1, len(findings)):
            b = findings[j]
            if a.file == b.file and a.lens != b.lens and abs(a.line - b.line) <= window:
                parent[root(j)] = root(i)
    groups: dict[int, list[Finding]] = {}
    for i, f in enumerate(findings):
        groups.setdefault(root(i), []).append(f)
    return [g for g in groups.values() if len(g) > 1]


def find_duplicates(
    llm: LLMClient,
    findings: list[Finding],
    *,
    strict_tools: bool,
    trace: Trace | None = None,
) -> tuple[list[Duplicate], AgentResult | None]:
    """The findings that repeat one from another lens, each with the finding it repeats.

    No model call (and None for the run) when no two findings from different lenses are close.
    When the call fails, nothing is dropped and the run says why.
    """
    groups = nearby_groups(findings)
    if not groups:
        return [], None
    by_id: dict[str, Finding] = {}
    group_of: dict[str, int] = {}
    labelled: list[list[tuple[str, Finding]]] = []
    for n, group in enumerate(groups):
        items = []
        for f in group:
            fid = f"F{len(by_id) + 1}"
            by_id[fid], group_of[fid] = f, n
            items.append((fid, f))
        labelled.append(items)
    spec = AgentSpec(
        system=DEDUPE_SYSTEM,
        user=dedupe_user_message(labelled),
        registry=ToolRegistry([SUBMIT_DUPLICATES_TOOL]),
        submit_tool=SUBMIT_DUPLICATES,
        submit_model=SubmitDuplicates,
        max_turns=DEDUPE_MAX_TURNS,
        effort=DEDUPE_EFFORT,
        max_tokens=DEDUPE_MAX_TOKENS,
        strict_tools=strict_tools,
        nudge=DEDUPE_NUDGE,
    )
    result = run_agent(llm, spec, trace=trace)
    if not isinstance(result.output, SubmitDuplicates):
        return [], result
    return apply_sets(result.output, by_id, group_of), result


def apply_sets(answer: SubmitDuplicates, by_id: dict[str, Finding], group_of: dict[str, int]) -> list[Duplicate]:
    """Turn the model's sets into drops. A set naming unknown ids loses them; a set spanning groups is
    ignored. The findings merged so far form clusters, one per defect, each led by its best-ranked
    finding and holding at most one finding per lens. A set joins the clusters of its members, unless
    two of them hold findings from the same lens: that lens's reviewer reported them as separate
    problems, so the answer is in doubt and the set is ignored (in doubt, keep both)."""
    replaced: dict[int, Finding] = {}  # id() of a dropped finding → the finding kept in its place
    lenses: dict[int, set[str]] = {}  # id() of a cluster's lead → the lenses in its cluster
    reasons: dict[int, tuple[Finding, str]] = {}

    def resolve(f: Finding) -> Finding:
        while id(f) in replaced:
            f = replaced[id(f)]
        return f

    for s in answer.duplicates:
        names = [i for i in dict.fromkeys(x.strip() for x in s.ids) if i in by_id]
        if len(names) < 2 or len({group_of[i] for i in names}) > 1:
            continue
        leads = list({id(f): f for f in (resolve(by_id[i]) for i in names)}.values())
        if len(leads) < 2:
            continue
        clusters = [lenses.get(id(f), {f.lens}) for f in leads]
        joined = set().union(*clusters)
        if len(joined) < sum(len(c) for c in clusters):
            continue
        kept = min(leads, key=Finding.sort_key)
        lenses[id(kept)] = joined
        for m in leads:
            if m is not kept:
                replaced[id(m)] = kept
                reasons[id(m)] = (m, s.reason.strip())
    return [Duplicate(f, resolve(f), reason) for f, reason in reasons.values()]
