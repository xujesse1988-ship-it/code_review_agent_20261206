from __future__ import annotations

from review_agent.dedupe import apply_sets, nearby_groups
from review_agent.models import Finding, SubmitDuplicates


def make(line: int, lens: str, *, file: str = "a.py", severity: str = "important", verdict: str | None = "confirmed",
         category: str | None = None) -> Finding:
    return Finding(file=file, line=line, severity=severity, category=category or ("logic" if lens == "logic" else
                   "security" if lens == "security" else "api_contract"), summary=f"{lens}@{line}",
                   failure_scenario="x → y", suggested_fix="", lens=lens, verdict=verdict)


def answer(*sets: list[str]) -> SubmitDuplicates:
    return SubmitDuplicates(duplicates=[{"ids": ids, "reason": "同一个缺陷"} for ids in sets])


def test_groups_link_only_nearby_findings_from_different_lenses():
    a, b, c = make(10, "logic"), make(14, "security"), make(19, "api_contract")  # a–b and b–c are 4 and 5 apart
    same_lens = [make(30, "logic"), make(31, "logic")]
    far = [make(50, "logic"), make(56, "security")]  # 6 apart
    other_file = [make(70, "logic"), make(70, "security", file="b.py")]
    groups = nearby_groups([a, b, c, *same_lens, *far, *other_file])
    assert groups == [[a, b, c]]


def ids_for(groups: list[list[Finding]]) -> tuple[dict[str, Finding], dict[str, int]]:
    by_id, group_of = {}, {}
    for n, g in enumerate(groups):
        for f in g:
            fid = f"F{len(by_id) + 1}"
            by_id[fid], group_of[fid] = f, n
    return by_id, group_of


def test_best_ranked_finding_is_kept():
    plausible = make(10, "logic", verdict="plausible")
    confirmed = make(11, "security")
    old = make(12, "api_contract", severity="pre_existing")
    by_id, group_of = ids_for([[plausible, confirmed, old]])
    dupes = apply_sets(answer(["F1", "F2", "F3"]), by_id, group_of)
    assert [(d.dropped.lens, d.kept.lens, d.reason) for d in dupes] == [
        ("logic", "security", "同一个缺陷"), ("api_contract", "security", "同一个缺陷")]


def test_bad_sets_are_ignored():
    g1 = [make(10, "logic"), make(11, "security"), make(12, "logic")]
    g2 = [make(40, "logic"), make(41, "security")]
    by_id, group_of = ids_for([g1, g2])
    dupes = apply_sets(answer(["F1", "F4"],          # spans two groups: ignored
                              ["F2", "F9", " F2 "],  # unknown id and a repeat: one member left, ignored
                              ["F1", "F2", "F3"],    # F1 and F3 are one lens's separate findings: ignored
                              ["F4", "F5"]),
                       by_id, group_of)
    assert [(d.dropped.summary, d.kept.summary) for d in dupes] == [("security@41", "logic@40")]


def test_two_findings_of_one_lens_never_merge_into_another_lens():
    # security ranks first, so merging the set would drop both of logic's findings into it
    a, b, c = make(10, "logic", severity="pre_existing"), make(13, "security"), make(16, "logic", severity="pre_existing")
    by_id, group_of = ids_for([[a, b, c]])
    assert apply_sets(answer(["F1", "F2", "F3"]), by_id, group_of) == []
    # nor through a chain: once logic@10 is in security@13's cluster, logic@16 cannot join it
    dupes = apply_sets(answer(["F1", "F2"], ["F2", "F3"]), by_id, group_of)
    assert [(d.dropped.summary, d.kept.summary) for d in dupes] == [("logic@10", "security@13")]
    # a later set naming the dropped finding stands for its cluster too
    dupes = apply_sets(answer(["F1", "F2"], ["F1", "F3"]), by_id, group_of)
    assert [(d.dropped.summary, d.kept.summary) for d in dupes] == [("logic@10", "security@13")]


def test_chains_end_at_one_survivor():
    a, b, c = make(10, "logic", verdict="plausible"), make(11, "security"), make(12, "api_contract", verdict=None)
    by_id, group_of = ids_for([[a, b, c]])
    # first set keeps b over a; the second names the dropped a with c, so it stands for b
    dupes = apply_sets(answer(["F1", "F2"], ["F1", "F3"]), by_id, group_of)
    assert {(d.dropped.summary, d.kept.summary) for d in dupes} == {("logic@10", "security@11"),
                                                                   ("api_contract@12", "security@11")}
