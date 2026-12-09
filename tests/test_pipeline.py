from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FakeLLM, git, tool_turn
from review_agent.diff import DiffSpec
from review_agent.llm import LLMError
from review_agent.models import FindingDraft
from review_agent.pipeline import ReviewAborted, ReviewConfig, run_review, verify_candidates
from review_agent.prompts import DEDUPE_SYSTEM, LENS_NAMES, LENSES, REVIEWER_SYSTEM

HEAD = DiffSpec("commit", commit="HEAD")


def finding(line: int, *, file: str = "src/calc.ts", severity: str = "important", summary: str = "",
            category: str = "logic") -> dict:
    return {
        "file": file,
        "line": line,
        "severity": severity,
        "category": category,
        "summary": summary or f"第 {line} 行的问题",
        "failure_scenario": "某个输入 → 错误结果",
        "suggested_fix": "",
    }


def candidate_of(messages: list[dict]) -> dict:
    user = messages[1]["content"]
    return json.loads(user.rsplit("<candidate>\n", 1)[1].split("\n</candidate>", 1)[0])


def lens_of(messages: list[dict]) -> str:
    return next(name for name, text in LENSES.items() if messages[1]["content"].endswith(text))


def responder(findings: list[dict], verdicts: dict | None = None, reviewer_error: Exception | None = None, *,
              lens_findings: dict[str, list[dict]] | None = None, duplicates: list[dict] | Exception | None = None,
              failing_lenses: tuple[str, ...] = LENS_NAMES):
    """Every reviewer reads one file then submits: the logic_api lens ``findings``, the other its entry in
    ``lens_findings`` (none by default). ``reviewer_error`` is raised by the ``failing_lenses``. The
    verifier answers by candidate line; the dedupe call submits ``duplicates`` (or raises it)."""
    verdicts = verdicts or {}
    lens_findings = {"logic_api": findings, **(lens_findings or {})}

    def respond(messages, tools):
        if messages[0]["content"] == REVIEWER_SYSTEM:
            lens = lens_of(messages)
            if reviewer_error and lens in failing_lenses:
                raise reviewer_error
            if messages[-1]["role"] == "user":
                return tool_turn(("read_file", {"path": "src/calc.ts", "start_line": 1, "end_line": 20}))
            return tool_turn(("submit_findings", {"findings": lens_findings.get(lens, [])}))
        if messages[0]["content"] == DEDUPE_SYSTEM:
            if isinstance(duplicates, Exception):
                raise duplicates
            return tool_turn(("submit_duplicates", {"duplicates": duplicates or []}))
        line = candidate_of(messages)["line"]
        verdict = verdicts.get(line, "confirmed")
        if isinstance(verdict, Exception):
            raise verdict
        return tool_turn(("submit_verdict", {"verdict": verdict, "evidence": f"读了 src/calc.ts:{line}"}))

    return respond


def reviewer_calls(llm: FakeLLM) -> list[dict]:
    return [c for c in llm.calls if c["messages"][0]["content"] == REVIEWER_SYSTEM]


def verifier_calls(llm: FakeLLM) -> list[dict]:
    return [c for c in llm.calls if c["messages"][0]["content"] not in (REVIEWER_SYSTEM, DEDUPE_SYSTEM)]


def dedupe_calls(llm: FakeLLM) -> list[dict]:
    return [c for c in llm.calls if c["messages"][0]["content"] == DEDUPE_SYSTEM]


def test_full_flow_checks_verifies_and_filters(repo: Path):
    llm = FakeLLM(responder(
        [
            finding(3, summary="循环越界"),
            finding(10, summary="空数组除零"),
            finding(4, file="src/use.ts"),
            finding(999),
            finding(6, severity="nit"),
        ],
        verdicts={3: "confirmed", 10: "refuted"},
    ))
    result = run_review(repo, HEAD, llm, ReviewConfig())

    assert result.reviewer_ok
    assert [(f.file, f.line, f.verdict) for f in result.findings] == [("src/calc.ts", 3, "confirmed")]
    assert result.findings[0].evidence == "读了 src/calc.ts:3"
    assert result.hidden_nits == 1
    reasons = {(d.finding.file, d.finding.line): d.reason for d in result.dropped}
    assert reasons == {
        ("src/use.ts", 4): "文件不在本次 diff 中",
        ("src/calc.ts", 999): "行号超出文件范围（共 15 行）",
        ("src/calc.ts", 10): "verifier 判定不成立",
    }
    # Only the two candidates that passed the code checks were verified.
    assert sorted(candidate_of(c["messages"])["line"] for c in verifier_calls(llm)) == [3, 10]
    # two lenses, two turns each, then two verifiers; no two lenses reported near each other, so no dedupe
    assert sorted(lens_of(c["messages"]) for c in reviewer_calls(llm)) == sorted(LENS_NAMES * 2)
    assert result.usage.requests == 2 * 2 + 2 and not dedupe_calls(llm)
    assert [(r.lens, r.status, r.turns, r.submitted) for r in result.reviewers] == [
        ("logic_api", "ok", 2, 5), ("security_concurrency", "ok", 2, 0)]
    assert (result.additions, result.deletions) == (1, 4)


def test_model_sees_numbered_diff_and_shared_prefix(repo: Path):
    llm = FakeLLM(responder([finding(3)]))
    run_review(repo, HEAD, llm, ReviewConfig())

    reviewer_user = reviewer_calls(llm)[0]["messages"][1]["content"]
    verifier_user = verifier_calls(llm)[0]["messages"][1]["content"]
    assert "     3 +|   for (let i = 0; i <= items.length; i++) {" in reviewer_user
    assert "<commit_message>\nrefactor: simplify calc\n</commit_message>" in reviewer_user
    assert "<lens>" in reviewer_user
    # The context block is byte-identical in both roles, so it can be served from cache.
    context = reviewer_user.split("\n\n<lens>")[0]
    assert verifier_user.startswith(context + "\n\n<candidate>")
    # Reviewer tools end with submit_findings, verifier tools with submit_verdict.
    assert reviewer_calls(llm)[0]["tools"][-1]["function"]["name"] == "submit_findings"
    assert verifier_calls(llm)[0]["tools"][-1]["function"]["name"] == "submit_verdict"


def test_downgrade_dedupe_and_sort_without_verifier(repo: Path):
    llm = FakeLLM(responder([finding(14, summary="离改动很远"), finding(3), finding(4, summary="重复")]))
    result = run_review(repo, HEAD, llm, ReviewConfig(verify=False))

    assert not verifier_calls(llm)
    assert [(f.line, f.severity, f.verdict) for f in result.findings] == [(3, "important", None), (14, "pre_existing", None)]
    assert "调整为 pre_existing" in result.findings[1].note
    assert [(d.finding.line, d.reason) for d in result.dropped] == [(4, "与 src/calc.ts:3 重复")]


def test_findings_over_cap_are_dropped(repo: Path):
    llm = FakeLLM(responder([finding(n) for n in (1, 3, 5, 7, 9, 11, 13)]))
    result = run_review(repo, HEAD, llm, ReviewConfig(verify=False))
    capped = [d.finding.line for d in result.dropped if "上限" in d.reason]
    assert capped == [11, 13]


def test_show_nits(repo: Path):
    llm = FakeLLM(responder([finding(3, severity="nit")]))
    result = run_review(repo, HEAD, llm, ReviewConfig(show_nits=True))
    assert [(f.severity, f.verdict) for f in result.findings] == [("nit", "confirmed")]
    assert result.hidden_nits == 0


def test_verifier_failure_keeps_finding_unverified(repo: Path):
    llm = FakeLLM(responder([finding(3), finding(10)], verdicts={3: LLMError("http_500", "boom")}))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    by_line = {f.line: f for f in result.findings}
    assert by_line[3].verdict is None and "验证未完成（error）" in by_line[3].note
    assert by_line[10].verdict == "confirmed"
    assert [(i.stage, i.status) for i in result.incomplete] == [("verifier", "error")]
    assert result.reviewer_ok


def test_reviewer_failure_is_reported(repo: Path):
    llm = FakeLLM(responder([], reviewer_error=LLMError("rate_limit", "slow down")))
    result = run_review(repo, HEAD, llm, ReviewConfig(lenses=("logic_api",)))
    assert not result.reviewer_ok and result.findings == []
    assert result.incomplete[0].stage == "reviewer:logic_api" and "slow down" in result.incomplete[0].error


def test_aborts_on_empty_or_oversized_diff(repo: Path):
    llm = FakeLLM(responder([]))
    with pytest.raises(ReviewAborted, match="没有需要审查"):
        run_review(repo, DiffSpec("worktree"), llm, ReviewConfig())
    with pytest.raises(ReviewAborted, match="超过上限"):
        run_review(repo, HEAD, llm, ReviewConfig(max_diff_lines=2))
    with pytest.raises(ReviewAborted):
        run_review(repo, DiffSpec("commit", commit="no-such-rev"), llm, ReviewConfig())
    assert llm.calls == []


def test_secrets_redacted_and_conventions_included(repo: Path):
    (repo / "CLAUDE.md").write_text("所有金额以分为单位存储。\n")
    (repo / "src" / "config.ts").write_text('export const apiKey = "super-secret-value-123";\n')
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "add config")
    llm = FakeLLM(responder([]))
    result = run_review(repo, HEAD, llm, ReviewConfig())

    sent = json.dumps([c["messages"] for c in llm.calls], ensure_ascii=False)
    assert "super-secret-value-123" not in sent
    assert "[REDACTED]" in sent
    assert result.redactions == 1
    assert "<repo_conventions>\n## CLAUDE.md\n所有金额以分为单位存储。" in reviewer_calls(llm)[0]["messages"][1]["content"]


def test_candidates_keep_reviewer_order_and_plausible_is_hidden(repo: Path):
    llm = FakeLLM(responder([finding(10), finding(3), finding(14)], verdicts={10: "refuted", 14: "plausible"}))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [f.line for f in result.candidates] == [10, 3, 14]
    assert [f.line for f in result.findings] == [3]
    assert [(f.line, f.verdict) for f in result.hidden_plausible] == [(14, "plausible")]
    assert all(any(f is c for c in result.candidates) for f in result.findings + result.hidden_plausible)

    shown = run_review(repo, HEAD, FakeLLM(responder([finding(3), finding(14)], verdicts={14: "plausible"})),
                       ReviewConfig(show_plausible=True))
    assert [f.line for f in shown.findings] == [3, 14] and shown.hidden_plausible == []


def test_verify_candidates_runs_only_the_verifier(repo: Path):
    llm = FakeLLM(responder([], verdicts={10: "refuted"}))
    drafts = [(FindingDraft(**finding(10)), "logic_api"), (FindingDraft(**finding(3)), "logic_api")]
    result = verify_candidates(repo, HEAD, llm, ReviewConfig(), drafts)
    assert not reviewer_calls(llm) and len(verifier_calls(llm)) == 2
    assert [(f.line, f.verdict) for f in result.candidates] == [(10, "refuted"), (3, "confirmed")]
    assert [f.line for f in result.findings] == [3]

    with pytest.raises(ReviewAborted, match="不是这次 diff 里的有效位置"):
        verify_candidates(repo, HEAD, llm, ReviewConfig(), [(FindingDraft(**finding(4, file="src/use.ts")), "logic_api")])


SECURITY_AT_4 = {"security_concurrency": [finding(4, summary="越界读取泄露相邻内存", category="security")]}


def test_lenses_review_in_parallel_and_repeats_across_lenses_are_merged(repo: Path):
    llm = FakeLLM(responder([finding(3, summary="循环越界")], lens_findings=SECURITY_AT_4,
                            duplicates=[{"ids": ["F1", "F2"], "reason": "都是 i <= length 越界"}]))
    result = run_review(repo, HEAD, llm, ReviewConfig())

    assert [(f.lens, f.category) for f in result.candidates] == [("logic_api", "logic"), ("security_concurrency", "security")]
    assert [(f.line, f.lens) for f in result.findings] == [(3, "logic_api")]
    assert result.findings[0].note == "security_concurrency 视角也报告了这个问题"
    assert [(d.finding.line, d.reason) for d in result.dropped] == [
        (4, "与 src/calc.ts:3（logic_api 视角）是同一个问题：都是 i <= length 越界")]
    # one dedupe call, without read tools, showing the two findings under their ids
    (call,) = dedupe_calls(llm)
    assert [t["function"]["name"] for t in call["tools"]] == ["submit_duplicates"]
    assert call["effort"] == "low"
    user = call["messages"][1]["content"]
    assert "[F1] src/calc.ts:3 · logic_api 视角 · logic\n问题：循环越界" in user
    assert "[F2] src/calc.ts:4 · security_concurrency 视角 · security\n问题：越界读取泄露相邻内存" in user


def test_nearby_findings_kept_when_dedupe_says_different_or_fails(repo: Path):
    llm = FakeLLM(responder([finding(3)], lens_findings=SECURITY_AT_4, duplicates=[]))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [(f.line, f.lens) for f in result.findings] == [(3, "logic_api"), (4, "security_concurrency")]
    assert len(dedupe_calls(llm)) == 1

    llm = FakeLLM(responder([finding(3)], lens_findings=SECURITY_AT_4, duplicates=LLMError("http_500", "boom")))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [(f.line, f.lens) for f in result.findings] == [(3, "logic_api"), (4, "security_concurrency")]
    assert [(i.stage, i.status) for i in result.incomplete] == [("dedupe", "error")]
    assert result.reviewer_ok  # a failed dedupe does not make the review incomplete


def test_no_dedupe_call_within_one_lens_or_for_refuted_findings(repo: Path):
    # logic_api 3 and 6 are one lens's separate findings; security_concurrency 4 is refuted before dedupe
    llm = FakeLLM(responder([finding(3), finding(6)], lens_findings=SECURITY_AT_4, verdicts={4: "refuted"}))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert not dedupe_calls(llm)
    assert [(f.line, f.lens) for f in result.findings] == [(3, "logic_api"), (6, "logic_api")]


def test_one_failed_lens_makes_the_review_incomplete_but_keeps_the_others(repo: Path):
    llm = FakeLLM(responder([finding(3)], reviewer_error=LLMError("rate_limit", "slow down"),
                            failing_lenses=("security_concurrency",)))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert not result.reviewer_ok
    assert [(i.stage, i.status) for i in result.incomplete] == [("reviewer:security_concurrency", "error")]
    assert [(f.line, f.verdict) for f in result.findings] == [(3, "confirmed")]
    assert [(r.lens, r.status) for r in result.reviewers][:2] == [("logic_api", "ok"), ("security_concurrency", "error")]


def test_chosen_lenses_only(repo: Path):
    llm = FakeLLM(responder([finding(3)], lens_findings=SECURITY_AT_4))
    result = run_review(repo, HEAD, llm, ReviewConfig(lenses=("security_concurrency",)))
    assert {lens_of(c["messages"]) for c in reviewer_calls(llm)} == {"security_concurrency"}
    assert [(f.line, f.lens) for f in result.findings] == [(4, "security_concurrency")]
    for bad in ((), ("logic_api", "style"), ("logic_api", "logic_api"), ("logic",)):  # logic: merged on 2026-12-09
        with pytest.raises(ReviewAborted, match="视角要从"):
            run_review(repo, HEAD, llm, ReviewConfig(lenses=bad))


def test_verify_candidates_keeps_each_lens(repo: Path):
    llm = FakeLLM(responder([], duplicates=[{"ids": ["F1", "F2"], "reason": "同一个"}]))
    drafts = [(FindingDraft(**finding(3)), "logic_api"),
              (FindingDraft(**finding(4, category="security")), "security_concurrency")]
    result = verify_candidates(repo, HEAD, llm, ReviewConfig(), drafts)
    assert [(f.line, f.lens) for f in result.candidates] == [(3, "logic_api"), (4, "security_concurrency")]
    assert [(f.line, f.lens) for f in result.findings] == [(3, "logic_api")]
    assert result.reviewers == [] and result.reviewer_ok


def test_a_raising_item_ends_the_wait_at_once():
    import threading
    import time

    from review_agent.pipeline import _parallel

    stop, release, busy = threading.Event(), threading.Event(), threading.Event()

    def work(i: int) -> int:
        if i == 0:
            busy.set()
            release.wait(timeout=5)  # an agent in the middle of a model call
            return i
        busy.wait(timeout=5)  # raise only once item 0 is under way
        raise RuntimeError("bug")

    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError):
            list(_parallel(work, 2, stop, [0, 1]))
        # neither waits for item 0: not to yield it first, nor to shut the pool down
        assert stop.is_set() and time.monotonic() - started < 2
    finally:
        release.set()


def test_parallel_yields_in_order():
    import threading
    import time

    from review_agent.pipeline import _parallel

    stop = threading.Event()
    out = list(_parallel(lambda i, x: (time.sleep(0.05 * (3 - i)), x)[1], 3, stop, range(3), "abc"))
    assert out == ["a", "b", "c"] and not stop.is_set()


def test_a_crash_ends_only_its_own_lens_candidate_or_dedupe(repo: Path):
    # a bug, not an LLMError: run_agent lets it through
    llm = FakeLLM(responder([finding(3)], reviewer_error=RuntimeError("bug"), failing_lenses=("security_concurrency",)))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [(i.stage, i.status, i.error) for i in result.incomplete] == [("reviewer:security_concurrency", "error", "RuntimeError: bug")]
    assert [(f.line, f.verdict) for f in result.findings] == [(3, "confirmed")]

    llm = FakeLLM(responder([finding(3), finding(10)], verdicts={3: RuntimeError("bug")}))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [(i.stage, i.status) for i in result.incomplete] == [("verifier", "error")]
    assert [(f.line, f.verdict) for f in result.findings] == [(10, "confirmed"), (3, None)]
    assert "验证未完成（error）" in result.findings[1].note

    llm = FakeLLM(responder([finding(3)], lens_findings=SECURITY_AT_4, duplicates=RuntimeError("bug")))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [(f.line, f.lens) for f in result.findings] == [(3, "logic_api"), (4, "security_concurrency")]
    assert [(i.stage, i.status) for i in result.incomplete] == [("dedupe", "error")]


def test_a_hidden_plausible_finding_never_stands_in_for_a_shown_one(repo: Path):
    # across lenses: the plausible one ranks first (important), so the dedupe would have kept it, then hidden it
    llm = FakeLLM(responder([finding(3)], verdicts={3: "plausible"},
                            lens_findings={"security_concurrency": [finding(4, severity="pre_existing", category="security")]},
                            duplicates=[{"ids": ["F1", "F2"], "reason": "同一个"}]))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [(f.line, f.lens) for f in result.findings] == [(4, "security_concurrency")]
    assert [(f.line, f.lens) for f in result.hidden_plausible] == [(3, "logic_api")]
    assert not dedupe_calls(llm)  # one shown finding: nothing to compare it with
    # within one lens, by the code check
    llm = FakeLLM(responder([finding(3), finding(4, severity="pre_existing")], verdicts={3: "plausible"}))
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert [f.line for f in result.findings] == [4]
    assert [f.line for f in result.hidden_plausible] == [3]
    # shown together, they are deduped as before
    result = run_review(repo, HEAD, llm, ReviewConfig(show_plausible=True))
    assert [(f.line, f.verdict) for f in result.findings] == [(3, "plausible")]
    assert [(d.finding.line, d.kept.line) for d in result.dropped] == [(4, 3)]
