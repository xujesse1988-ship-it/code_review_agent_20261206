from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FakeLLM, git, tool_turn
from review_agent.diff import DiffSpec
from review_agent.llm import LLMError
from review_agent.models import FindingDraft
from review_agent.pipeline import ReviewAborted, ReviewConfig, run_review, verify_candidates
from review_agent.prompts import REVIEWER_SYSTEM

HEAD = DiffSpec("commit", commit="HEAD")


def finding(line: int, *, file: str = "src/calc.ts", severity: str = "important", summary: str = "") -> dict:
    return {
        "file": file,
        "line": line,
        "severity": severity,
        "category": "logic",
        "summary": summary or f"第 {line} 行的问题",
        "failure_scenario": "某个输入 → 错误结果",
        "suggested_fix": "",
    }


def candidate_of(messages: list[dict]) -> dict:
    user = messages[1]["content"]
    return json.loads(user.rsplit("<candidate>\n", 1)[1].split("\n</candidate>", 1)[0])


def responder(findings: list[dict], verdicts: dict | None = None, reviewer_error: Exception | None = None):
    """Reviewer reads one file then submits ``findings``; verifier answers by candidate line."""
    verdicts = verdicts or {}

    def respond(messages, tools):
        if messages[0]["content"] == REVIEWER_SYSTEM:
            if reviewer_error:
                raise reviewer_error
            if messages[-1]["role"] == "user":
                return tool_turn(("read_file", {"path": "src/calc.ts", "start_line": 1, "end_line": 20}))
            return tool_turn(("submit_findings", {"findings": findings}))
        line = candidate_of(messages)["line"]
        verdict = verdicts.get(line, "confirmed")
        if isinstance(verdict, Exception):
            raise verdict
        return tool_turn(("submit_verdict", {"verdict": verdict, "evidence": f"读了 src/calc.ts:{line}"}))

    return respond


def reviewer_calls(llm: FakeLLM) -> list[dict]:
    return [c for c in llm.calls if c["messages"][0]["content"] == REVIEWER_SYSTEM]


def verifier_calls(llm: FakeLLM) -> list[dict]:
    return [c for c in llm.calls if c["messages"][0]["content"] != REVIEWER_SYSTEM]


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
    assert result.usage.requests == 4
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
    result = run_review(repo, HEAD, llm, ReviewConfig())
    assert not result.reviewer_ok and result.findings == []
    assert result.incomplete[0].stage == "reviewer:logic" and "slow down" in result.incomplete[0].error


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
    drafts = [FindingDraft(**finding(10)), FindingDraft(**finding(3))]
    result = verify_candidates(repo, HEAD, llm, ReviewConfig(), drafts)
    assert not reviewer_calls(llm) and len(verifier_calls(llm)) == 2
    assert [(f.line, f.verdict) for f in result.candidates] == [(10, "refuted"), (3, "confirmed")]
    assert [f.line for f in result.findings] == [3]

    with pytest.raises(ReviewAborted, match="不是这次 diff 里的有效位置"):
        verify_candidates(repo, HEAD, llm, ReviewConfig(), [FindingDraft(**finding(4, file="src/use.ts"))])
