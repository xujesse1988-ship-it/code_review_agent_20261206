from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FakeLLM, scripted, text_turn, tool_turn
from review_agent.agent_loop import run_agent
from review_agent.calllog import CallLog
from review_agent.diff import DiffSpec
from review_agent.llm import LLMError
from review_agent.pipeline import ReviewConfig, run_review
from review_agent.prompts import LENS_NAMES
from review_agent.tools import SUBMIT_FINDINGS
from test_agent_loop import FINDING, spec
from test_pipeline import finding, responder


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def rebuild(entries: list[dict]) -> list[dict]:
    """A conversation's history, from its log lines."""
    history: list[dict] = []
    for e in entries:
        history += e["messages"]
        if "reply" in e:
            history.append(e["reply"])
    return history


def test_every_request_is_logged_once_with_its_reply(repo: Path, tmp_path: Path):
    llm = FakeLLM(scripted(
        tool_turn(("read_file", {"path": "src/calc.ts", "start_line": 1, "end_line": 5}), reasoning="先读 calc"),
        text_turn("看完了", reasoning="没问题"),
        tool_turn((SUBMIT_FINDINGS, {"findings": [FINDING]}), reasoning="提交"),
    ))
    path = tmp_path / "calls.jsonl"
    with CallLog(path) as log:
        result = run_agent(llm, spec(repo), trace=log.trace(sample="s1", stage="reviewer"))
    assert result.status == "ok"

    entries = lines(path)
    assert [e["turn"] for e in entries] == [1, 2, 3]
    assert len({e["conversation"] for e in entries}) == 1
    assert all((e["sample"], e["stage"], e["model"], e["effort"]) == ("s1", "reviewer", "deepseek-v4-pro", "high")
               for e in entries)
    # the tool definitions and the system/user prompt are written once, in the first line
    first, second, third = entries
    assert [t["function"]["name"] for t in first["tools"]][-1] == SUBMIT_FINDINGS
    assert "tools" not in second and "tools" not in third
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert [m["role"] for m in second["messages"]] == ["tool"]
    assert third["messages"] == [{"role": "user", "content": "请提交"}]  # the nudge
    # replies keep the model's reasoning, and the lines rebuild the whole history
    assert [e["reply"]["reasoning_content"] for e in entries] == ["先读 calc", "没问题", "提交"]
    # ...except the answer to the final submit, which no request ever sent
    assert rebuild(entries) == result.messages[:-1]
    assert result.messages[-1]["content"] == "已收到。"
    assert first["usage"]["cache_hit_tokens"] == 600 and first["finish_reason"] == "tool_calls"
    assert all("error" not in e and e["elapsed"] >= 0 for e in entries)


def test_failed_requests_are_logged(repo: Path, tmp_path: Path):
    path = tmp_path / "calls.jsonl"
    with CallLog(path) as log:
        result = run_agent(FakeLLM(scripted(LLMError("http_500", "boom"))), spec(repo), trace=log.trace())
        with pytest.raises(RuntimeError):
            run_agent(FakeLLM(scripted(RuntimeError("bug"))), spec(repo), trace=log.trace())
    assert result.status == "error"
    failed, crashed = lines(path)
    assert failed["error"] == "LLMError: http_500: boom" and "reply" not in failed
    assert crashed["error"] == "RuntimeError: bug"
    assert failed["conversation"] != crashed["conversation"]


def test_a_failed_write_never_ends_the_review(repo: Path, tmp_path: Path):
    class Full:
        closed = False

        def write(self, _text):
            raise OSError(28, "No space left on device")

        def flush(self):
            pass

        def close(self):
            pass

    log = CallLog(tmp_path / "calls.jsonl")
    log._file = Full()
    llm = FakeLLM(scripted(tool_turn((SUBMIT_FINDINGS, {"findings": []}))))
    assert run_agent(llm, spec(repo), trace=log.trace()).status == "ok"
    assert "No space left" in log.failure


def test_review_tags_each_stage(repo: Path, tmp_path: Path):
    llm = FakeLLM(responder([finding(3), finding(10)], verdicts={10: "refuted"}))
    path = tmp_path / "calls.jsonl"
    with CallLog(path) as log:
        result = run_review(repo, DiffSpec("commit", commit="HEAD"), llm, ReviewConfig(), trace=log.trace(run=1))

    entries = lines(path)
    assert len(entries) == len(llm.calls) == result.usage.requests
    reviewer = [e for e in entries if e["stage"] == "reviewer"]
    verifier = [e for e in entries if e["stage"] == "verifier"]
    assert len(reviewer) + len(verifier) == len(entries)
    assert {(e["lens"], e["run"]) for e in reviewer} == {(lens, 1) for lens in LENS_NAMES}
    assert sorted((e["candidate"], e["where"]) for e in verifier) == [(0, "src/calc.ts:3"), (1, "src/calc.ts:10")]
    # each agent run is its own conversation, even when verifiers run in parallel
    assert len({e["conversation"] for e in entries}) == len(LENS_NAMES) + 2
