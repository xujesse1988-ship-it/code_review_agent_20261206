from __future__ import annotations

from pathlib import Path

from conftest import FakeLLM, raw_tool_turn, scripted, text_turn, tool_turn
from review_agent.agent_loop import AgentSpec, run_agent
from review_agent.llm import LLMError
from review_agent.models import SubmitFindings
from review_agent.repo import RepoView, Snapshot
from review_agent.tools import SUBMIT_FINDINGS, SUBMIT_FINDINGS_TOOL, ToolRegistry, build_read_tools

FINDING = {
    "file": "src/calc.ts",
    "line": 3,
    "severity": "important",
    "category": "logic",
    "summary": "循环越界",
    "failure_scenario": "sum([1]) 读到 items[1] = undefined，返回 NaN",
    "suggested_fix": "把 <= 改成 <",
}


def spec(repo: Path, max_turns: int = 5) -> AgentSpec:
    reg = ToolRegistry([*build_read_tools(RepoView(repo, Snapshot("worktree"))), SUBMIT_FINDINGS_TOOL])
    return AgentSpec(
        system="SYS",
        user="USER",
        registry=reg,
        submit_tool=SUBMIT_FINDINGS,
        submit_model=SubmitFindings,
        max_turns=max_turns,
        nudge="请提交",
    )


def test_tool_then_submit_keeps_reasoning_in_history(repo: Path):
    llm = FakeLLM(scripted(
        tool_turn(("read_file", {"path": "src/calc.ts", "start_line": 1, "end_line": 5}), reasoning="R1"),
        tool_turn((SUBMIT_FINDINGS, {"findings": [FINDING]}), reasoning="R2"),
    ))
    result = run_agent(llm, spec(repo))
    assert result.status == "ok"
    assert result.output.findings[0].line == 3
    assert result.turns == 2 and result.tool_calls == 2
    assert result.usage.requests == 2 and result.usage.cache_hit_tokens == 1200

    second_request = llm.calls[1]["messages"]
    assert [m["role"] for m in second_request] == ["system", "user", "assistant", "tool"]
    assert second_request[2]["reasoning_content"] == "R1"
    assert second_request[3]["tool_call_id"] == second_request[2]["tool_calls"][0]["id"]
    assert "i <= items.length" in second_request[3]["content"]
    # The first two messages never change between requests (cache prefix).
    assert llm.calls[0]["messages"] == second_request[:2]


def test_parallel_tool_calls_answered_in_order(repo: Path):
    llm = FakeLLM(scripted(
        tool_turn(
            ("grep", {"pattern": "average", "path_glob": ""}),
            ("list_files", {"path_glob": "*.md"}),
        ),
        tool_turn((SUBMIT_FINDINGS, {"findings": []})),
    ))
    result = run_agent(llm, spec(repo))
    assert result.status == "ok" and result.output.findings == []
    msgs = llm.calls[1]["messages"]
    assert [m["role"] for m in msgs[-2:]] == ["tool", "tool"]
    assert "README.md" in msgs[-1]["content"]


def test_nudge_once_then_submit(repo: Path):
    llm = FakeLLM(scripted(text_turn("我看完了，没有问题"), tool_turn((SUBMIT_FINDINGS, {"findings": []}))))
    result = run_agent(llm, spec(repo))
    assert result.status == "ok"
    assert llm.calls[1]["messages"][-1] == {"role": "user", "content": "请提交"}


def test_no_submit_after_nudge(repo: Path):
    llm = FakeLLM(scripted(text_turn("a"), text_turn("b")))
    assert run_agent(llm, spec(repo)).status == "no_submit"


def test_invalid_submit_is_sent_back(repo: Path):
    bad = dict(FINDING, severity="critical")
    llm = FakeLLM(scripted(
        tool_turn((SUBMIT_FINDINGS, {"findings": [bad]})),
        raw_tool_turn(SUBMIT_FINDINGS, "{broken json"),
        tool_turn((SUBMIT_FINDINGS, {"findings": [FINDING]})),
    ))
    result = run_agent(llm, spec(repo))
    assert result.status == "ok" and result.turns == 3
    feedback = llm.calls[1]["messages"][-1]
    assert feedback["role"] == "tool" and "参数不符合要求" in feedback["content"] and "severity" in feedback["content"]


def test_max_turns_length_and_errors(repo: Path):
    looping = FakeLLM(lambda m, t: tool_turn(("list_files", {"path_glob": ""})))
    result = run_agent(looping, spec(repo, max_turns=3))
    assert result.status == "max_turns" and result.turns == 3 and "3" in result.error

    truncated = FakeLLM(scripted(text_turn("...", finish="length")))
    assert run_agent(truncated, spec(repo)).status == "length"

    failing = FakeLLM(scripted(LLMError("http_500", "boom")))
    result = run_agent(failing, spec(repo))
    assert result.status == "error" and "boom" in result.error
