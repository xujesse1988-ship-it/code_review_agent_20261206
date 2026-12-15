from __future__ import annotations

import json
import threading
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


def test_every_tool_call_is_recorded(repo: Path):
    bad = dict(FINDING, severity="critical")
    llm = FakeLLM(scripted(
        tool_turn(
            ("read_file", {"path": "src/missing.ts", "start_line": 1, "end_line": 5}),
            ("read_file", {"path": "src/calc.ts", "start_line": 1, "end_line": 20}),
        ),
        text_turn("看完了"),
        raw_tool_turn("grep", "{broken json"),
        tool_turn((SUBMIT_FINDINGS, {"findings": [bad]})),
        tool_turn((SUBMIT_FINDINGS, {"findings": [FINDING]})),
    ))
    s = spec(repo)
    s.registry.max_output_chars = 200
    result = run_agent(llm, s)
    assert result.status == "ok" and result.tool_calls == len(result.calls) == 5

    missing, calc, grep, rejected, accepted = result.calls
    # the nudge turn (2) made no call
    assert [c.turn for c in result.calls] == [1, 1, 3, 4, 5]
    assert missing.name == "read_file" and json.loads(missing.arguments)["path"] == "src/missing.ts"
    assert missing.error.startswith("Error:") and not missing.truncated
    assert calc.error == "" and calc.truncated
    calc_msg = llm.calls[1]["messages"][4]["content"]
    assert calc_msg.endswith("\n[已用 1/5 轮]")
    # output_chars is the tool output itself (cut text plus truncation note), excluding the turn progress footer
    assert 200 < calc.output_chars == len(calc_msg.removesuffix("\n[已用 1/5 轮]"))
    assert grep.arguments == "{broken json" and grep.error.startswith("Error: 参数不合法")
    assert rejected.name == SUBMIT_FINDINGS and "参数不符合要求" in rejected.error
    assert accepted.error == "" and accepted.output_chars == len("已收到。")


def test_calls_are_recorded_when_turns_run_out(repo: Path):
    looping = FakeLLM(lambda m, t: tool_turn(("list_files", {"path_glob": "src/*"})))
    result = run_agent(looping, spec(repo, max_turns=3))
    assert result.status == "max_turns"
    assert [(c.turn, c.name, c.error) for c in result.calls] == [(1, "list_files", ""), (2, "list_files", ""),
                                                                  (3, "list_files", "")]


def test_turn_progress_appended_to_last_tool_message(repo: Path):
    llm = FakeLLM(scripted(
        tool_turn(
            ("grep", {"pattern": "average", "path_glob": ""}),
            ("list_files", {"path_glob": "*.md"}),
        ),
        tool_turn(("list_files", {"path_glob": "src/*"})),
        tool_turn(("list_files", {"path_glob": "src/*"})),
    ))
    result = run_agent(llm, spec(repo, max_turns=3))
    assert result.status == "max_turns" and result.turns == 3

    # Turn 1 (2 parallel calls): only the last tool message gets the progress footer.
    turn1_tools = llm.calls[1]["messages"][-2:]
    assert "[已用 " not in turn1_tools[0]["content"]
    assert turn1_tools[1]["content"].endswith("\n[已用 1/3 轮]")

    # Turn 2 (penultimate turn): warns that the next turn is the last chance to submit, without mutating prior history.
    assert llm.calls[2]["messages"][: len(llm.calls[1]["messages"])] == llm.calls[1]["messages"]
    assert llm.calls[2]["messages"][-1]["content"].endswith(
        f"\n[已用 2/3 轮，下一轮为最后一轮，请调用 {SUBMIT_FINDINGS} 提交]"
    )

    # Turn 3 (final turn, loop ends): no progress footer appended.
    assert "[已用 " not in result.messages[-1]["content"]


def test_stop_ends_the_run_before_its_next_turn(repo: Path):
    stop = threading.Event()

    def respond(messages, tools):
        stop.set()  # interrupted while this request was out
        return tool_turn(("read_file", {"path": "src/calc.ts"}))

    llm = FakeLLM(respond)
    s = spec(repo)
    s.stop = stop
    result = run_agent(llm, s)
    assert (result.status, result.error, result.turns, len(llm.calls)) == ("error", "已中断", 1, 1)
