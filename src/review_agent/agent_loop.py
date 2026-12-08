"""A tool-use loop that runs until the model calls its submit tool.

History is append-only: every assistant message goes back exactly as the client
returned it (DeepSeek rejects a request whose history dropped ``reasoning_content``).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Literal

from .calllog import Trace
from .llm import LLMClient, LLMError, Usage
from .models import StrictModel
from .tools import TRUNCATION_MARK, ToolRegistry, parse_submit

Status = Literal["ok", "max_turns", "length", "no_submit", "error"]

Logger = Callable[[str], None]


@dataclass
class CallRecord:
    """One tool call: what the model asked for and how the loop answered (the answer's size, not its text)."""

    turn: int
    name: str
    arguments: str  # JSON text as the model produced it
    output_chars: int
    error: str = ""  # first line of an "Error: ..." answer, including a rejected submit
    truncated: bool = False  # the output went over the registry's size limit


@dataclass
class AgentResult:
    status: Status
    output: StrictModel | None = None
    usage: Usage = field(default_factory=Usage)
    turns: int = 0
    tool_calls: int = 0
    error: str = ""
    elapsed: float = 0.0
    messages: list[dict[str, Any]] = field(default_factory=list)
    calls: list[CallRecord] = field(default_factory=list)


@dataclass
class AgentSpec:
    system: str
    user: str
    registry: ToolRegistry
    submit_tool: str
    submit_model: type[StrictModel]
    max_turns: int
    effort: str = "high"
    max_tokens: int = 16_000
    strict_tools: bool = True
    nudge: str = ""
    stop: threading.Event | None = None  # once set, the run ends before its next turn (Ctrl-C)


def run_agent(llm: LLMClient, spec: AgentSpec, log: Logger | None = None, trace: Trace | None = None) -> AgentResult:
    """Run until the model submits. With ``trace``, every request and its reply go to the call log."""
    log = log or (lambda _msg: None)
    started = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
    ]
    tools = spec.registry.schemas(spec.strict_tools)
    result = AgentResult(status="max_turns", messages=messages)
    nudged = False
    conv = trace.conversation(model=getattr(llm, "model", "?"), effort=spec.effort, max_tokens=spec.max_tokens,
                              tools=tools) if trace else None

    for turn in range(1, spec.max_turns + 1):
        if spec.stop is not None and spec.stop.is_set():
            result.status, result.error = "error", "已中断"
            break
        result.turns = turn
        sent, t0 = datetime.now().astimezone(), time.monotonic()
        try:
            reply = llm.chat(messages, tools, effort=spec.effort, max_tokens=spec.max_tokens)
        except Exception as exc:
            if conv:
                conv.record(turn, messages, sent=sent, elapsed=time.monotonic() - t0,
                            error=f"{type(exc).__name__}: {exc}")
            if not isinstance(exc, LLMError):
                raise
            result.status, result.error = "error", str(exc)
            break
        if conv:
            conv.record(turn, messages, sent=sent, elapsed=time.monotonic() - t0, reply=reply)
        result.usage.add(reply.usage)
        messages.append(reply.message)

        if reply.finish_reason == "length":
            result.status, result.error = "length", "单次回复超过 max_tokens 被截断"
            break

        if not reply.tool_calls:
            if nudged:
                result.status, result.error = "no_submit", f"模型结束时没有调用 {spec.submit_tool}"
                break
            nudged = True
            messages.append({"role": "user", "content": spec.nudge or f"请调用 {spec.submit_tool} 提交结果。"})
            continue

        submitted: StrictModel | None = None
        tool_messages: list[dict[str, Any]] = []
        for call in reply.tool_calls:
            result.tool_calls += 1
            if call.name == spec.submit_tool:
                try:
                    submitted = parse_submit(spec.submit_model, call.arguments)
                    content = "已收到。"
                except ValueError as exc:
                    content = f"Error: 参数不符合要求：{exc}。请修正后重新调用 {spec.submit_tool}。"
                log(f"  ↳ {call.name}{'（参数有误，已要求重交）' if submitted is None else ''}")
            else:
                log(f"  ↳ {call.name} {_brief_args(call.arguments)}")
                content = spec.registry.execute(call.name, call.arguments)
            tool_messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            result.calls.append(_record(turn, call.name, call.arguments, content))
        messages.extend(tool_messages)

        if submitted is not None:
            result.status, result.output = "ok", submitted
            break
    else:
        result.error = f"达到轮数上限 {spec.max_turns}，仍未提交"

    result.elapsed = time.monotonic() - started
    return result


def _record(turn: int, name: str, arguments: str, content: str) -> CallRecord:
    error = content.split("\n", 1)[0][:200] if content.startswith("Error:") else ""
    truncated = content.rsplit("\n", 1)[-1].startswith(TRUNCATION_MARK)
    return CallRecord(turn, name, arguments, len(content), error, truncated)


def _brief_args(arguments: str, limit: int = 100) -> str:
    text = " ".join(arguments.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
