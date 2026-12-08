"""One verifier: tries to refute a single candidate finding."""

from __future__ import annotations

import threading

from .agent_loop import AgentResult, AgentSpec, Logger, run_agent
from .calllog import Trace
from .llm import LLMClient
from .models import FindingDraft, Verdict
from .prompts import VERIFIER_NUDGE, VERIFIER_SYSTEM, verifier_user_message
from .tools import SUBMIT_VERDICT, SUBMIT_VERDICT_TOOL, Tool, ToolRegistry


def verify(
    llm: LLMClient,
    read_tools: list[Tool],
    context: str,
    candidate: FindingDraft,
    *,
    effort: str,
    max_turns: int,
    max_tokens: int,
    strict_tools: bool,
    log: Logger | None = None,
    trace: Trace | None = None,
    stop: threading.Event | None = None,
) -> tuple[Verdict | None, AgentResult]:
    spec = AgentSpec(
        system=VERIFIER_SYSTEM,
        user=verifier_user_message(context, candidate),
        registry=ToolRegistry([*read_tools, SUBMIT_VERDICT_TOOL]),
        submit_tool=SUBMIT_VERDICT,
        submit_model=Verdict,
        max_turns=max_turns,
        effort=effort,
        max_tokens=max_tokens,
        strict_tools=strict_tools,
        stop=stop,
        nudge=VERIFIER_NUDGE,
    )
    result = run_agent(llm, spec, log, trace)
    verdict = result.output if isinstance(result.output, Verdict) else None
    return verdict, result
