"""One reviewer: a single lens over the whole diff, producing candidate findings."""

from __future__ import annotations

import threading

from .agent_loop import AgentResult, AgentSpec, Logger, run_agent
from .calllog import Trace
from .llm import LLMClient
from .models import FindingDraft, SubmitFindings
from .prompts import REVIEWER_NUDGE, REVIEWER_SYSTEM, reviewer_user_message
from .tools import SUBMIT_FINDINGS, SUBMIT_FINDINGS_TOOL, Tool, ToolRegistry


def review(
    llm: LLMClient,
    read_tools: list[Tool],
    context: str,
    *,
    lens: str,
    effort: str,
    max_turns: int,
    max_tokens: int,
    strict_tools: bool,
    log: Logger | None = None,
    trace: Trace | None = None,
    stop: threading.Event | None = None,
) -> tuple[list[FindingDraft], AgentResult]:
    spec = AgentSpec(
        system=REVIEWER_SYSTEM,
        user=reviewer_user_message(context, lens),
        registry=ToolRegistry([*read_tools, SUBMIT_FINDINGS_TOOL]),
        submit_tool=SUBMIT_FINDINGS,
        submit_model=SubmitFindings,
        max_turns=max_turns,
        effort=effort,
        max_tokens=max_tokens,
        strict_tools=strict_tools,
        stop=stop,
        nudge=REVIEWER_NUDGE,
    )
    result = run_agent(llm, spec, log, trace)
    drafts = result.output.findings if isinstance(result.output, SubmitFindings) else []
    return drafts, result
