"""单个 verifier：针对一条候选缺陷尝试追踪证据并反驳或确认。"""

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
    """运行 verifier agent 核实单条候选缺陷，返回 ``(判定结果, 运行结果)``；未完成验证时判定为 None。"""
    # 组装复核提示词、候选详情以及只读工具 + submit_verdict 工具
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
    # 仅当模型成功提交 Verdict 时返回判定对象，超轮数或报错时为 None
    verdict = result.output if isinstance(result.output, Verdict) else None
    return verdict, result
