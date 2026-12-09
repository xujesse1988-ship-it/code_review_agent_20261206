"""单个 reviewer：针对指定视角审查完整 diff，产出候选缺陷草稿列表。"""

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
    """在单一审查视角下运行 reviewer agent，返回提交的候选草稿列表与完整运行结果。"""
    # 组装系统提示词、共享上下文 + 视角指令，以及只读工具 + 提交工具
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
    # 仅当模型成功调用 submit_findings 时提取结果，未提交则返回空列表
    drafts = result.output.findings if isinstance(result.output, SubmitFindings) else []
    return drafts, result
