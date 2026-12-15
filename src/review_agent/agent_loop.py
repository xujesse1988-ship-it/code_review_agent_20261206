"""通用工具调用循环：持续驱动模型与工具交互，直到模型调用指定的提交工具为止。

对话历史采用只追加（append-only）策略：模型返回的每条 assistant 消息都必须原样追加回历史
（DeepSeek 在启用工具调用且开启思考模式时，会拒绝丢失 ``reasoning_content`` 的历史请求）。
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

# agent 循环结束状态：正常提交 / 达到轮数上限 / 超过 max_tokens / 未调工具结束 / 报错或中断
Status = Literal["ok", "max_turns", "length", "no_submit", "error"]

# 进度或工具日志输出回调类型
Logger = Callable[[str], None]


@dataclass
class CallRecord:
    """单次工具调用的摘要记录：记录模型请求参数及回复长度（不保存工具返回正文）。"""

    turn: int  # 所属对话轮次（从 1 开始）
    name: str  # 调用的工具名称
    arguments: str  # 模型生成的原始 JSON 参数字符串
    output_chars: int  # 工具返回文本的字符数
    error: str = ""  # 若返回以 "Error:" 开头则截取首行（含提交校验失败信息）
    truncated: bool = False  # 工具输出是否触发了 ToolRegistry 的长度截断


@dataclass
class AgentResult:
    """单次 agent 循环运行结束后的结果汇总。"""

    status: Status  # 终止状态
    output: StrictModel | None = None  # 解析成功的提交工具结果对象；未成功提交时为 None
    usage: Usage = field(default_factory=Usage)  # 本次运行累计的 token 用量
    turns: int = 0  # 实际执行的大模型请求轮数
    tool_calls: int = 0  # 累计工具调用次数（含提交工具）
    error: str = ""  # 非正常完成时的错误说明
    elapsed: float = 0.0  # 运行总耗时（秒）
    messages: list[dict[str, Any]] = field(default_factory=list)  # 完整对话消息历史
    calls: list[CallRecord] = field(default_factory=list)  # 按时间顺序记录的工具调用摘要


@dataclass
class AgentSpec:
    """运行一次 ``run_agent`` 所需的完整配置规格。"""

    system: str  # 系统提示词
    user: str  # 初始用户消息（通常包含共享上下文与任务说明）
    registry: ToolRegistry  # 可用工具注册表
    submit_tool: str  # 作为终止信号的结构化提交工具名
    submit_model: type[StrictModel]  # 提交工具参数对应的 Pydantic 校验模型
    max_turns: int  # 最大允许的对话轮数
    effort: str = "high"  # 模型推理强度等级
    max_tokens: int = 16_000  # 单次回复最大输出 token 数
    strict_tools: bool = True  # 是否启用严格模式工具 Schema
    nudge: str = ""  # 模型未调用任何工具时发送的催促提示语
    stop: threading.Event | None = None  # 置位后在下一轮请求前提前终止（例如收到 Ctrl-C）


def run_agent(llm: LLMClient, spec: AgentSpec, log: Logger | None = None, trace: Trace | None = None) -> AgentResult:
    """执行工具调用循环，直到模型通过 ``submit_tool`` 提交有效结果或达到终止条件。

    若传入 ``trace``，每次发往模型的请求及其回复（或错误）都会增量写入 JSONL 调用日志。
    """
    log = log or (lambda _msg: None)
    started = time.monotonic()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": spec.system},
        {"role": "user", "content": spec.user},
    ]
    tools = spec.registry.schemas(spec.strict_tools)
    result = AgentResult(status="max_turns", messages=messages)
    nudged = False  # 标记是否已催促过模型调用提交工具，最多催促一次
    conv = trace.conversation(model=getattr(llm, "model", "?"), effort=spec.effort, max_tokens=spec.max_tokens,
                              tools=tools) if trace else None

    for turn in range(1, spec.max_turns + 1):
        # 收到外部停止信号时，在下一轮请求前退出，避免继续消耗模型调用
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
            # 非 LLMError（如代码 bug 或编程错误）直接向上抛出，由外层 _crashed 处理
            if not isinstance(exc, LLMError):
                raise
            result.status, result.error = "error", str(exc)
            break
        if conv:
            conv.record(turn, messages, sent=sent, elapsed=time.monotonic() - t0, reply=reply)
        result.usage.add(reply.usage)
        # 原样追加 assistant 消息（含 reasoning_content 和 tool_calls）
        messages.append(reply.message)

        if reply.finish_reason == "length":
            result.status, result.error = "length", "单次回复超过 max_tokens 被截断"
            break

        # 模型未调用任何工具时：首次发送催促消息提醒提交，第二次仍不调用则结束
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
                    # 参数校验失败时把可读错误信息返回给模型，允许其在后续轮次修正重交
                    content = f"Error: 参数不符合要求：{exc}。请修正后重新调用 {spec.submit_tool}。"
                log(f"  ↳ {call.name}{'（参数有误，已要求重交）' if submitted is None else ''}")
            else:
                log(f"  ↳ {call.name} {_brief_args(call.arguments)}")
                content = spec.registry.execute(call.name, call.arguments)
            tool_messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
            result.calls.append(_record(turn, call.name, call.arguments, content))
        if submitted is None and turn < spec.max_turns:
            # 仅追加到本轮最后一条工具返回末尾，让模型持续感知已用/总轮次，同时不改写历史前缀以保留缓存
            tool_messages[-1]["content"] += _turn_progress(turn, spec.max_turns, spec.submit_tool)
        messages.extend(tool_messages)

        if submitted is not None:
            result.status, result.output = "ok", submitted
            break
    else:
        result.error = f"达到轮数上限 {spec.max_turns}，仍未提交"

    result.elapsed = time.monotonic() - started
    return result


def _turn_progress(turn: int, max_turns: int, submit_tool: str) -> str:
    """构造附在每轮最后一条工具返回末尾的极短轮次进度提示。"""
    if turn == max_turns - 1:
        return f"\n[已用 {turn}/{max_turns} 轮，下一轮为最后一轮，请调用 {submit_tool} 提交]"
    return f"\n[已用 {turn}/{max_turns} 轮]"


def _record(turn: int, name: str, arguments: str, content: str) -> CallRecord:
    """根据工具调用输出构造精简的 ``CallRecord`` 摘要对象。"""
    error = content.split("\n", 1)[0][:200] if content.startswith("Error:") else ""
    truncated = content.rsplit("\n", 1)[-1].startswith(TRUNCATION_MARK)
    return CallRecord(turn, name, arguments, len(content), error, truncated)


def _brief_args(arguments: str, limit: int = 100) -> str:
    """压缩空白并截断工具参数 JSON 字符串，用于命令行工具调用日志展示。"""
    text = " ".join(arguments.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
