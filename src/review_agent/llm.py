"""统一封装模型访问接口。

agent 循环仅通过 ``LLMClient`` 协议与模型交互。消息列表统一采用 OpenAI chat 格式
（``system`` / ``user`` / ``assistant`` / ``tool``），DeepSeek 原生支持该格式；
若需接入其他模型服务商，只需在对应实现类中做格式转换即可。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai
from openai import OpenAI

# DeepSeek API 基础地址
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
# 默认使用的模型名称
DEFAULT_MODEL = "deepseek-v4-pro"

# 高峰时段每百万 token 单价（美元）：(输入缓存命中价, 输入缓存未命中价, 输出价)。
# 数据来源：https://api-docs.deepseek.com/quick_start/pricing（核对日期 2026-12-06），低峰时段为半价。
PEAK_PRICES: dict[str, tuple[float, float, float]] = {
    "deepseek-v4-pro": (0.044, 1.32, 3.96),
    "deepseek-flash": (0.006, 0.3, 1.2),
}


class LLMError(Exception):
    """调用大模型 API 发生可预期错误时抛出的异常（如鉴权、限流、网络或 HTTP 错误）。"""

    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind  # 错误分类标识，如 "auth"、"rate_limit"、"http_500"


@dataclass
class Usage:
    """累计的模型请求次数与 token 用量统计。"""

    requests: int = 0  # 请求总次数
    input_tokens: int = 0  # 输入总 token 数
    output_tokens: int = 0  # 输出总 token 数
    cache_hit_tokens: int = 0  # 命中上下文缓存的输入 token 数
    cache_miss_tokens: int = 0  # 未命中上下文缓存的输入 token 数

    def add(self, other: "Usage") -> None:
        """将另一份 ``Usage`` 累加到当前统计中。"""
        self.requests += other.requests
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_hit_tokens += other.cache_hit_tokens
        self.cache_miss_tokens += other.cache_miss_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """计算上下文缓存命中率；无缓存统计数据时返回 None。"""
        total = self.cache_hit_tokens + self.cache_miss_tokens
        return self.cache_hit_tokens / total if total else None

    def estimate_cost(self, model: str) -> float | None:
        """按高峰期单价估算花费（美元，作为成本上限）；未知模型返回 None。"""
        prices = PEAK_PRICES.get(model)
        if prices is None:
            return None
        hit_price, miss_price, out_price = prices
        hit = self.cache_hit_tokens
        # 若响应未区分 cache_hit / cache_miss，则将全部 input_tokens 按未命中计价
        miss = self.cache_miss_tokens if (self.cache_hit_tokens or self.cache_miss_tokens) else self.input_tokens
        return (hit * hit_price + miss * miss_price + self.output_tokens * out_price) / 1_000_000


@dataclass
class ToolCall:
    """模型返回的单次工具调用请求。"""

    id: str  # 工具调用唯一 ID，用于回填 tool 消息
    name: str  # 目标工具名称
    arguments: str  # 模型生成的原始 JSON 参数字符串


@dataclass
class AssistantTurn:
    """单轮模型响应的结构化表示。"""

    message: dict[str, Any]  # 可直接原样追加回对话历史的 assistant 消息字典
    content: str  # 文本回复内容
    reasoning: str | None  # 思考过程内容（reasoning_content）
    tool_calls: list[ToolCall]  # 本轮触发的工具调用列表
    finish_reason: str  # 结束原因（如 "stop"、"tool_calls"、"length"）
    usage: Usage = field(default_factory=Usage)  # 本轮请求的 token 用量


class LLMClient(Protocol):
    """大模型客户端协议：``run_agent`` 依赖的最小接口。"""

    model: str

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, effort: str, max_tokens: int
    ) -> AssistantTurn:
        """发送对话历史与工具定义，返回单轮模型响应。"""
        ...


class DeepSeekClient:
    """基于 OpenAI SDK 封装的 DeepSeek 客户端（默认开启思考模式）。

    启用 ``strict_tools`` 时会切换至 ``/beta`` 接口地址，这是 DeepSeek 支持
    ``"strict": true`` 函数定义的必要条件。
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        api_key: str | None = None,
        strict_tools: bool = True,
        timeout: float = 600.0,
        client: Any = None,
    ):
        """初始化客户端；可传入自定义 ``client`` 用于测试注入，否则读取环境变量中的 API Key。"""
        self.model = model
        self.strict_tools = strict_tools
        if client is not None:
            self._client = client
            return
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise LLMError("auth", "没有设置环境变量 DEEPSEEK_API_KEY")
        # 严格工具模式需要走 DeepSeek 的 /beta 端点
        base_url = DEEPSEEK_BASE_URL + ("/beta" if strict_tools else "")
        self._client = OpenAI(api_key=key, base_url=base_url, timeout=timeout)

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, effort: str, max_tokens: int
    ) -> AssistantTurn:
        """发起一次 chat completions 请求，并将 SDK 异常统一转为 ``LLMError``。"""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
            "extra_body": {"thinking": {"type": "enabled"}},
        }
        if tools:
            kwargs["tools"] = tools
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except openai.RateLimitError as exc:
            raise LLMError("rate_limit", exc.message) from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"http_{exc.status_code}", exc.message) from exc
        except openai.APIConnectionError as exc:
            raise LLMError("connection", str(exc)) from exc
        if not resp.choices:
            raise LLMError("empty_response", "响应里没有 choices")
        return _to_turn(resp)


def _to_turn(resp: Any) -> AssistantTurn:
    """将 OpenAI SDK 返回的响应对象解析为内部 ``AssistantTurn`` 结构。"""
    choice = resp.choices[0]
    msg = choice.message
    reasoning = getattr(msg, "reasoning_content", None)
    calls = [
        ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
        for tc in (msg.tool_calls or [])
        if getattr(tc, "type", "function") == "function"
    ]
    message: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    # 请求携带工具时，DeepSeek 要求对话历史中的 assistant 消息必须保留 reasoning_content
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls
        ]
    u = resp.usage
    usage = Usage(requests=1)
    if u is not None:
        usage.input_tokens = u.prompt_tokens or 0
        usage.output_tokens = u.completion_tokens or 0
        usage.cache_hit_tokens = getattr(u, "prompt_cache_hit_tokens", 0) or 0
        usage.cache_miss_tokens = getattr(u, "prompt_cache_miss_tokens", 0) or 0
    return AssistantTurn(
        message=message,
        content=msg.content or "",
        reasoning=reasoning,
        tool_calls=calls,
        finish_reason=choice.finish_reason or "",
        usage=usage,
    )
