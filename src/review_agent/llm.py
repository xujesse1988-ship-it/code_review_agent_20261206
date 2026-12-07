"""Model access behind one small interface.

The agent loop only talks to :class:`LLMClient`. Messages use the OpenAI chat format
(``system`` / ``user`` / ``assistant`` / ``tool``), which DeepSeek speaks natively; a
client for another provider would translate to and from it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol

import openai
from openai import OpenAI

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-pro"

# USD per 1M tokens at peak hours: (input cache hit, input cache miss, output).
# Source: https://api-docs.deepseek.com/quick_start/pricing (checked 2026-12-06). Off-peak is half.
PEAK_PRICES: dict[str, tuple[float, float, float]] = {
    "deepseek-v4-pro": (0.044, 1.32, 3.96),
    "deepseek-flash": (0.006, 0.3, 1.2),
}


class LLMError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.requests += other.requests
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_hit_tokens += other.cache_hit_tokens
        self.cache_miss_tokens += other.cache_miss_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        total = self.cache_hit_tokens + self.cache_miss_tokens
        return self.cache_hit_tokens / total if total else None

    def estimate_cost(self, model: str) -> float | None:
        """Cost in USD at peak prices (an upper bound), or None for an unknown model."""
        prices = PEAK_PRICES.get(model)
        if prices is None:
            return None
        hit_price, miss_price, out_price = prices
        hit = self.cache_hit_tokens
        miss = self.cache_miss_tokens if (self.cache_hit_tokens or self.cache_miss_tokens) else self.input_tokens
        return (hit * hit_price + miss * miss_price + self.output_tokens * out_price) / 1_000_000


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text as the model produced it


@dataclass
class AssistantTurn:
    message: dict[str, Any]  # append this to the history unchanged
    content: str
    reasoning: str | None
    tool_calls: list[ToolCall]
    finish_reason: str
    usage: Usage = field(default_factory=Usage)


class LLMClient(Protocol):
    model: str

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, effort: str, max_tokens: int
    ) -> AssistantTurn: ...


class DeepSeekClient:
    """DeepSeek through the OpenAI SDK, thinking mode on.

    With ``strict_tools`` the client uses the ``/beta`` base URL, which DeepSeek requires
    for ``"strict": true`` function definitions.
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
        self.model = model
        self.strict_tools = strict_tools
        if client is not None:
            self._client = client
            return
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise LLMError("auth", "没有设置环境变量 DEEPSEEK_API_KEY")
        base_url = DEEPSEEK_BASE_URL + ("/beta" if strict_tools else "")
        self._client = OpenAI(api_key=key, base_url=base_url, timeout=timeout)

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *, effort: str, max_tokens: int
    ) -> AssistantTurn:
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
    choice = resp.choices[0]
    msg = choice.message
    reasoning = getattr(msg, "reasoning_content", None)
    calls = [
        ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
        for tc in (msg.tool_calls or [])
        if getattr(tc, "type", "function") == "function"
    ]
    message: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    # With tools in the request, DeepSeek requires reasoning_content to stay in the history.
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
