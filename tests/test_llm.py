from __future__ import annotations

from types import SimpleNamespace

import httpx2 as httpx  # openai 3.x transport (successor of httpx)
import openai
import pytest
from openai.types.chat import ChatCompletion

from review_agent.llm import DeepSeekClient, LLMError, Usage

RESPONSE = {
    "id": "x",
    "object": "chat.completion",
    "created": 1,
    "model": "deepseek-v4-pro",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "reasoning_content": "需要先读文件",
                "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "read_file", "arguments": "{\"path\":\"a.ts\"}"}}
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "total_tokens": 1050,
              "prompt_cache_hit_tokens": 800, "prompt_cache_miss_tokens": 200},
}


class FakeCompletions:
    def __init__(self, response=None, error=None):
        self.kwargs = None
        self.response = response
        self.error = error

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return ChatCompletion.model_validate(self.response)


def client_with(completions: FakeCompletions) -> DeepSeekClient:
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return DeepSeekClient("deepseek-v4-pro", client=fake)


def test_request_shape_and_turn():
    completions = FakeCompletions(RESPONSE)
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    turn = client_with(completions).chat([{"role": "user", "content": "hi"}], tools, effort="high", max_tokens=16000)

    kw = completions.kwargs
    assert kw["model"] == "deepseek-v4-pro"
    assert kw["reasoning_effort"] == "high"
    assert kw["extra_body"] == {"thinking": {"type": "enabled"}}
    assert kw["tools"] == tools and kw["max_tokens"] == 16000
    assert "temperature" not in kw and "tool_choice" not in kw

    assert turn.finish_reason == "tool_calls"
    assert turn.reasoning == "需要先读文件"
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [("call_1", "read_file", '{"path":"a.ts"}')]
    assert turn.message == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "需要先读文件",
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path":"a.ts"}'}}],
    }
    assert (turn.usage.input_tokens, turn.usage.cache_hit_tokens, turn.usage.cache_miss_tokens) == (1000, 800, 200)


def test_no_tools_key_when_empty():
    completions = FakeCompletions(RESPONSE)
    client_with(completions).chat([{"role": "user", "content": "hi"}], [], effort="low", max_tokens=10)
    assert "tools" not in completions.kwargs


@pytest.mark.parametrize(
    "make_error, kind",
    [
        (lambda req: openai.APIConnectionError(request=req), "connection"),
        (lambda req: openai.RateLimitError("too many", response=httpx.Response(429, request=req), body=None),
         "rate_limit"),
        (lambda req: openai.BadRequestError("missing reasoning_content", response=httpx.Response(400, request=req),
                                            body=None), "http_400"),
    ],
)
def test_errors_are_mapped(make_error, kind):
    req = httpx.Request("POST", "https://api.deepseek.com/beta/chat/completions")
    with pytest.raises(LLMError) as info:
        client_with(FakeCompletions(error=make_error(req))).chat([], [], effort="high", max_tokens=10)
    assert info.value.kind == kind


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(LLMError) as info:
        DeepSeekClient()
    assert info.value.kind == "auth"


def test_base_url_follows_strict_mode(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    assert str(DeepSeekClient(strict_tools=True)._client.base_url).rstrip("/") == "https://api.deepseek.com/beta"
    assert str(DeepSeekClient(strict_tools=False)._client.base_url).rstrip("/") == "https://api.deepseek.com"


def test_usage_cost_and_hit_rate():
    u = Usage(requests=2, input_tokens=1_000_000, output_tokens=1_000_000, cache_hit_tokens=500_000, cache_miss_tokens=500_000)
    assert u.cache_hit_rate == 0.5
    assert u.estimate_cost("deepseek-v4-pro") == pytest.approx(0.5 * 0.044 + 0.5 * 1.32 + 3.96)
    assert u.estimate_cost("unknown-model") is None
    no_cache_fields = Usage(input_tokens=1_000_000)
    assert no_cache_fields.estimate_cost("deepseek-flash") == pytest.approx(0.3)
