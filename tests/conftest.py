from __future__ import annotations

import copy
import itertools
import json
import subprocess
import threading
from pathlib import Path
from typing import Any, Callable

import pytest

from review_agent.llm import AssistantTurn, ToolCall, Usage

_ids = itertools.count(1)


def git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


CALC_V1 = """export function sum(items: number[]): number {
  let total = 0;
  for (let i = 0; i < items.length; i++) {
    total += items[i];
  }
  return total;
}

export function average(items: number[]): number {
  if (items.length === 0) {
    return 0;
  }
  return sum(items) / items.length;
}

export function lastPage(total: number, pageSize: number): number {
  return Math.ceil(total / pageSize);
}
"""

# Introduces an off-by-one in sum() and drops the empty-list guard in average().
CALC_V2 = """export function sum(items: number[]): number {
  let total = 0;
  for (let i = 0; i <= items.length; i++) {
    total += items[i];
  }
  return total;
}

export function average(items: number[]): number {
  return sum(items) / items.length;
}

export function lastPage(total: number, pageSize: number): number {
  return Math.ceil(total / pageSize);
}
"""

USE_CALC = """import { average } from "./calc";

export function score(values: number[]): number {
  return average(values) * 10;
}
"""


@pytest.fixture(autouse=True)
def no_real_api_key(tmp_path: Path, monkeypatch):
    """Keep tests away from the real key: no DEEPSEEK_API_KEY, and cwd is not the project dir
    (whose .env holds the real key). setenv first so the variable is removed again afterwards
    even if the code under test sets it."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "placeholder")
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo with two commits: v1 of src/calc.ts, then the buggy v2."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    git(root, "init", "-q", "-b", "main")
    (root / "src" / "calc.ts").write_text(CALC_V1)
    (root / "src" / "use.ts").write_text(USE_CALC)
    (root / "README.md").write_text("# demo\n")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "feat: calc")
    (root / "src" / "calc.ts").write_text(CALC_V2)
    git(root, "commit", "-q", "-am", "refactor: simplify calc")
    return root


def tool_turn(*calls: tuple[str, dict], reasoning: str = "先读代码", content: str = "") -> AssistantTurn:
    tcs = [ToolCall(f"call_{next(_ids)}", name, json.dumps(args, ensure_ascii=False)) for name, args in calls]
    message = {
        "role": "assistant",
        "content": content,
        "reasoning_content": reasoning,
        "tool_calls": [
            {"id": t.id, "type": "function", "function": {"name": t.name, "arguments": t.arguments}} for t in tcs
        ],
    }
    return AssistantTurn(message, content, reasoning, tcs, "tool_calls", _usage())


def raw_tool_turn(name: str, arguments: str) -> AssistantTurn:
    tc = ToolCall(f"call_{next(_ids)}", name, arguments)
    message = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "r",
        "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": name, "arguments": arguments}}],
    }
    return AssistantTurn(message, "", "r", [tc], "tool_calls", _usage())


def text_turn(text: str, finish: str = "stop", reasoning: str = "想完了") -> AssistantTurn:
    message = {"role": "assistant", "content": text, "reasoning_content": reasoning}
    return AssistantTurn(message, text, reasoning, [], finish, _usage())


def _usage() -> Usage:
    return Usage(requests=1, input_tokens=1000, output_tokens=100, cache_hit_tokens=600, cache_miss_tokens=400)


Responder = Callable[[list[dict[str, Any]], list[dict[str, Any]]], AssistantTurn]


class FakeLLM:
    model = "deepseek-v4-pro"

    def __init__(self, responder: Responder):
        self.responder = responder
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def chat(self, messages, tools, *, effort, max_tokens):
        with self._lock:
            self.calls.append(
                {"messages": copy.deepcopy(messages), "tools": tools, "effort": effort, "max_tokens": max_tokens}
            )
        return self.responder(messages, tools)


def scripted(*turns: AssistantTurn | Exception) -> Responder:
    it = iter(turns)

    def respond(messages, tools):
        turn = next(it)
        if isinstance(turn, Exception):
            raise turn
        return turn

    return respond
