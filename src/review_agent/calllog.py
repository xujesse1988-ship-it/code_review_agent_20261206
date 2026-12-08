"""A log of every model request: one JSON line per request, written when its reply (or error) comes back.

A line holds what the request added to its conversation, the full reply (``reasoning_content``
included), usage, timing and any error. The first line of a conversation also has the tool
definitions. A message is written once, in the line of the request that first sent it, so
the log grows with the conversations, not with their square: the ``messages`` of a
conversation's lines, each followed by its ``reply``, rebuild the whole history.

Lines carry the caller's tags (sample, stage, candidate, ...), a conversation id and ``turn``,
the request's number within its conversation. The text is what went to the model API: the
diff is redacted before that, and the tools refuse to read sensitive files.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .llm import AssistantTurn


class CallLog:
    """An append-only JSONL file, shared by threads; each line is flushed as it is written.

    A failed write never ends a review: the log stops and ``failure`` says why.
    """

    def __init__(self, path: Path):
        self.path = path
        self.failure = ""
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def trace(self, **tags: Any) -> Trace:
        return Trace(self, tags)

    def write(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        with self._lock:
            if self.failure or self._file.closed:
                return
            try:
                self._file.write(line)
                self._file.flush()
            except OSError as exc:
                self.failure = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        with self._lock:
            self._file.close()

    def __enter__(self) -> CallLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class Trace:
    """Where an agent run's requests are logged, and the tags that say what the run was for."""

    log: CallLog
    tags: dict[str, Any] = field(default_factory=dict)

    def child(self, **tags: Any) -> Trace:
        return Trace(self.log, {**self.tags, **tags})

    def conversation(self, *, model: str, effort: str, max_tokens: int, tools: list[dict[str, Any]]) -> Conversation:
        return Conversation(self, model=model, effort=effort, max_tokens=max_tokens, tools=tools)


class Conversation:
    """One agent run. ``record`` each request before its reply is appended to the history."""

    def __init__(self, trace: Trace, *, model: str, effort: str, max_tokens: int, tools: list[dict[str, Any]]):
        self.trace = trace
        self.id = uuid.uuid4().hex[:12]
        self.model, self.effort, self.max_tokens, self.tools = model, effort, max_tokens, tools
        self._logged = 0  # messages already written

    def record(self, turn: int, messages: list[dict[str, Any]], *, sent: datetime, elapsed: float,
               reply: AssistantTurn | None = None, error: str = "") -> None:
        entry: dict[str, Any] = {
            "time": sent.isoformat(timespec="milliseconds"),
            "conversation": self.id,
            "turn": turn,
            **self.trace.tags,
            "model": self.model,
            "effort": self.effort,
            "max_tokens": self.max_tokens,
        }
        if self._logged == 0:
            entry["tools"] = self.tools
        entry["messages"] = messages[self._logged:]
        if reply is not None:
            entry.update(reply=reply.message, finish_reason=reply.finish_reason, usage=asdict(reply.usage))
        else:
            entry["error"] = error
        entry["elapsed"] = round(elapsed, 2)
        self.trace.log.write(entry)
        self._logged = len(messages) + (reply is not None)  # the reply goes into the history next
