"""大模型调用日志记录器：每次请求对应一条 JSONL 记录，在收到回复或报错时立即落盘。

每条记录包含本轮新增到对话中的消息、完整回复（含 ``reasoning_content``）、token 用量、
耗时及错误信息；每个对话的首条记录还会附带工具定义。同一条历史消息只在首次发送它的那条记录中写入一次，
因此日志体积随对话轮数线性增长而非平方增长：按顺序拼接同一对话各条记录的 ``messages`` 与 ``reply``，
即可完整还原整个对话历史。

每行还会附带调用方传入的标签（如 sample、stage、candidate 等）、对话 ID 以及对话内轮次 ``turn``。
日志中保存的是实际发往模型 API 的文本：diff 此前已完成脱敏，且仓库只读工具会拦截敏感文件。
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
    """线程安全的只追加 JSONL 日志文件，每写入一行立即 flush。

    写入失败不会中断正在进行的审查：日志器会停止后续写入，并将失败原因记录在 ``failure`` 中。
    """

    def __init__(self, path: Path):
        self.path = path  # 日志文件路径
        self.failure = ""  # 首次发生写入异常时的错误说明
        self._lock = threading.Lock()  # 保护多线程并发写入的互斥锁
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")

    def trace(self, **tags: Any) -> Trace:
        """创建一个绑定初始标签的 ``Trace`` 对象。"""
        return Trace(self, tags)

    def write(self, entry: dict[str, Any]) -> None:
        """将单条日志字典序列化为 JSON 行并线程安全地写入磁盘。"""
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
        """加锁并关闭底层日志文件句柄。"""
        with self._lock:
            self._file.close()

    def __enter__(self) -> CallLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class Trace:
    """记录单次 agent 运行的日志去向及上下文标签（用于标识阶段、视角或样本等）。"""

    log: CallLog  # 底层 JSONL 日志写入器
    tags: dict[str, Any] = field(default_factory=dict)  # 附加到每条日志上的元数据标签

    def child(self, **tags: Any) -> Trace:
        """派生一个新的 ``Trace``，在继承当前标签的基础上合并或覆盖新标签。"""
        return Trace(self.log, {**self.tags, **tags})

    def conversation(self, *, model: str, effort: str, max_tokens: int, tools: list[dict[str, Any]]) -> Conversation:
        """为单次 agent 对话创建对应的 ``Conversation`` 记录器。"""
        return Conversation(self, model=model, effort=effort, max_tokens=max_tokens, tools=tools)


class Conversation:
    """单次 agent 对话的增量日志记录器。

    应在每次向模型发出请求并得到回复（或报错）后、且把 ``reply.message`` 追加回历史之前调用 ``record``。
    """

    def __init__(self, trace: Trace, *, model: str, effort: str, max_tokens: int, tools: list[dict[str, Any]]):
        self.trace = trace
        self.id = uuid.uuid4().hex[:12]  # 对话唯一短 ID
        self.model, self.effort, self.max_tokens, self.tools = model, effort, max_tokens, tools
        self._logged = 0  # 已写入日志的历史消息条数，用于切片提取本轮增量消息

    def record(self, turn: int, messages: list[dict[str, Any]], *, sent: datetime, elapsed: float,
               reply: AssistantTurn | None = None, error: str = "") -> None:
        """写入当前轮次的增量消息、模型回复（或错误）、耗时与用量。"""
        entry: dict[str, Any] = {
            "time": sent.isoformat(timespec="milliseconds"),
            "conversation": self.id,
            "turn": turn,
            **self.trace.tags,
            "model": self.model,
            "effort": self.effort,
            "max_tokens": self.max_tokens,
        }
        # 仅在对话首条日志中记录工具定义，避免后续每轮重复膨胀
        if self._logged == 0:
            entry["tools"] = self.tools
        entry["messages"] = messages[self._logged:]
        if reply is not None:
            entry.update(reply=reply.message, finish_reason=reply.finish_reason, usage=asdict(reply.usage))
        else:
            entry["error"] = error
        entry["elapsed"] = round(elapsed, 2)
        self.trace.log.write(entry)
        # reply.message 随后会被调用方追加到 messages 中，因此成功拿到回复时需多计 1 条已记录消息
        self._logged = len(messages) + (reply is not None)
