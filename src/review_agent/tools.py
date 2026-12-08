"""Tools the model can call: six read-only repository tools and two submit tools.

Every tool's parameters are a Pydantic model. The JSON schema sent to the model is
derived from it in the shape DeepSeek's strict mode accepts: every property required,
``additionalProperties: false``, no ``$ref``, no ``title`` / ``default`` keys.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from .models import StrictModel, SubmitDuplicates, SubmitFindings, Verdict
from .repo import AccessDenied, GitError, RepoView

MAX_OUTPUT_CHARS = 20_000
READ_FILE_MAX_LINES = 400
GREP_MAX_MATCHES = 100
LIST_FILES_MAX = 200
GIT_LOG_MAX = 20
BLAME_MAX_LINES = 200

SUBMIT_FINDINGS = "submit_findings"
SUBMIT_VERDICT = "submit_verdict"
SUBMIT_DUPLICATES = "submit_duplicates"


# -- schema ---------------------------------------------------------------------------------------


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                return walk(copy.deepcopy(defs[name]))
            out = {k: walk(v) for k, v in node.items() if k not in ("title", "default")}
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"])
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


@dataclass
class Tool:
    name: str
    description: str
    params: type[BaseModel]
    handler: Callable[[Any], str] | None = None  # None for submit tools: the agent loop handles them

    def schema(self, strict: bool) -> dict[str, Any]:
        fn: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": strict_schema(self.params),
        }
        if strict:
            fn["strict"] = True
        return {"type": "function", "function": fn}


class ToolRegistry:
    def __init__(self, tools: list[Tool], *, max_output_chars: int = MAX_OUTPUT_CHARS):
        self._tools = {t.name: t for t in tools}
        self._order = [t.name for t in tools]
        self.max_output_chars = max_output_chars

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self, strict: bool) -> list[dict[str, Any]]:
        return [self._tools[n].schema(strict) for n in self._order]

    def execute(self, name: str, arguments: str) -> str:
        tool = self._tools.get(name)
        if tool is None or tool.handler is None:
            return f"Error: 没有名为 {name!r} 的工具。可用工具：{', '.join(self._order)}"
        try:
            params = tool.params.model_validate_json(arguments or "{}")
        except ValidationError as exc:
            return f"Error: 参数不合法：{_brief_errors(exc)}"
        try:
            output = tool.handler(params)
        except (AccessDenied, FileNotFoundError, GitError, ValueError) as exc:
            return f"Error: {exc}"
        except Exception as exc:  # a tool bug must not end the review
            return f"Error: 工具执行失败：{type(exc).__name__}: {exc}"
        return truncate(output, self.max_output_chars)


TRUNCATION_MARK = "…[输出已截断："  # starts the last line of a truncated tool output


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n{TRUNCATION_MARK}共 {len(text)} 字符，只显示前 {limit} 字符。请缩小范围后重试]"


def _brief_errors(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(x) for x in err["loc"]) or "(根)"
        parts.append(f"{loc}: {err['msg']}")
    return "；".join(parts)


# -- read-only tools --------------------------------------------------------------------------------


class ReadFileParams(StrictModel):
    path: str = Field(description="仓库相对路径")
    start_line: int = Field(description="起始行号，从 1 开始")
    end_line: int = Field(description=f"结束行号（含）。单次最多 {READ_FILE_MAX_LINES} 行；不确定范围时填 1 和 {READ_FILE_MAX_LINES}")


class GrepParams(StrictModel):
    pattern: str = Field(description="扩展正则表达式（git grep -E）")
    path_glob: str = Field(description="限定文件的 glob，例如 server/**/*.ts；空字符串表示整个仓库")


class ListFilesParams(StrictModel):
    path_glob: str = Field(description="glob，例如 web/features/**/*.tsx；空字符串表示全部文件")


class GitLogParams(StrictModel):
    path: str = Field(description="仓库相对路径")
    max_count: int = Field(description=f"最多返回几条提交，最大 {GIT_LOG_MAX}")


class GitShowParams(StrictModel):
    rev: str = Field(description="提交号或引用，例如 HEAD~1、a1b2c3d")
    path: str = Field(description="要查看的文件在该版本的内容；空字符串表示查看整个提交的改动")


class GitBlameParams(StrictModel):
    path: str = Field(description="仓库相对路径")
    start_line: int = Field(description="起始行号，从 1 开始")
    end_line: int = Field(description=f"结束行号（含），最多 {BLAME_MAX_LINES} 行")


def build_read_tools(view: RepoView) -> list[Tool]:
    def read_file(p: ReadFileParams) -> str:
        text = view.read_text(p.path)
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return f"{p.path}：空文件"
        start = max(1, p.start_line)
        if start > total:
            raise ValueError(f"start_line={start} 超出文件行数（共 {total} 行）")
        end = min(max(start, p.end_line), total, start + READ_FILE_MAX_LINES - 1)
        body = "\n".join(f"{i:>6}| {lines[i - 1]}" for i in range(start, end + 1))
        note = ""
        if end < min(p.end_line, total):
            note = f"\n…[单次最多 {READ_FILE_MAX_LINES} 行，继续读请从第 {end + 1} 行开始]"
        return f"{p.path}（第 {start}-{end} 行，共 {total} 行）\n{body}{note}"

    def grep(p: GrepParams) -> str:
        if not p.pattern:
            raise ValueError("pattern 不能为空")
        matches = view.grep(p.pattern, p.path_glob)
        if not matches:
            return "没有匹配"
        shown = matches[:GREP_MAX_MATCHES]
        more = f"\n…[共 {len(matches)} 条匹配，只显示前 {GREP_MAX_MATCHES} 条，请缩小范围]" if len(matches) > len(shown) else ""
        return "\n".join(shown) + more

    def list_files(p: ListFilesParams) -> str:
        files = view.list_files(p.path_glob)
        if not files:
            return "没有匹配的文件"
        shown = files[:LIST_FILES_MAX]
        more = f"\n…[共 {len(files)} 个文件，只显示前 {LIST_FILES_MAX} 个，请缩小范围]" if len(files) > len(shown) else ""
        return "\n".join(shown) + more

    def git_log(p: GitLogParams) -> str:
        n = min(max(1, p.max_count), GIT_LOG_MAX)
        return view.log(p.path, n) or "没有提交记录"

    def git_show(p: GitShowParams) -> str:
        return view.show(p.rev, p.path)

    def git_blame(p: GitBlameParams) -> str:
        start = max(1, p.start_line)
        end = min(max(start, p.end_line), start + BLAME_MAX_LINES - 1)
        return view.blame(p.path, start, end)

    return [
        Tool("read_file", "读取仓库中的文件，输出带行号。读的是本次审查对应版本的代码。", ReadFileParams, read_file),
        Tool("grep", "在仓库中按正则搜索代码，返回 路径:行号:内容。用来找定义、调用方和用法。", GrepParams, grep),
        Tool("list_files", "按 glob 列出仓库中受版本控制的文件。", ListFilesParams, list_files),
        Tool("git_log", "查看某个文件最近的提交记录。", GitLogParams, git_log),
        Tool("git_show", "查看某次提交的改动，或某个文件在某个版本的内容。", GitShowParams, git_show),
        Tool("git_blame", "查看文件中某几行最后是由哪次提交修改的。", GitBlameParams, git_blame),
    ]


# -- submit tools ---------------------------------------------------------------------------------

SUBMIT_FINDINGS_TOOL = Tool(
    SUBMIT_FINDINGS,
    "提交审查结果。审查完成后必须调用一次；没有发现问题就提交空列表。",
    SubmitFindings,
)
SUBMIT_VERDICT_TOOL = Tool(
    SUBMIT_VERDICT,
    "提交对候选缺陷的判定。检验完成后必须调用一次。",
    Verdict,
)


SUBMIT_DUPLICATES_TOOL = Tool(
    SUBMIT_DUPLICATES,
    "提交哪些问题说的是同一个缺陷。必须调用一次；没有重复就提交空列表。",
    SubmitDuplicates,
)


def parse_submit(model: type[StrictModel], arguments: str) -> StrictModel:
    """Validate submit-tool arguments; raises ValueError with a message meant for the model."""
    try:
        return model.model_validate_json(arguments or "{}")
    except ValidationError as exc:
        raise ValueError(_brief_errors(exc)) from exc
    except json.JSONDecodeError as exc:  # pragma: no cover - pydantic wraps this already
        raise ValueError(str(exc)) from exc
