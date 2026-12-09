"""提供给大模型调用的工具集：包含 6 个只读仓库工具和 3 个结构化提交工具。

每个工具的参数都由 Pydantic 模型定义。发送给模型的 JSON Schema 会转换成符合
DeepSeek 严格工具模式（strict mode）要求的形态：所有字段均必填、禁止额外字段
（``additionalProperties: false``）、展开内联 ``$ref``，并移除 ``title`` 与 ``default`` 键。
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError

from .models import StrictModel, SubmitDuplicates, SubmitFindings, Verdict
from .repo import AccessDenied, GitError, RepoView

# 工具返回内容及各只读工具的默认输出上限，防止单次返回过长撑爆上下文
MAX_OUTPUT_CHARS = 20_000
READ_FILE_MAX_LINES = 400
GREP_MAX_MATCHES = 100
LIST_FILES_MAX = 200
GIT_LOG_MAX = 20
BLAME_MAX_LINES = 200

# 三个结构化提交工具的名称常量
SUBMIT_FINDINGS = "submit_findings"
SUBMIT_VERDICT = "submit_verdict"
SUBMIT_DUPLICATES = "submit_duplicates"


# -- Schema 转换 ----------------------------------------------------------------------------------


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """将 Pydantic 模型导出为 DeepSeek 严格工具模式兼容的扁平 JSON Schema。"""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            # 内联展开所有 $ref 引用，DeepSeek strict 模式不接受 $defs/$ref
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                return walk(copy.deepcopy(defs[name]))
            # 去掉 Pydantic 自动生成的 title 和 default 键，保持 Schema 精简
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
    """单个模型可调用工具的定义。"""

    name: str  # 工具名称
    description: str  # 面向模型的工具用途说明
    params: type[BaseModel]  # 工具参数对应的 Pydantic 模型类
    handler: Callable[[Any], str] | None = None  # 执行回调；提交工具为 None，由 agent 循环直接拦截处理

    def schema(self, strict: bool) -> dict[str, Any]:
        """生成符合 OpenAI function calling 格式的工具声明字典。"""
        fn: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": strict_schema(self.params),
        }
        if strict:
            fn["strict"] = True
        return {"type": "function", "function": fn}


class ToolRegistry:
    """工具注册与调度执行器，负责参数校验、错误兜底和输出长度截断。"""

    def __init__(self, tools: list[Tool], *, max_output_chars: int = MAX_OUTPUT_CHARS):
        self._tools = {t.name: t for t in tools}  # 名称到工具对象的映射
        self._order = [t.name for t in tools]  # 保持工具声明的稳定顺序以利缓存命中
        self.max_output_chars = max_output_chars  # 单个工具返回的最大字符数

    def get(self, name: str) -> Tool | None:
        """按名称查找已注册工具。"""
        return self._tools.get(name)

    def schemas(self, strict: bool) -> list[dict[str, Any]]:
        """按注册顺序生成所有工具的 JSON Schema 列表。"""
        return [self._tools[n].schema(strict) for n in self._order]

    def execute(self, name: str, arguments: str) -> str:
        """校验 JSON 参数并执行对应工具；任何异常均转为 ``Error: ...`` 文本反馈给模型。"""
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
        except Exception as exc:  # 兜底捕获未预期异常，防止单个工具 bug 中断整次审查
            return f"Error: 工具执行失败：{type(exc).__name__}: {exc}"
        return truncate(output, self.max_output_chars)


# 工具输出被截断时附加在末行开头的标记前缀（CallRecord 会据此判断 truncated 标志）
TRUNCATION_MARK = "…[输出已截断："


def truncate(text: str, limit: int) -> str:
    """若输出超过 ``limit`` 字符则截断并在末尾附带统一格式的截断提示。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n{TRUNCATION_MARK}共 {len(text)} 字符，只显示前 {limit} 字符。请缩小范围后重试]"


def _brief_errors(exc: ValidationError) -> str:
    """提取 Pydantic ``ValidationError`` 中的前 5 条错误并格式化为简洁中文提示。"""
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(x) for x in err["loc"]) or "(根)"
        parts.append(f"{loc}: {err['msg']}")
    return "；".join(parts)


# -- 仓库只读工具 ---------------------------------------------------------------------------------
# 注意：以下 6 个参数模型类不要新增类 docstring，避免改变 strict_schema 生成的 JSON Schema


# read_file 工具参数
class ReadFileParams(StrictModel):
    path: str = Field(description="仓库相对路径")
    start_line: int = Field(description="起始行号，从 1 开始")
    end_line: int = Field(description=f"结束行号（含）。单次最多 {READ_FILE_MAX_LINES} 行；不确定范围时填 1 和 {READ_FILE_MAX_LINES}")


# grep 工具参数
class GrepParams(StrictModel):
    pattern: str = Field(description="扩展正则表达式（git grep -E）")
    path_glob: str = Field(description="限定文件的 glob，例如 server/**/*.ts；空字符串表示整个仓库")


# list_files 工具参数
class ListFilesParams(StrictModel):
    path_glob: str = Field(description="glob，例如 web/features/**/*.tsx；空字符串表示全部文件")


# git_log 工具参数
class GitLogParams(StrictModel):
    path: str = Field(description="仓库相对路径")
    max_count: int = Field(description=f"最多返回几条提交，最大 {GIT_LOG_MAX}")


# git_show 工具参数
class GitShowParams(StrictModel):
    rev: str = Field(description="提交号或引用，例如 HEAD~1、a1b2c3d")
    path: str = Field(description="要查看的文件在该版本的内容；空字符串表示查看整个提交的改动")


# git_blame 工具参数
class GitBlameParams(StrictModel):
    path: str = Field(description="仓库相对路径")
    start_line: int = Field(description="起始行号，从 1 开始")
    end_line: int = Field(description=f"结束行号（含），最多 {BLAME_MAX_LINES} 行")


def build_read_tools(view: RepoView) -> list[Tool]:
    """基于给定的 ``RepoView`` 构造 6 个绑定当前代码快照的只读工具实例。"""
    def read_file(p: ReadFileParams) -> str:
        """按行范围读取文件内容，并附带右对齐行号及翻页提示。"""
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
        """在仓库中按扩展正则搜索，最多返回 ``GREP_MAX_MATCHES`` 条匹配。"""
        if not p.pattern:
            raise ValueError("pattern 不能为空")
        matches = view.grep(p.pattern, p.path_glob)
        if not matches:
            return "没有匹配"
        shown = matches[:GREP_MAX_MATCHES]
        more = f"\n…[共 {len(matches)} 条匹配，只显示前 {GREP_MAX_MATCHES} 条，请缩小范围]" if len(matches) > len(shown) else ""
        return "\n".join(shown) + more

    def list_files(p: ListFilesParams) -> str:
        """列出受版本控制的文件，最多返回 ``LIST_FILES_MAX`` 条。"""
        files = view.list_files(p.path_glob)
        if not files:
            return "没有匹配的文件"
        shown = files[:LIST_FILES_MAX]
        more = f"\n…[共 {len(files)} 个文件，只显示前 {LIST_FILES_MAX} 个，请缩小范围]" if len(files) > len(shown) else ""
        return "\n".join(shown) + more

    def git_log(p: GitLogParams) -> str:
        """查询单个文件的最近提交历史，条数限制在 1 到 ``GIT_LOG_MAX`` 之间。"""
        n = min(max(1, p.max_count), GIT_LOG_MAX)
        return view.log(p.path, n) or "没有提交记录"

    def git_show(p: GitShowParams) -> str:
        """查看指定提交的补丁详情或文件快照内容。"""
        return view.show(p.rev, p.path)

    def git_blame(p: GitBlameParams) -> str:
        """查询文件指定行范围的最近修改提交记录，限制单次最多 ``BLAME_MAX_LINES`` 行。"""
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


# -- 提交工具 -------------------------------------------------------------------------------------

# reviewer 提交候选缺陷的工具定义
SUBMIT_FINDINGS_TOOL = Tool(
    SUBMIT_FINDINGS,
    "提交审查结果。审查完成后必须调用一次；没有发现问题就提交空列表。",
    SubmitFindings,
)
# verifier 提交核实结论的工具定义
SUBMIT_VERDICT_TOOL = Tool(
    SUBMIT_VERDICT,
    "提交对候选缺陷的判定。检验完成后必须调用一次。",
    Verdict,
)
# dedupe 提交跨视角重复分组的工具定义
SUBMIT_DUPLICATES_TOOL = Tool(
    SUBMIT_DUPLICATES,
    "提交哪些问题说的是同一个缺陷。必须调用一次；没有重复就提交空列表。",
    SubmitDuplicates,
)


def parse_submit(model: type[StrictModel], arguments: str) -> StrictModel:
    """校验模型调用提交工具时传入的 JSON 参数；失败时抛出含可读原因的 ``ValueError`` 以反馈给模型。"""
    try:
        return model.model_validate_json(arguments or "{}")
    except ValidationError as exc:
        raise ValueError(_brief_errors(exc)) from exc
    except json.JSONDecodeError as exc:  # pragma: no cover - pydantic 已将 JSON 错误包装为 ValidationError
        raise ValueError(str(exc)) from exc
