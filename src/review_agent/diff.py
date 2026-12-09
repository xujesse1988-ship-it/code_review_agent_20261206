"""获取 git diff、解析结构、过滤噪音文件、脱敏密钥，并渲染为模型易读的格式。

渲染后的 diff 会在每行上下文和新增行左侧标注新版本文件中的行号，
使模型无需在 hunk 内手动数行即可直接准确引用 ``file:line``。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from .repo import GitError, Snapshot, check_rev, resolve_commit, run_git

# 生成 diff 时统一附加的 git 参数：关闭着色、禁用外部 diff 工具、保留 3 行上下文、开启重命名检测
DIFF_ARGS = ["--no-color", "--no-ext-diff", "-U3", "--find-renames"]


# -- 审查范围定义与获取 --------------------------------------------------------------------------


@dataclass
class DiffSpec:
    """描述要审查的 git 改动范围规格。"""

    kind: Literal["worktree", "staged", "range", "commit"]  # 改动来源类型
    range: str | None = None  # 提交区间表达式，格式为 "A...B" 或 "A..B"
    commit: str | None = None  # 单个提交的 revision（仅 kind == "commit" 时使用）
    paths: list[str] = field(default_factory=list)  # 限定审查的路径前缀列表，空列表表示全仓库


@dataclass
class RawDiff:
    """从 git 读取的原始 diff 文本及其关联的快照与提交信息。"""

    text: str  # 原始 unified diff 文本
    snapshot: Snapshot  # 对应的仓库快照（供后续只读工具绑定同一版本）
    description: str  # 审查范围的人类可读描述
    commit_message: str = ""  # 关联的提交说明（工作区/暂存区审查时为空）


def get_diff(root: Path, spec: DiffSpec) -> RawDiff:
    """根据 ``DiffSpec`` 从仓库执行 git diff/show，返回原始 diff 及对应的代码快照。"""
    pathspec = ["--", *spec.paths] if spec.paths else []
    if spec.kind == "worktree":
        text = run_git(root, ["diff", *DIFF_ARGS, "HEAD", *pathspec])
        return RawDiff(text, Snapshot("worktree"), "工作区未提交的改动")
    if spec.kind == "staged":
        text = run_git(root, ["diff", "--cached", *DIFF_ARGS, *pathspec])
        return RawDiff(text, Snapshot("index"), "暂存区的改动")
    if spec.kind == "commit":
        sha = resolve_commit(root, spec.commit or "")
        text = run_git(root, ["show", "--format=", *DIFF_ARGS, sha, *pathspec])
        message = run_git(root, ["log", "-1", "--format=%B", sha]).strip()
        return RawDiff(text, Snapshot("commit", sha), f"提交 {sha[:10]}", message)
    if spec.kind == "range":
        base, sep, head = _split_range(spec.range or "")
        head_sha = resolve_commit(root, head or "HEAD")
        text = run_git(root, ["diff", *DIFF_ARGS, f"{base}{sep}{head_sha}", *pathspec])
        log_range = f"{base}..{head_sha}" if sep == ".." else f"{base}...{head_sha}"
        messages = run_git(root, ["log", "-n20", "--format=- %s", log_range]).strip()
        return RawDiff(text, Snapshot("commit", head_sha), f"{base}{sep}{head or 'HEAD'}", messages)
    raise ValueError(f"unknown diff kind {spec.kind}")


def _split_range(value: str) -> tuple[str, str, str]:
    """拆分 ``A...B`` 或 ``A..B`` 区间字符串，并校验两侧 revision 合法性。"""
    for sep in ("...", ".."):
        if sep in value:
            base, head = value.split(sep, 1)
            check_rev(base)
            if head:
                check_rev(head)
            return base, sep, head
    raise GitError(f"范围必须写成 A...B 或 A..B：{value!r}")


# -- diff 解析 ------------------------------------------------------------------------------------


@dataclass
class DiffLine:
    """diff hunk 中的单行内容及其在新旧文件中的行号映射。"""

    tag: Literal[" ", "+", "-"]  # 行前缀标记：空格为上下文，+ 为新增，- 为删除
    old_no: int | None  # 在旧文件里的行号（新增行为 None）
    new_no: int | None  # 在新文件里的行号（删除行为 None）
    text: str  # 去掉前缀标记后的行正文


@dataclass
class Hunk:
    """单个连续修改块（以 ``@@ ... @@`` 开头）。"""

    old_start: int  # 旧文件起始行号
    old_count: int  # 旧文件覆盖行数
    new_start: int  # 新文件起始行号
    new_count: int  # 新文件覆盖行数
    header: str  # ``@@`` 之后的上下文函数签名提示
    lines: list[DiffLine] = field(default_factory=list)  # 该 hunk 包含的所有 diff 行


@dataclass
class FileDiff:
    """单个文件在本次 diff 中的完整解析结果。"""

    path: str  # 新版本中的文件路径（若文件被删除，则为原路径）
    old_path: str  # 旧版本中的文件路径
    status: Literal["added", "deleted", "modified", "renamed"]  # 文件变更状态
    is_binary: bool = False  # 是否为二进制文件
    hunks: list[Hunk] = field(default_factory=list)  # 文件包含的所有 hunk 列表

    @property
    def additions(self) -> int:
        """统计该文件的新增行数。"""
        return sum(1 for h in self.hunks for ln in h.lines if ln.tag == "+")

    @property
    def deletions(self) -> int:
        """统计该文件的删除行数。"""
        return sum(1 for h in self.hunks for ln in h.lines if ln.tag == "-")

    @property
    def added_lines(self) -> set[int]:
        """返回所有新增行在新版本文件中的行号集合。"""
        return {ln.new_no for h in self.hunks for ln in h.lines if ln.tag == "+" and ln.new_no is not None}

    def near_change(self, line: int, slack: int = 3) -> bool:
        """判断新文件行号 ``line`` 是否落在任意新增行或删除锚点行的 ``slack`` 行容差范围内。"""
        for h in self.hunks:
            for ln in h.lines:
                if ln.tag == "+" and ln.new_no is not None and abs(ln.new_no - line) <= slack:
                    return True
                if ln.tag == "-":
                    anchor = _new_anchor(h, ln)
                    if abs(anchor - line) <= slack:
                        return True
        return False


def _new_anchor(hunk: Hunk, removed: DiffLine) -> int:
    """计算被删除行 ``removed`` 在新文件中的位置锚点：取其后最近一个在新文件中存在的行号。"""
    seen = False
    for ln in hunk.lines:
        if ln is removed:
            seen = True
            continue
        if seen and ln.new_no is not None:
            return ln.new_no
    # 若删除发生在 hunk 末尾且之后没有保留行，则回落到 hunk 新范围的最后一行
    return hunk.new_start + max(hunk.new_count - 1, 0)


# 匹配 unified diff 的 hunk 头行：@@ -old_start[,old_count] +new_start[,new_count] @@[header]
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")

# git C 风格路径引号内可能出现的转义序列映射（开启 core.quotePath=false 时仅会出现这 4 种）
_UNESCAPE = {'\\"': '"', "\\\\": "\\", "\\t": "\t", "\\n": "\n"}


def _strip_prefix(path: str) -> str:
    """去除 git diff 头部路径中的 ``a/``、``b/`` 前缀以及 C 风格引号转义。"""
    path = path.rstrip("\n")
    if path.endswith("\t"):  # 路径包含空格时，git 会在 ---/+++ 行的路径末尾附加一个制表符
        path = path[:-1]
    if len(path) >= 2 and path.startswith('"') and path.endswith('"'):
        path = re.sub(r'\\["\\tn]', lambda m: _UNESCAPE[m.group(0)], path[1:-1])
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_diff(text: str) -> list[FileDiff]:
    """将 unified diff 文本解析为按文件组织的 ``FileDiff`` 列表，并计算每行的精确行号。"""
    files: list[FileDiff] = []
    current: FileDiff | None = None
    hunk: Hunk | None = None
    old_no = new_no = 0
    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            current = FileDiff(path="", old_path="", status="modified")
            files.append(current)
            hunk = None
            m = re.match(r'^diff --git (?:"?a/)(.+?)"? (?:"?b/)(.+?)"?$', raw)
            if m:
                current.old_path, current.path = m.group(1), m.group(2)
            continue
        if current is None:
            continue
        # 尚未进入首个 hunk 前，解析文件级元信息（新增/删除/重命名/二进制/路径）
        if hunk is None:
            if raw.startswith("new file mode"):
                current.status = "added"
            elif raw.startswith("deleted file mode"):
                current.status = "deleted"
            elif raw.startswith("rename from "):
                current.status = "renamed"
                current.old_path = raw[len("rename from "):]
            elif raw.startswith("rename to "):
                current.path = raw[len("rename to "):]
            elif raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
                current.is_binary = True
            elif raw.startswith("--- "):
                if raw[4:].strip() != "/dev/null":
                    current.old_path = _strip_prefix(raw[4:])
            elif raw.startswith("+++ "):
                if raw[4:].strip() == "/dev/null":
                    current.path = current.old_path
                else:
                    current.path = _strip_prefix(raw[4:])
        m = _HUNK_RE.match(raw)
        if m:
            hunk = Hunk(
                old_start=int(m.group(1)),
                old_count=int(m.group(2)) if m.group(2) is not None else 1,
                new_start=int(m.group(3)),
                new_count=int(m.group(4)) if m.group(4) is not None else 1,
                header=m.group(5).strip(),
            )
            current.hunks.append(hunk)
            old_no, new_no = hunk.old_start, hunk.new_start
            continue
        # 忽略 hunk 之外的行以及 "\ No newline at end of file" 提示行
        if hunk is None or not raw or raw.startswith("\\"):
            continue
        tag, body = raw[0], raw[1:]
        if tag == " ":
            hunk.lines.append(DiffLine(" ", old_no, new_no, body))
            old_no += 1
            new_no += 1
        elif tag == "+":
            hunk.lines.append(DiffLine("+", None, new_no, body))
            new_no += 1
        elif tag == "-":
            hunk.lines.append(DiffLine("-", old_no, None, body))
            old_no += 1
    return files


# -- 文件过滤 --------------------------------------------------------------------------------------

# 跳过审查的包管理锁文件、第三方/构建目录及压缩/生成/静态资源后缀
_LOCKFILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "Pipfile.lock",
    "Cargo.lock", "go.sum", "composer.lock", "Gemfile.lock", "bun.lockb",
}
_SKIP_DIRS = {"node_modules", "vendor", "dist", "build", ".next", "coverage", "__generated__", "generated"}
_SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".snap", ".lock", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf")


def skip_reason(f: FileDiff) -> str | None:
    """判断文件是否应跳过代码审查；需跳过则返回中文原因，否则返回 None。"""
    p = PurePosixPath(f.path)
    if f.is_binary:
        return "二进制文件"
    if p.name in _LOCKFILES:
        return "lockfile"
    if any(part in _SKIP_DIRS for part in p.parts[:-1]):
        return "生成或第三方代码目录"
    if p.name.endswith(_SKIP_SUFFIXES):
        return "生成文件或资源文件"
    if not f.hunks:
        return "没有文本改动"
    return None


# -- 敏感信息脱敏 ----------------------------------------------------------------------------------

# 常见私钥块及主流平台 API 令牌正则（整段替换为 [REDACTED]）
_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[^\n]*"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
]
# 匹配赋值给敏感变量名（api_key/secret/token/password 等）的字符串字面量，仅对值部分打码
_ASSIGNED_SECRET = re.compile(
    r"""(?i)\b((?:api[_-]?key|secret|token|passwd|password|access[_-]?key|private[_-]?key)\w*["']?\s*[:=]\s*["'])([^"'\s]{8,})(["'])"""
)


def redact_secrets(text: str) -> tuple[str, int]:
    """对文本中的疑似密钥与凭据进行脱敏替换，返回 ``(脱敏后文本, 替换总次数)``。"""
    count = 0
    for pat in _SECRET_PATTERNS:
        text, n = pat.subn("[REDACTED]", text)
        count += n
    text, n = _ASSIGNED_SECRET.subn(lambda m: f"{m.group(1)}[REDACTED]{m.group(3)}", text)
    return text, count + n


# -- 模型视图渲染 ----------------------------------------------------------------------------------

# 文件状态对应的中文展示标签
_STATUS_LABEL = {"added": "新增", "deleted": "删除", "modified": "修改", "renamed": "重命名"}


def render_for_model(files: list[FileDiff]) -> str:
    """将过滤后的 ``FileDiff`` 列表渲染为带左侧新文件行号的文本，供模型直接引用行号。"""
    out: list[str] = []
    for f in files:
        label = _STATUS_LABEL[f.status]
        if f.status == "renamed":
            label += f"，原路径 {f.old_path}"
        out.append(f"### {f.path}（{label}）")
        for h in f.hunks:
            out.append(f"@@ -{h.old_start},{h.old_count} +{h.new_start},{h.new_count} @@ {h.header}".rstrip())
            for ln in h.lines:
                num = f"{ln.new_no:>6}" if ln.new_no is not None else " " * 6
                out.append(f"{num} {ln.tag}| {ln.text}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"
