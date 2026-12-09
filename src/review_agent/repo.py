"""基于固定快照的 git 仓库只读访问层。

每次代码审查只针对某一个固定版本的快照：工作区（worktree）、暂存区（index，即 ``--staged``）
或某个提交（范围或单提交）。模型发起的所有读取操作都经过 :class:`RepoView`，由它锁定对应快照，
并拦截仓库目录之外的路径以及疑似密钥、凭据文件。
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

# 单次 git 子进程命令的超时时间（秒）
GIT_TIMEOUT_SECONDS = 60

# 允许作为 git revision 传入的字符白名单：拒绝以短横线开头或含空白/特殊字符的值，防止选项注入
_REV_RE = re.compile(r"^[A-Za-z0-9_./^~@{}:+-]+$")

# 视为敏感凭据的文件名与后缀（不向模型暴露）
_SENSITIVE_NAMES = {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials.json", ".netrc", ".npmrc", ".pypirc"}
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks")
# 允许读取的环境变量示例模板文件名
_ENV_ALLOWED = {".env.example", ".env.sample", ".env.template"}


class GitError(Exception):
    """git 命令执行失败或超时时抛出的异常。"""


class AccessDenied(Exception):
    """模型尝试读取非法路径、敏感文件或受限提交历史时抛出的异常。"""


def run_git(root: Path, args: list[str], *, ok_codes: tuple[int, ...] = (0,)) -> str:
    """直接以参数列表执行 git 命令（不经过 shell）并返回标准输出；遇到非预期退出码时抛出 ``GitError``。"""
    # 关闭 core.quotePath，确保中文或非 ASCII 路径原样输出而非八进制转义
    cmd = ["git", "-c", "core.quotePath=false", "-C", str(root), *args]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git {args[0]} 超时（{GIT_TIMEOUT_SECONDS} 秒）") from exc
    if proc.returncode not in ok_codes:
        raise GitError(proc.stderr.strip() or f"git {args[0]} 失败，退出码 {proc.returncode}")
    return proc.stdout


def repo_root(path: Path) -> Path:
    """定位给定路径所属 git 仓库的根目录，若不是有效 git 仓库则抛出 ``GitError``。"""
    try:
        return Path(run_git(path, ["rev-parse", "--show-toplevel"]).strip())
    except GitError as exc:
        raise GitError(f"{path} 不是 git 仓库：{exc}") from exc


def check_rev(rev: str) -> str:
    """校验 git revision 字符串格式合法性，防止命令行选项注入或空值。"""
    if not rev or rev.startswith("-") or not _REV_RE.match(rev):
        raise AccessDenied(f"不合法的 revision：{rev!r}")
    return rev


def resolve_commit(root: Path, rev: str) -> str:
    """将 revision 解析为完整的 commit SHA；会先校验格式合法性。"""
    check_rev(rev)
    return run_git(root, ["rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}"]).strip()


def is_sensitive(path: str) -> bool:
    """判断路径是否指向疑似密钥、私钥或环境变量配置等敏感文件。"""
    name = PurePosixPath(path).name
    if name in _ENV_ALLOWED:
        return False
    if name == ".env" or name.startswith(".env."):
        return True
    if name in _SENSITIVE_NAMES or name.startswith("id_rsa"):
        return True
    return name.endswith(_SENSITIVE_SUFFIXES)


def normalize_path(path: str) -> str:
    """将模型传入的路径规范化为仓库相对 POSIX 路径；遇到越界、.git 或敏感文件则拒绝。"""
    p = path.strip().replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if not p:
        raise AccessDenied("路径为空")
    if p.startswith("/") or p.startswith("-"):
        raise AccessDenied(f"路径必须是仓库相对路径：{path!r}")
    parts = PurePosixPath(p).parts
    if any(part == ".." for part in parts):
        raise AccessDenied(f"路径不能包含 '..'：{path!r}")
    if parts and parts[0] == ".git":
        raise AccessDenied("不能读取 .git 目录")
    if is_sensitive(p):
        raise AccessDenied(f"出于安全原因，不读取疑似密钥或凭据的文件：{p}")
    return str(PurePosixPath(*parts))


@dataclass(frozen=True)
class Snapshot:
    """标识本次审查所绑定的代码快照版本。"""

    kind: Literal["worktree", "index", "commit"]  # 快照类型：工作区、暂存区或指定提交
    commit: str | None = None  # 当 kind == "commit" 时保存完整 commit SHA

    def describe(self) -> str:
        """返回用于错误提示或日志展示的中文快照描述。"""
        if self.kind == "worktree":
            return "工作区"
        if self.kind == "index":
            return "暂存区"
        return f"提交 {self.commit[:10] if self.commit else '?'}"


class RepoView:
    """固定快照下的仓库只读视图。

    当启用 ``confine_history`` 且快照类型为 ``commit`` 时，``show`` 仅允许查看被审查提交及其祖先提交。
    评测集需要此限制：因为被测仓库的后续历史中往往包含修复补丁（而在人工注入 bug 数据集中，
    可能包含注入前的原始正确代码），必须防止模型通过查看历史“作弊”。
    """

    def __init__(self, root: Path, snapshot: Snapshot, *, confine_history: bool = False):
        self.root = root.resolve()  # 规范化后的仓库根目录绝对路径
        self.snapshot = snapshot  # 锁定的代码快照
        self.confine_history = confine_history  # 是否限制 git show 访问快照之后的提交
        self._line_counts: dict[str, int | None] = {}  # 文件行数缓存，避免校验阶段重复读取

    # -- 文件读取与列表 --------------------------------------------------------------------------

    def read_text(self, path: str) -> str:
        """读取指定路径在当前快照下的文本内容。"""
        p = normalize_path(path)
        kind = self.snapshot.kind
        if kind == "worktree":
            full = (self.root / p).resolve()
            # 防止仓库内的符号链接指向仓库根目录之外
            if full != self.root and self.root not in full.parents:
                raise AccessDenied(f"路径指向仓库之外：{p}")
            if not full.is_file():
                raise FileNotFoundError(f"文件不存在：{p}")
            return full.read_text(encoding="utf-8", errors="replace")
        # 暂存区使用 ":path"，指定提交使用 "<sha>:path"
        spec = f":{p}" if kind == "index" else f"{self.snapshot.commit}:{p}"
        try:
            return run_git(self.root, ["show", spec])
        except GitError as exc:
            raise FileNotFoundError(f"文件不存在：{p}（{self.snapshot.describe()}）") from exc

    def line_count(self, path: str) -> int | None:
        """返回文件在当前快照下的总行数；无法读取时返回 None（结果会缓存）。"""
        if path not in self._line_counts:
            try:
                self._line_counts[path] = len(self.read_text(path).splitlines())
            except (AccessDenied, FileNotFoundError, GitError):
                self._line_counts[path] = None
        return self._line_counts[path]

    def list_files(self, path_glob: str = "") -> list[str]:
        """列出当前快照中受版本控制的文件，可按 glob 模式过滤。"""
        if self.snapshot.kind == "commit":
            out = run_git(self.root, ["ls-tree", "-r", "--name-only", self.snapshot.commit or "HEAD"])
        else:
            out = run_git(self.root, ["ls-files"])
        files = [f for f in out.splitlines() if f]
        pattern = path_glob.strip()
        if pattern:
            files = [f for f in files if _glob_match(f, pattern)]
        return files

    # -- 搜索与提交历史 --------------------------------------------------------------------------

    def grep(self, pattern: str, path_glob: str = "") -> list[str]:
        """在当前快照中执行 ``git grep -n -E``；返回 ``路径:行号:内容`` 行列表。"""
        args = ["grep", "-n", "-I", "-E", "-e", pattern]
        if self.snapshot.kind == "index":
            args.insert(1, "--cached")
        if self.snapshot.kind == "commit":
            args.append(self.snapshot.commit or "HEAD")
        args.append("--")
        if path_glob.strip():
            args.append(f":(glob){path_glob.strip()}")
        # git grep 退出码 1 表示无匹配项，属正常情况
        out = run_git(self.root, args, ok_codes=(0, 1))
        lines = out.splitlines()
        if self.snapshot.kind == "commit":
            # git grep 指定 commit 时每行输出会带 "<sha>:" 前缀，需统一剥离
            prefix = f"{self.snapshot.commit}:"
            lines = [ln[len(prefix):] if ln.startswith(prefix) else ln for ln in lines]
        return [ln for ln in lines if not is_sensitive(ln.split(":", 1)[0])]

    def log(self, path: str, max_count: int) -> str:
        """查看指定文件截至当前快照（或 HEAD）的最近提交历史摘要。"""
        p = normalize_path(path)
        rev = self.snapshot.commit if self.snapshot.kind == "commit" else "HEAD"
        return run_git(
            self.root,
            ["log", f"-n{max_count}", "--date=short", "--format=%h %ad %an %s", rev or "HEAD", "--", p],
        )

    def show(self, rev: str, path: str = "") -> str:
        """查看指定提交的完整改动，或该提交下指定文件的内容。"""
        check_rev(rev)
        if self.confine_history and self.snapshot.kind == "commit" and self.snapshot.commit:
            self._check_in_history(rev)
        if path.strip():
            p = normalize_path(path)
            return run_git(self.root, ["show", f"{rev}:{p}"])
        return run_git(self.root, ["show", "--stat", "--patch", "--format=fuller", "--end-of-options", rev])

    def _check_in_history(self, rev: str) -> None:
        """校验 ``rev`` 是否为当前快照提交本身或其祖先提交，否则抛出 ``AccessDenied``。"""
        snap = self.snapshot.commit or ""
        refused = AccessDenied(f"只能查看本次审查的提交 {snap[:10]} 及其之前的提交：{rev!r} 不在其中")
        if ":" in rev:  # 禁止 "rev:path" 写法，防止绕过对 rev 的提交历史检查
            raise refused
        try:
            sha = run_git(self.root, ["rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}"]).strip()
        except GitError as exc:
            raise refused from exc
        # 当且仅当 A 是 B 的祖先时，merge-base A B 才等于 A（退出码 1 表示无共同祖先）
        if run_git(self.root, ["merge-base", sha, snap], ok_codes=(0, 1)).strip() != sha:
            raise refused

    def blame(self, path: str, start_line: int, end_line: int) -> str:
        """查看文件指定行范围在当前快照下的 ``git blame`` 记录。"""
        p = normalize_path(path)
        args = ["blame", "--date=short", "-L", f"{start_line},{end_line}"]
        if self.snapshot.kind == "commit":
            args.append(self.snapshot.commit or "HEAD")
        args += ["--", p]
        return run_git(self.root, args)


def _glob_match(path: str, pattern: str) -> bool:
    """路径 glob 匹配：支持 ``**/`` 匹配零层目录，不含斜杠的裸文件名模式可匹配任意深度。"""
    if "/" not in pattern:
        return fnmatch.fnmatch(PurePosixPath(path).name, pattern) or fnmatch.fnmatch(path, pattern)
    if fnmatch.fnmatch(path, pattern):
        return True
    return "**/" in pattern and fnmatch.fnmatch(path, pattern.replace("**/", ""))
