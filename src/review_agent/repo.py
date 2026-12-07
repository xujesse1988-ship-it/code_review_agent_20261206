"""Read-only access to a git repository at a fixed snapshot.

A review always looks at one version of the code: the working tree, the index
(``--staged``) or a commit (a range or a single commit). Every read the model makes
goes through :class:`RepoView`, which pins that version and refuses paths outside the
repository or files that look like secrets.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

GIT_TIMEOUT_SECONDS = 60

# Values that are passed to git as revisions: refuse anything that could be read as an option.
_REV_RE = re.compile(r"^[A-Za-z0-9_./^~@{}:+-]+$")

_SENSITIVE_NAMES = {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials.json", ".netrc", ".npmrc", ".pypirc"}
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".keystore", ".jks")
_ENV_ALLOWED = {".env.example", ".env.sample", ".env.template"}


class GitError(Exception):
    """A git command failed."""


class AccessDenied(Exception):
    """A path or revision the model may not read."""


def run_git(root: Path, args: list[str], *, ok_codes: tuple[int, ...] = (0,)) -> str:
    """Run git without a shell and return stdout; raise GitError on unexpected exit codes."""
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
    try:
        return Path(run_git(path, ["rev-parse", "--show-toplevel"]).strip())
    except GitError as exc:
        raise GitError(f"{path} 不是 git 仓库：{exc}") from exc


def check_rev(rev: str) -> str:
    if not rev or rev.startswith("-") or not _REV_RE.match(rev):
        raise AccessDenied(f"不合法的 revision：{rev!r}")
    return rev


def resolve_commit(root: Path, rev: str) -> str:
    check_rev(rev)
    return run_git(root, ["rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}"]).strip()


def is_sensitive(path: str) -> bool:
    name = PurePosixPath(path).name
    if name in _ENV_ALLOWED:
        return False
    if name == ".env" or name.startswith(".env."):
        return True
    if name in _SENSITIVE_NAMES or name.startswith("id_rsa"):
        return True
    return name.endswith(_SENSITIVE_SUFFIXES)


def normalize_path(path: str) -> str:
    """Turn a model-supplied path into a clean repository-relative POSIX path, or refuse it."""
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
    kind: Literal["worktree", "index", "commit"]
    commit: str | None = None  # full sha when kind == "commit"

    def describe(self) -> str:
        if self.kind == "worktree":
            return "工作区"
        if self.kind == "index":
            return "暂存区"
        return f"提交 {self.commit[:10] if self.commit else '?'}"


class RepoView:
    """Read-only view of the repository at one snapshot.

    With ``confine_history`` and a commit snapshot, ``show`` only accepts the snapshot commit
    and its ancestors. The eval needs this: it reviews old commits of a repository whose later
    history holds the fixes (and, in the injected set, the code before the injection).
    """

    def __init__(self, root: Path, snapshot: Snapshot, *, confine_history: bool = False):
        self.root = root.resolve()
        self.snapshot = snapshot
        self.confine_history = confine_history
        self._line_counts: dict[str, int | None] = {}

    # -- files ------------------------------------------------------------------------------

    def read_text(self, path: str) -> str:
        p = normalize_path(path)
        kind = self.snapshot.kind
        if kind == "worktree":
            full = (self.root / p).resolve()
            if full != self.root and self.root not in full.parents:
                raise AccessDenied(f"路径指向仓库之外：{p}")
            if not full.is_file():
                raise FileNotFoundError(f"文件不存在：{p}")
            return full.read_text(encoding="utf-8", errors="replace")
        spec = f":{p}" if kind == "index" else f"{self.snapshot.commit}:{p}"
        try:
            return run_git(self.root, ["show", spec])
        except GitError as exc:
            raise FileNotFoundError(f"文件不存在：{p}（{self.snapshot.describe()}）") from exc

    def line_count(self, path: str) -> int | None:
        """Number of lines of the file at this snapshot, or None if it cannot be read."""
        if path not in self._line_counts:
            try:
                self._line_counts[path] = len(self.read_text(path).splitlines())
            except (AccessDenied, FileNotFoundError, GitError):
                self._line_counts[path] = None
        return self._line_counts[path]

    def list_files(self, path_glob: str = "") -> list[str]:
        if self.snapshot.kind == "commit":
            out = run_git(self.root, ["ls-tree", "-r", "--name-only", self.snapshot.commit or "HEAD"])
        else:
            out = run_git(self.root, ["ls-files"])
        files = [f for f in out.splitlines() if f]
        pattern = path_glob.strip()
        if pattern:
            files = [f for f in files if _glob_match(f, pattern)]
        return files

    # -- search and history -------------------------------------------------------------------

    def grep(self, pattern: str, path_glob: str = "") -> list[str]:
        """``git grep -n -E`` at this snapshot; returns ``path:line:text`` lines."""
        args = ["grep", "-n", "-I", "-E", "-e", pattern]
        if self.snapshot.kind == "index":
            args.insert(1, "--cached")
        if self.snapshot.kind == "commit":
            args.append(self.snapshot.commit or "HEAD")
        args.append("--")
        if path_glob.strip():
            args.append(f":(glob){path_glob.strip()}")
        out = run_git(self.root, args, ok_codes=(0, 1))  # 1 = no match
        lines = out.splitlines()
        if self.snapshot.kind == "commit":
            prefix = f"{self.snapshot.commit}:"
            lines = [ln[len(prefix):] if ln.startswith(prefix) else ln for ln in lines]
        return [ln for ln in lines if not is_sensitive(ln.split(":", 1)[0])]

    def log(self, path: str, max_count: int) -> str:
        p = normalize_path(path)
        rev = self.snapshot.commit if self.snapshot.kind == "commit" else "HEAD"
        return run_git(
            self.root,
            ["log", f"-n{max_count}", "--date=short", "--format=%h %ad %an %s", rev or "HEAD", "--", p],
        )

    def show(self, rev: str, path: str = "") -> str:
        check_rev(rev)
        if self.confine_history and self.snapshot.kind == "commit" and self.snapshot.commit:
            self._check_in_history(rev)
        if path.strip():
            p = normalize_path(path)
            return run_git(self.root, ["show", f"{rev}:{p}"])
        return run_git(self.root, ["show", "--stat", "--patch", "--format=fuller", "--end-of-options", rev])

    def _check_in_history(self, rev: str) -> None:
        snap = self.snapshot.commit or ""
        refused = AccessDenied(f"只能查看本次审查的提交 {snap[:10]} 及其之前的提交：{rev!r} 不在其中")
        if ":" in rev:  # a "rev:path" spelling would skip the check on rev
            raise refused
        try:
            sha = run_git(self.root, ["rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}"]).strip()
        except GitError as exc:
            raise refused from exc
        # merge-base A B is A exactly when A is an ancestor of B (exit 1: no common ancestor)
        if run_git(self.root, ["merge-base", sha, snap], ok_codes=(0, 1)).strip() != sha:
            raise refused

    def blame(self, path: str, start_line: int, end_line: int) -> str:
        p = normalize_path(path)
        args = ["blame", "--date=short", "-L", f"{start_line},{end_line}"]
        if self.snapshot.kind == "commit":
            args.append(self.snapshot.commit or "HEAD")
        args += ["--", p]
        return run_git(self.root, args)


def _glob_match(path: str, pattern: str) -> bool:
    """Glob match where ``**/`` may match zero directories and a bare name matches at any depth."""
    if "/" not in pattern:
        return fnmatch.fnmatch(PurePosixPath(path).name, pattern) or fnmatch.fnmatch(path, pattern)
    if fnmatch.fnmatch(path, pattern):
        return True
    return "**/" in pattern and fnmatch.fnmatch(path, pattern.replace("**/", ""))
