"""Get a git diff, parse it, filter it, and render it for the model.

The rendered diff carries the new-file line number on every context and added line,
so the model can cite ``file:line`` without counting lines inside hunks itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

from .repo import GitError, Snapshot, check_rev, resolve_commit, run_git

DIFF_ARGS = ["--no-color", "--no-ext-diff", "-U3", "--find-renames"]


# -- what to review ------------------------------------------------------------------------------


@dataclass
class DiffSpec:
    kind: Literal["worktree", "staged", "range", "commit"]
    range: str | None = None  # "A...B" or "A..B"
    commit: str | None = None
    paths: list[str] = field(default_factory=list)


@dataclass
class RawDiff:
    text: str
    snapshot: Snapshot
    description: str
    commit_message: str = ""


def get_diff(root: Path, spec: DiffSpec) -> RawDiff:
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
    for sep in ("...", ".."):
        if sep in value:
            base, head = value.split(sep, 1)
            check_rev(base)
            if head:
                check_rev(head)
            return base, sep, head
    raise GitError(f"范围必须写成 A...B 或 A..B：{value!r}")


# -- parsing --------------------------------------------------------------------------------------


@dataclass
class DiffLine:
    tag: Literal[" ", "+", "-"]
    old_no: int | None
    new_no: int | None
    text: str


@dataclass
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    header: str
    lines: list[DiffLine] = field(default_factory=list)


@dataclass
class FileDiff:
    path: str  # path in the new version (the old path for a deleted file)
    old_path: str
    status: Literal["added", "deleted", "modified", "renamed"]
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def additions(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.tag == "+")

    @property
    def deletions(self) -> int:
        return sum(1 for h in self.hunks for ln in h.lines if ln.tag == "-")

    @property
    def added_lines(self) -> set[int]:
        return {ln.new_no for h in self.hunks for ln in h.lines if ln.tag == "+" and ln.new_no is not None}

    def near_change(self, line: int, slack: int = 3) -> bool:
        """True if ``line`` (new-file numbering) is within ``slack`` lines of an added or removed line."""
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
    """New-file line next to a removed line: the next line that exists in the new file."""
    seen = False
    for ln in hunk.lines:
        if ln is removed:
            seen = True
            continue
        if seen and ln.new_no is not None:
            return ln.new_no
    return hunk.new_start + max(hunk.new_count - 1, 0)


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


_UNESCAPE = {'\\"': '"', "\\\\": "\\", "\\t": "\t", "\\n": "\n"}


def _strip_prefix(path: str) -> str:
    """Drop git's a/ b/ prefix and C-style quoting (with core.quotePath=false only \\" \\\\ \\t \\n occur)."""
    path = path.rstrip("\n")
    if path.endswith("\t"):  # git appends a tab after names that contain spaces
        path = path[:-1]
    if len(path) >= 2 and path.startswith('"') and path.endswith('"'):
        path = re.sub(r'\\["\\tn]', lambda m: _UNESCAPE[m.group(0)], path[1:-1])
    if path.startswith(("a/", "b/")):
        return path[2:]
    return path


def parse_diff(text: str) -> list[FileDiff]:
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


# -- filtering ------------------------------------------------------------------------------------

_LOCKFILES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock", "Pipfile.lock",
    "Cargo.lock", "go.sum", "composer.lock", "Gemfile.lock", "bun.lockb",
}
_SKIP_DIRS = {"node_modules", "vendor", "dist", "build", ".next", "coverage", "__generated__", "generated"}
_SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".snap", ".lock", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf")


def skip_reason(f: FileDiff) -> str | None:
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


# -- secrets --------------------------------------------------------------------------------------

_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[^\n]*"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
]
_ASSIGNED_SECRET = re.compile(
    r"""(?i)\b((?:api[_-]?key|secret|token|passwd|password|access[_-]?key|private[_-]?key)\w*["']?\s*[:=]\s*["'])([^"'\s]{8,})(["'])"""
)


def redact_secrets(text: str) -> tuple[str, int]:
    count = 0
    for pat in _SECRET_PATTERNS:
        text, n = pat.subn("[REDACTED]", text)
        count += n
    text, n = _ASSIGNED_SECRET.subn(lambda m: f"{m.group(1)}[REDACTED]{m.group(3)}", text)
    return text, count + n


# -- rendering ------------------------------------------------------------------------------------

_STATUS_LABEL = {"added": "新增", "deleted": "删除", "modified": "修改", "renamed": "重命名"}


def render_for_model(files: list[FileDiff]) -> str:
    """Render files as text with new-file line numbers on the left of each line."""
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
