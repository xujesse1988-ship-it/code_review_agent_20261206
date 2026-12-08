"""Build the history-fix and clean-change eval datasets from repositories' history, and finalize all three.

Design docs: docs/design.md "Eval 方案" (smash_mate, now a smoke test) and docs/eval-v2-design.md
(v2: the cleaned copies of harbor_ledger and orbit_forge). Three steps, with a person checking the
candidates in the middle:

1. Scan (the default)::

       uv run python -m eval.build_dataset --repo eval/repos/harbor_ledger eval/repos/orbit_forge \
           --data-dir eval/data/v2
       uv run python -m eval.build_dataset --repo /home/shaopeng/smash_mate      # eval/data

   Writes ``<data dir>/candidates/history.json`` and ``<data dir>/candidates/clean.json``. Each
   candidate records its ``repo`` (relative to this project when inside it). Scanning some of the
   repositories again keeps the candidates of the others. TypeScript and Python are both source.

   - history: every ``fix`` commit that changes source code. The lines it removed (and, for
     a pure insertion, the nearest real line on each side) are traced with ``git blame -w -M``
     on the fix's parent to the commits that wrote them (the SZZ method). The commit with the
     most traced lines is the *origin*: the sample reviews the origin's diff limited to the
     files the fix touched, and the traced lines in the origin are the gold locations. The
     subject is screened by keyword into likely / maybe / excluded (style, copy, layout,
     tests, tooling), and samples the reviewer could not run are excluded.
   - clean: ``feat`` / ``refactor`` commits with 1-400 changed source lines, none of which a
     later fix-like commit changed or inserted next to. Weak labels: the history is short.

2. A person sets ``"keep": true`` on the candidates to use and edits ``bugs`` where needed:
   split a fix that repairs several bugs into several entries, sharpen the description, set
   each bug's ``category`` (default ``logic``), drop locations that are not part of the bug.
   To pick another origin, replace ``origin.sha``, ``paths`` and the locations
   (``other_origins`` lists the alternatives with theirs).
   Scanning again keeps these edits for every candidate whose ``keep`` is set.

3. Finalize::

       uv run python -m eval.build_dataset --data-dir eval/data/v2 --finalize
       uv run python -m eval.build_dataset --repo /home/shaopeng/smash_mate --finalize

   Checks the kept candidates against their repository (``--repo`` only for candidates without
   a ``repo``, as in older data), merges history candidates that share an origin into one sample,
   assigns splits (1/3 test of each repository, fixed seed; history also a third of the samples
   with each number of logic bugs; a sample keeps the split it was given before) and writes
   ``history.jsonl`` and ``clean.jsonl`` into the data dir.
   If ``candidates/injected.json`` exists (made by ``python -m eval.inject_bugs``), its kept
   candidates go to ``eval/data/injected.jsonl`` the same way.

   ``candidates/manual.json`` (optional, written by hand) holds history samples for bugs that
   were never fixed, so no fix commit can be traced: each names the commit that introduced the
   bug (``origin.sha``), the ``paths`` to review, the ``bugs`` with their locations in that
   commit, and ``found_by`` (who found the bug and how; a bug the reviewer under test found
   itself does not belong here, it would inflate recall). They are checked and split like the
   traced candidates and merged into ``history.jsonl``; their bug ids are ``<origin>-m<n>``.

One sample per line::

    {"id": "history-91e889e", "dataset": "history", "split": "train",
     "commit": "<sha>", "date": "2026-04-04", "subject": "...", "diff_lines": 340,
     "paths": ["server/modules/venue/service.ts"],
     "bugs": [{"id": "d519858-1", "fix_commit": "<sha>", "category": "logic", "description": "...",
               "locations": [{"file": "...", "start_line": 171, "end_line": 172, "code": ["171: ..."]}]}]}

A sample is reviewed as ``review --commit <commit> --paths <paths...>``. Line numbers are
new-file line numbers in ``commit``, as in a Finding. ``category`` uses the Finding categories,
so recall can be counted per category (M1 reviews only ``logic``). Clean samples have ``"bugs": []``.
History and clean samples from candidates with a ``repo`` carry it too.
Bugs from ``manual.json`` carry ``"found_by"`` instead of ``"fix_commit"``; their ``code`` is
read from the commit at finalize. Injected samples add ``"repo"`` (the workspace clone that holds
the commit, relative to this project),
``"base"`` (the real commit it copies) and an ``"operator"`` on each bug, for recall per operator.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Literal, get_args

from review_agent.diff import DiffSpec, FileDiff, get_diff, parse_diff, skip_reason
from review_agent.models import Category
from review_agent.repo import AccessDenied, GitError, repo_root, resolve_commit, run_git

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "eval" / "data"
SPLIT_SEED = 20261206
TEST_FRACTION = 1 / 3
MAX_DIFF_LINES = 1_500  # review's default --max-diff-lines: a bigger sample could not run
CLEAN_MAX_LINES = 400
CLEAN_TYPES = ("feat", "refactor")
CLUSTER_GAP = 5  # traced lines at most this far apart form one location
ANCHOR_SEARCH = 3  # for a pure insertion, how far to look for a non-trivial neighbour line
ANCHOR_WEIGHT = 0.5  # an insertion's neighbours count less than removed lines when picking the origin

EXIT_OK, EXIT_ERROR = 0, 2
CATEGORIES = get_args(Category)

Log = Callable[[str], None]

# -- what counts as source code -----------------------------------------------------------------
# Tuned for smash_mate (TypeScript; tests, docs, scripts and a slide deck in top-level
# directories; Taro page configs named *.config.ts), harmless elsewhere. Python for orbit_forge.

CODE_SUFFIXES = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".py")
NON_SOURCE_TOP_DIRS = {"docs", "tests", "test", "e2e", "scripts", "examples"}
NON_SOURCE_DIRS = {"__tests__", "__mocks__", "tests", "test", "e2e", "fixtures", "config", "migrations"}
_NON_SOURCE_NAME = re.compile(
    r"\.d\.ts$|\.(test|spec|config|stories)\.[cm]?[jt]sx?$|^seed\.|^test_.*\.py$|_test\.py$|^(conftest|setup)\.py$"
)


def is_source(path: str) -> bool:
    p = PurePosixPath(path)
    if not p.name.endswith(CODE_SUFFIXES) or _NON_SOURCE_NAME.search(p.name):
        return False
    dirs = p.parts[:-1]
    if dirs and (dirs[0] in NON_SOURCE_TOP_DIRS or dirs[0].startswith("presentation")):
        return False
    return not any(d in NON_SOURCE_DIRS for d in dirs)


# Lines whose history says nothing about a bug: blank, brackets only, comments, imports.
_TRIVIAL_LINE = re.compile(
    r"""^[\s{}()\[\];,]*$|^\s*(//|/\*|\*/|\*(\s|$))|^\s*import\b|^\s*}?\s*from\s+['"]|^\s*export\s+\*"""
)
# In Python also ``# comment``, ``from x import y`` and a line that opens or closes a docstring.
# Not in TypeScript, where ``#count = 0;`` declares a private field.
_TRIVIAL_PY_LINE = re.compile(r"""^\s*#|^\s*from\s+[\w.]+\s+import\b|^\s*[rRuUbB]?(\"\"\"|\'\'\')""")


def is_trivial(text: str, path: str = "") -> bool:
    if path.endswith(".py") and _TRIVIAL_PY_LINE.search(text):
        return True
    return bool(_TRIVIAL_LINE.search(text))


# -- commits --------------------------------------------------------------------------------------

_TYPE_RE = re.compile(r"^([a-z]+)(?:\([^)]*\))?!?:")
_FIX_WORDS = re.compile(r"修复|修正|\bfix|\bbug", re.I)
_TRAILER = re.compile(r"^(Co-Authored-By|Signed-off-by|Reviewed-by):", re.I)


@dataclass
class Commit:
    sha: str
    parents: list[str]
    date: str  # author date, YYYY-MM-DD
    subject: str
    body: str
    index: int  # position in history, 0 = oldest

    @property
    def type(self) -> str:
        """Conventional-commit type: "fix", "feat", ... or "" when the subject has none."""
        m = _TYPE_RE.match(self.subject)
        return m.group(1) if m else ""

    @property
    def fix_like(self) -> bool:
        """Repairs something, by type or by wording. The lines such a commit touches count as buggy."""
        return self.type == "fix" or bool(_FIX_WORDS.search(self.subject))

    def brief(self) -> dict[str, str]:
        return {"sha": self.sha, "date": self.date, "subject": self.subject}

    def description(self) -> str:
        body = "\n".join(ln for ln in self.body.splitlines() if not _TRAILER.match(ln.strip())).strip()
        return f"{self.subject}\n\n{body}" if body else self.subject


def list_commits(root: Path, head: str) -> list[Commit]:
    """Commits reachable from ``head``, oldest first."""
    out = run_git(
        root, ["log", "--reverse", "--topo-order", "--date=short", "--format=%H%x00%P%x00%ad%x00%s%x00%b%x1e", head]
    )
    records = [r.lstrip("\n") for r in out.split("\x1e") if r.strip()]
    commits = []
    for i, rec in enumerate(records):
        sha, parents, day, subject, body = rec.split("\x00", 4)
        commits.append(Commit(sha, parents.split(), day, subject, body.strip(), i))
    return commits


def changed_paths(root: Path, sha: str) -> list[str]:
    """Files a commit changed (new paths; a root commit counts as adding everything)."""
    out = run_git(root, ["diff-tree", "--no-commit-id", "-r", "--root", "--name-only", "-M", sha])
    return [p for p in out.splitlines() if p]


def total_lines(root: Path, sha: str) -> int:
    out = run_git(root, ["diff-tree", "--no-commit-id", "-r", "--root", "--numstat", "-M", sha])
    total = 0
    for row in out.splitlines():
        added, deleted, _ = row.split("\t", 2)
        total += (int(added) if added.isdigit() else 0) + (int(deleted) if deleted.isdigit() else 0)
    return total


def review_diff(root: Path, sha: str, paths: list[str]) -> tuple[list[FileDiff], int]:
    """The files ``review --commit sha --paths ...`` would review, and their changed line count."""
    raw = get_diff(root, DiffSpec("commit", commit=sha, paths=paths))
    files = [f for f in parse_diff(raw.text) if skip_reason(f) is None]
    return files, sum(f.additions + f.deletions for f in files)


# -- blame ----------------------------------------------------------------------------------------


@dataclass
class BlameLine:
    sha: str
    orig_line: int  # line number in the commit that wrote it
    filename: str  # path in that commit
    code: str


_BLAME_HEADER = re.compile(r"^([0-9a-f]{40}) (\d+) (\d+)")


def parse_blame(text: str) -> dict[int, BlameLine]:
    """Parse ``git blame --line-porcelain``; keyed by line number in the blamed revision."""
    out: dict[int, BlameLine] = {}
    header: re.Match[str] | None = None
    info: dict[str, str] = {}
    for raw in text.split("\n"):
        if header is None:
            header = _BLAME_HEADER.match(raw)
            info = {}
            continue
        if raw.startswith("\t"):
            sha, orig_line, line = header.group(1), int(header.group(2)), int(header.group(3))
            out[line] = BlameLine(sha, orig_line, info.get("filename", ""), raw[1:])
            header = None
            continue
        key, _, value = raw.partition(" ")
        info[key] = value
    return out


def _runs(numbers: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for n in sorted(set(numbers)):
        if runs and n == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], n)
        else:
            runs.append((n, n))
    return runs


def blame(root: Path, rev: str, path: str, lines: list[int]) -> dict[int, BlameLine]:
    """Who wrote these lines of ``path`` at ``rev``, ignoring whitespace changes and moves within the file."""
    args = ["blame", "-w", "-M", "--line-porcelain"]
    for start, end in _runs(lines):
        args += ["-L", f"{start},{end}"]
    return parse_blame(run_git(root, [*args, rev, "--", path]))


# -- tracing fixes back to where the bug came from ---------------------------------------------


@dataclass
class Traced:
    origin: str  # commit that wrote the line
    file: str  # path in that commit
    line: int  # line number in that commit
    code: str
    kind: Literal["removed", "anchor"]  # removed by the fix, or next to a pure insertion


@dataclass
class FixTrace:
    fix: Commit
    files: list[str]  # source files the fix changed, by their path before the fix
    traced: list[Traced]


def insertion_anchors(lines: list[str], after: int, path: str = "") -> set[int]:
    """The nearest non-trivial old line above and below an insertion after old line ``after``."""
    found = set()
    above = range(after, max(after - ANCHOR_SEARCH, 0), -1)
    below = range(after + 1, min(after + ANCHOR_SEARCH, len(lines)) + 1)
    for side in (above, below):
        for n in side:
            if not is_trivial(lines[n - 1], path):
                found.add(n)
                break
    return found


def trace_fix(root: Path, fix: Commit) -> FixTrace:
    parent = fix.parents[0]
    text = run_git(root, ["show", "--format=", "--no-color", "--no-ext-diff", "-U0", "--find-renames", fix.sha])
    files: list[str] = []
    traced: list[Traced] = []
    for f in parse_diff(text):
        path = f.path if f.status == "added" else f.old_path
        if f.is_binary or not is_source(path):
            continue
        files.append(path)
        if f.status == "added":
            continue
        removed = {
            ln.old_no for h in f.hunks for ln in h.lines if ln.tag == "-" and ln.old_no and not is_trivial(ln.text, path)
        }
        old_lines = run_git(root, ["show", f"{parent}:{path}"]).splitlines()
        anchors: set[int] = set()
        for h in f.hunks:
            if h.old_count == 0:  # with -U0, old_start is the line the insertion follows
                anchors |= insertion_anchors(old_lines, h.old_start, path)
        kinds: dict[int, Literal["removed", "anchor"]] = {n: "anchor" for n in anchors}
        kinds.update({n: "removed" for n in removed})
        if not kinds:
            continue
        for at_parent, bl in sorted(blame(root, parent, path, list(kinds)).items()):
            traced.append(Traced(bl.sha, bl.filename, bl.orig_line, bl.code, kinds[at_parent]))
    return FixTrace(fix, files, traced)


def cluster(traced: list[Traced]) -> list[dict[str, Any]]:
    """Group traced lines into locations: same file, at most CLUSTER_GAP lines apart."""
    by_file: dict[str, dict[int, Traced]] = defaultdict(dict)
    for t in sorted(traced, key=lambda t: t.kind == "removed"):  # a removed line wins over an anchor
        by_file[t.file][t.line] = t
    locations = []
    for file in sorted(by_file):
        items = [by_file[file][n] for n in sorted(by_file[file])]
        group = [items[0]]
        for t in items[1:]:
            if t.line - group[-1].line <= CLUSTER_GAP:
                group.append(t)
            else:
                locations.append(_location(file, group))
                group = [t]
        locations.append(_location(file, group))
    return locations


def _location(file: str, group: list[Traced]) -> dict[str, Any]:
    return {
        "file": file,
        "start_line": group[0].line,
        "end_line": group[-1].line,
        "kind": "removed" if any(t.kind == "removed" for t in group) else "anchor",
        "code": [f"{t.line}: {t.code}" for t in group],
    }


def touches_added(f: FileDiff, loc: dict[str, Any]) -> bool:
    added = f.added_lines
    return any(n in added for n in range(loc["start_line"], loc["end_line"] + 1))


# -- first screen of fix commits by subject ---------------------------------------------------

_BUG_WORDS = [
    "报错", "错误", "不准确", "未使用", "返回值", "未检查", "竞态", r"\brace\b", "事务", "原子", "权限", "越权",
    "校验", r"\bnull\b", "undefined", "缺失", "遗漏", "过滤", "排除", "死循环", r"infinite loop", "缓存失效",
    r"\binvalidat", "不一致", "重复跳转", "泄[漏露]", r"\bleak", "不匹配", r"mismatch", "计数", "分页", "上限",
    "失败", "无法", "不能", "丢失", "断联", "歧义", r"disappear", r"\bprevent", "频率限制", "越界", "错位",
    r"\bwrong\b", r"\bincorrect", r"\bcrash", r"\btoken\b", r"\bsecret",
]
_NOT_BUG_WORDS = [
    "样式", "布局", r"\blayout\b", "padding", "对齐", r"\balign", "毛玻璃", r"\bheader\b", "头部", "页头", "按钮",
    r"\bbutton", r"\bFAB\b", "导航栏", "遮挡", r"\bpolish", r"\bUI\b", "显示为", "改名", "文案", r"\boverflow\b",
    r"\bback (button|navigation)", "返回导航", "返回指向", "原型", r"\bprototype", r"\be2e\b", "契约测试",
    r"contract test", "集成测试", "测试", r"\blint\b", "Prettier", "格式", r"\bTODO\b", "类型", r"\btypes\b",
    "构建", r"\bbuild\b", r"\bVite\b", r"\bHMR\b", "别名", "提取", "重复代码", "消除.*重复", "强转", "dead code",
    "反向依赖", "依赖组装", "migration",
]

SCREEN_ORDER = {"likely": 0, "maybe": 1, "excluded": 2}


def screen_subject(subject: str) -> tuple[str, list[str]]:
    """likely = a bug word and no exclusion word; excluded = only exclusion words; otherwise maybe."""
    bug = [w for w in _BUG_WORDS if re.search(w, subject, re.I)]
    not_bug = [w for w in _NOT_BUG_WORDS if re.search(w, subject, re.I)]
    reasons = [f"+{w}" for w in bug] + [f"-{w}" for w in not_bug]
    if bug and not not_bug:
        return "likely", reasons
    if not_bug and not bug:
        return "excluded", reasons
    return "maybe", reasons


# -- scan -----------------------------------------------------------------------------------------


def history_candidate(root: Path, trace: FixTrace, by_sha: dict[str, Commit], max_diff_lines: int) -> dict[str, Any]:
    fix = trace.fix
    screen, reasons = screen_subject(fix.subject)
    cand: dict[str, Any] = {
        "id": f"fix-{fix.sha[:7]}",
        "keep": None,
        "note": "",
        "screen": screen,
        "screen_reasons": reasons,
        "fix": fix.brief(),
        "origin": None,
        "paths": [],
        "diff_lines": 0,
        "bugs": [],
        "other_origins": [],
        "warnings": [],
    }
    weights: dict[str, float] = defaultdict(float)
    for t in trace.traced:
        weights[t.origin] += 1.0 if t.kind == "removed" else ANCHOR_WEIGHT
    if not weights:
        cand["screen"] = "excluded"
        cand["warnings"].append("没有可追溯的行：修复只新增了文件，或只改了空行、注释和 import")
        return cand

    # most traced lines first; on a tie, the later commit
    ranked = sorted(weights, key=lambda s: (weights[s], by_sha[s].index if s in by_sha else -1), reverse=True)
    origin = by_sha.get(ranked[0])
    if origin is None:
        cand["screen"] = "excluded"
        cand["warnings"].append(f"引入提交 {ranked[0][:10]} 不在所扫描的历史里")
        return cand
    locations = cluster([t for t in trace.traced if t.origin == origin.sha])
    paths = sorted({loc["file"] for loc in locations} | (set(trace.files) & set(changed_paths(root, origin.sha))))
    files, lines = review_diff(root, origin.sha, paths)

    cand["origin"] = {
        **origin.brief(),
        "traced_lines": weights[origin.sha],
        "total_diff_lines": total_lines(root, origin.sha),
    }
    cand["paths"] = paths
    cand["diff_lines"] = lines
    cand["bugs"] = [{"category": "logic", "description": fix.description(), "locations": locations}]
    cand["other_origins"] = [
        {
            **(by_sha[s].brief() if s in by_sha else {"sha": s}),
            "traced_lines": weights[s],
            "locations": cluster([t for t in trace.traced if t.origin == s]),
        }
        for s in ranked[1:]
    ]

    warnings = cand["warnings"]
    if len(origin.parents) > 1:
        warnings.append("引入提交是 merge 提交，review --commit 看不到它的改动")
    if not origin.parents:
        warnings.append("引入提交是仓库的第一个提交，整个仓库都算作新增")
    if lines > max_diff_lines:
        warnings.append(f"diff 有 {lines} 行，超过 review 的上限 {max_diff_lines} 行")
    if not files:
        warnings.append("限定路径后 diff 为空")
    by_path = {f.path: f for f in files}
    off = [loc for loc in locations if loc["file"] not in by_path or not touches_added(by_path[loc["file"]], loc)]
    if off:
        where = ", ".join(f"{loc['file']}:{loc['start_line']}" for loc in off)
        warnings.append(f"这些位置不在引入提交新增的行上：{where}")
    if len(origin.parents) > 1 or lines > max_diff_lines or not files:
        cand["screen"] = "excluded"
    return cand


def clean_candidates(
    root: Path,
    commits: list[Commit],
    touched: set[str],
    fixed_paths: dict[str, list[int]],
    last_date: date,
    max_lines: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    stats: Counter[str] = Counter()
    out = []
    for c in commits:
        if c.type not in CLEAN_TYPES or len(c.parents) != 1:
            continue
        stats["considered"] += 1
        if c.sha in touched:
            stats["touched"] += 1
            continue
        paths = [p for p in changed_paths(root, c.sha) if is_source(p)]
        if not paths:
            stats["no_source"] += 1
            continue
        _, lines = review_diff(root, c.sha, paths)
        if not 1 <= lines <= max_lines:
            stats["size"] += 1
            continue
        out.append(
            {
                "id": f"clean-{c.sha[:7]}",
                "keep": None,
                "note": "",
                "commit": c.brief(),
                "paths": paths,
                "diff_lines": lines,
                "days_observed": (last_date - date.fromisoformat(c.date)).days,
                # files a later fix changed, though not this commit's lines: a hint of risk
                "files_fixed_later": sorted(p for p in paths if any(i > c.index for i in fixed_paths.get(p, []))),
            }
        )
    return out, stats


HUMAN_FIELDS = {
    "history": ("keep", "note", "origin", "paths", "bugs"),
    "clean": ("keep", "note", "paths"),
    "injected": ("keep", "note", "bugs"),
}

INSTRUCTIONS = {
    "history": (
        "把要用的候选改成 \"keep\": true，不用的改成 false。一个修复改了几个 bug 时，把 bugs 拆成几条；"
        "description 写清楚缺陷是什么、什么输入会出错；删掉与缺陷无关的 locations。"
        "要换引入提交时，改 origin.sha、paths 和 locations（other_origins 里有备选及其位置）。"
        "改完运行 python -m eval.build_dataset --repo <repo> --finalize。重新扫描会保留 keep 已设置的候选上的人工修改。"
    ),
    "clean": (
        "把要用的候选改成 \"keep\": true。days_observed 是之后还有多少天的历史，越短标注越弱；"
        "files_fixed_later 是之后被修复提交改过的文件（改的不是这个提交的行）。"
        "改完运行 python -m eval.build_dataset --repo <repo> --finalize。"
    ),
    "injected": (
        "每个候选是一个植入后让测试失败的缺陷，已放进写那几行代码的提交 commit.base 的副本 commit.sha 里"
        "（在 repo 指向的工作副本中）。把要用的改成 \"keep\": true；改动若碰巧是等价的写法或只影响日志，改成 false。"
        "可以改 description。改完运行 python -m eval.build_dataset --repo <repo> --finalize。"
    ),
}


class DataError(Exception):
    """A candidate or dataset file cannot be read."""


def load_candidates(path: Path) -> list[dict[str, Any]]:
    try:
        cands = json.loads(path.read_text(encoding="utf-8"))["candidates"]
    except json.JSONDecodeError as exc:
        raise DataError(f"{path} 不是有效的 JSON（第 {exc.lineno} 行第 {exc.colno} 列）：{exc.msg}") from exc
    except (KeyError, TypeError) as exc:
        raise DataError(f"{path} 里没有 candidates 列表") from exc
    if not isinstance(cands, list):
        raise DataError(f"{path} 里的 candidates 不是列表")
    return cands


def write_candidates(
    path: Path, kind: str, candidates: list[dict[str, Any]], head: str | dict[str, str],
    scanned: set[str] | None = None,
) -> list[str]:
    """Write candidates, carrying over human edits from the existing file. Returns ids of
    decided candidates that the scan no longer produced (their decisions are lost).

    ``head`` is the scanned HEAD, or ``{repo: head}`` for the repositories a scan covered
    (``scanned``). Candidates of other repositories in the file are then kept untouched, so
    rescanning one repository leaves another's candidates and decisions alone. A candidate without
    ``repo`` (from before scans covered several repositories) counts as part of the scan.
    """
    previous = {c["id"]: c for c in load_candidates(path)} if path.exists() else {}
    others: list[dict[str, Any]] = []
    if scanned is not None:
        others = [c for c in previous.values() if isinstance(c, dict) and c.get("repo") and c["repo"] not in scanned]
        for c in others:
            previous.pop(c["id"], None)
        clash = sorted({c["id"] for c in candidates} & {c["id"] for c in others})
        if clash:
            raise DataError(f"{path.name}：这些 id 在不同仓库间重复：{', '.join(clash)}")
        if isinstance(head, dict) and path.exists():
            old_heads = json.loads(path.read_text(encoding="utf-8")).get("repo_heads") or {}
            head = {**{r: h for r, h in old_heads.items() if r not in scanned}, **head}
    for c in candidates:
        prev = previous.pop(c["id"], None)
        if prev is None:
            continue
        if prev.get("keep") is not None:
            c.update({k: prev[k] for k in HUMAN_FIELDS[kind] if k in prev})
        elif prev.get("note"):
            c["note"] = prev["note"]
    doc = {
        ("repo_heads" if isinstance(head, dict) else "repo_head"): head,
        "generated": date.today().isoformat(),
        "instructions": INSTRUCTIONS[kind],
        "candidates": candidates + others,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return [cid for cid, c in previous.items() if c.get("keep") is not None]


def repo_ref(root: Path) -> str:
    """How samples name their repository: relative to this project when inside it, else absolute."""
    try:
        return str(root.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(root.resolve())


@dataclass
class RepoScan:
    root: Path
    head: str
    n_commits: int
    n_fix: int
    history: list[dict[str, Any]]
    clean: list[dict[str, Any]]
    clean_stats: Counter[str]


def scan_repo(root: Path, rev: str, max_diff_lines: int, clean_max_lines: int, log: Log) -> RepoScan:
    head = resolve_commit(root, rev)
    commits = list_commits(root, head)
    by_sha = {c.sha: c for c in commits}
    fix_like = [c for c in commits if c.fix_like and len(c.parents) == 1]
    log(f"{root.name}：{len(commits)} 个提交；追溯 {len(fix_like)} 个修复类提交改过的行…")
    traces = [t for t in (trace_fix(root, c) for c in fix_like) if t.files]

    touched = {t.origin for tr in traces for t in tr.traced}
    fixed_paths: dict[str, list[int]] = defaultdict(list)
    for tr in traces:
        for p in tr.files:
            fixed_paths[p].append(tr.fix.index)

    fixes = [tr for tr in traces if tr.fix.type == "fix"]
    log(f"{root.name}：生成 {len(fixes)} 个历史修复候选…")
    history = [history_candidate(root, tr, by_sha, max_diff_lines) for tr in fixes]

    log(f"{root.name}：挑选干净改动候选…")
    # HEAD's author date can be older than its parents' (smash_mate's is): the history ends at the latest date
    last_date = date.fromisoformat(max(c.date for c in commits))
    clean, stats = clean_candidates(root, commits, touched, fixed_paths, last_date, clean_max_lines)
    ref = repo_ref(root)
    for c in [*history, *clean]:
        c["repo"] = ref
    n_fix = sum(1 for c in commits if c.type == "fix" and len(c.parents) == 1)
    return RepoScan(root, head, len(commits), n_fix, history, clean, stats)


def scan(roots: list[Path], rev: str, data_dir: Path, max_diff_lines: int, clean_max_lines: int, log: Log) -> int:
    scans = [scan_repo(root, rev, max_diff_lines, clean_max_lines, log) for root in roots]
    history = [c for sc in scans for c in sc.history]
    clean = [c for sc in scans for c in sc.clean]
    history.sort(key=lambda c: (SCREEN_ORDER[c["screen"]], c["fix"]["date"], c["id"]))
    for kind, cands in (("history", history), ("clean", clean)):
        dup = sorted(cid for cid, n in Counter(c["id"] for c in cands).items() if n > 1)
        if dup:
            raise DataError(f"{kind} 候选的 id 在不同仓库间重复：{', '.join(dup)}")

    cand_dir = data_dir / "candidates"
    heads = {repo_ref(sc.root): sc.head for sc in scans}
    scanned = set(heads)
    lost = write_candidates(cand_dir / "history.json", "history", history, heads, scanned)
    lost += write_candidates(cand_dir / "clean.json", "clean", clean, heads, scanned)

    for sc in scans:
        screens = Counter(c["screen"] for c in sc.history)
        prefix = f"{sc.root.name}：" if len(scans) > 1 else ""
        print(
            f"{prefix}历史修复：{sc.n_fix} 个 fix 提交中 {len(sc.history)} 个改了源码 → "
            f"likely {screens['likely']}，maybe {screens['maybe']}，excluded {screens['excluded']}"
        )
        for c in sorted(sc.history, key=lambda c: (SCREEN_ORDER[c["screen"]], c["fix"]["date"], c["id"])):
            if c["screen"] == "excluded":
                continue
            o = c["origin"]
            print(
                f"  [{c['screen']:<6}] {c['fix']['sha'][:7]} {c['fix']['subject'][:60]}\n"
                f"           ← {o['sha'][:7]} {o['subject'][:50]}（{c['diff_lines']} 行，"
                f"{sum(len(b['locations']) for b in c['bugs'])} 处）"
            )
        st = sc.clean_stats
        print(
            f"{prefix}干净改动：{len(sc.clean)} 个候选（{'/'.join(CLEAN_TYPES)} 共 {st['considered']} 个，"
            f"{st['touched']} 个的行后来被修复过，{st['no_source']} 个没改源码，"
            f"{st['size']} 个改动行数不在 1-{clean_max_lines}）"
        )
    if lost:
        print(f"注意：这些候选已有人工决定，但这次扫描没有生成它们：{', '.join(lost)}")
    print(f"已写入 {cand_dir / 'history.json'} 和 {cand_dir / 'clean.json'}")
    print("下一步：把要用的候选改成 \"keep\": true，然后加 --finalize 再运行一次。")
    return EXIT_OK


# -- finalize -------------------------------------------------------------------------------------


def shape_problems(c: Any, kind: str) -> list[str]:
    """Problems in the structure of a hand-edited candidate, so that building samples can trust it."""
    cid = c.get("id", "?") if isinstance(c, dict) else "?"
    if not isinstance(c, dict):
        return [f"{cid}：候选不是对象"]

    def sha_of(key: str) -> bool:
        return isinstance(c.get(key), dict) and isinstance(c[key].get("sha"), str) and bool(c[key]["sha"])

    problems = []
    if not isinstance(c.get("paths"), list) or not all(isinstance(p, str) for p in c["paths"]):
        problems.append(f"{cid}：paths 必须是字符串列表")
    if kind == "clean":
        if not sha_of("commit"):
            problems.append(f"{cid}：缺少 commit.sha")
        return problems
    if kind == "injected":
        if not sha_of("commit") or not isinstance(c.get("repo"), str):
            problems.append(f"{cid}：缺少 commit.sha 或 repo")
    elif kind == "manual":
        if not sha_of("origin"):
            problems.append(f"{cid}：缺少 origin.sha")
        if not isinstance(c.get("found_by"), str) or not c["found_by"].strip():
            problems.append(f"{cid}：found_by 要写明是谁、怎么发现的这个 bug")
    elif not sha_of("origin") or not sha_of("fix"):
        problems.append(f"{cid}：缺少 origin.sha 或 fix.sha")
    bugs = c.get("bugs")
    if not isinstance(bugs, list) or not all(isinstance(b, dict) for b in bugs):
        return [*problems, f"{cid}：bugs 必须是对象列表"]
    for i, bug in enumerate(bugs, 1):
        if not isinstance(bug.get("description"), str):
            problems.append(f"{cid} 的第 {i} 个 bug：description 必须是字符串")
        if bug.get("category", "logic") not in CATEGORIES:
            problems.append(f"{cid} 的第 {i} 个 bug：category 必须是 {'/'.join(CATEGORIES)} 之一")
        locs = bug.get("locations")
        if not isinstance(locs, list) or not all(
            isinstance(loc, dict)
            and isinstance(loc.get("file"), str)
            and type(loc.get("start_line")) is int
            and type(loc.get("end_line")) is int
            for loc in locs
        ):
            problems.append(f"{cid} 的第 {i} 个 bug：locations 的每项要有 file、start_line、end_line（整数）")
    return problems


def history_samples(kept: list[dict[str, Any]], manual: list[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    """One sample per origin commit: fixes of bugs the same commit introduced are merged, and so
    are hand-written bugs (``manual``) that commit introduced."""
    by_origin: dict[tuple[str | None, str], list[dict[str, Any]]] = defaultdict(list)
    for c in [*kept, *manual]:
        by_origin[(c.get("repo"), c["origin"]["sha"])].append(c)
    samples = []
    for (repo, sha), cands in by_origin.items():
        bugs = []
        for c in cands:
            for i, bug in enumerate(c["bugs"], 1):
                if "fix" in c:
                    bugs.append(_bug(bug, f"{c['fix']['sha'][:7]}-{i}", fix_commit=c["fix"]["sha"]))
                else:  # the code is read from the commit, so an edited line number cannot leave it stale
                    b = _bug(bug, f"{sha[:7]}-m{i}", found_by=c["found_by"])
                    b["locations"] = [{k: v for k, v in loc.items() if k != "code"} for loc in b["locations"]]
                    bugs.append(b)
        paths = sorted({p for c in cands for p in c["paths"]})
        samples.append(_sample("history", sha, paths, bugs, repo))
    return samples


def clean_samples(kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_sample("clean", c["commit"]["sha"], c["paths"], [], c.get("repo")) for c in kept]


def injected_samples(kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One sample per candidate. The commit lives in the workspace clone named by ``repo``."""
    samples = []
    for c in kept:
        name = c["id"].removeprefix("inject-")
        bugs = [_bug(bug, f"{name}-{i}", operator=c.get("operator", "")) for i, bug in enumerate(c["bugs"], 1)]
        s = _sample("injected", c["commit"]["sha"], c["paths"], bugs)
        s.update(repo=c["repo"], base=c["commit"].get("base", ""))
        samples.append(s)
    return samples


def _bug(bug: dict[str, Any], bug_id: str, **extra: str) -> dict[str, Any]:
    return {
        "id": bug_id,
        **extra,
        "category": bug.get("category", "logic"),
        "description": bug.get("description", ""),
        "locations": [
            {k: loc[k] for k in ("file", "start_line", "end_line", "code") if k in loc}
            for loc in bug.get("locations", [])
        ],
    }


def _sample(dataset: str, sha: str, paths: list[str], bugs: list[dict[str, Any]],
            repo: str | None = None) -> dict[str, Any]:
    s: dict[str, Any] = {
        "id": f"{dataset}-{sha[:7]}",
        "dataset": dataset,
        "split": "",
        "commit": sha,
        "date": "",
        "subject": "",
        "diff_lines": 0,
        "paths": paths,
        "bugs": bugs,
    }
    if repo:  # history and clean samples from a scan of several repositories; old ones use --repo
        s["repo"] = repo
    return s


def check_sample(root: Path, s: dict[str, Any], max_diff_lines: int) -> tuple[list[str], list[str]]:
    """Validate a sample against the repository and fill in commit details. Returns (errors, warnings)."""
    sid = s["id"]
    try:
        sha = resolve_commit(root, s["commit"])
    except (GitError, AccessDenied) as exc:
        return [f"{sid}：找不到提交 {s['commit']}（{exc}）"], []
    day, subject = run_git(root, ["log", "-1", "--date=short", "--format=%ad%x00%s", sha]).strip().split("\x00", 1)
    s.update(commit=sha, date=day, subject=subject)
    if not s["paths"]:
        return [f"{sid}：paths 为空"], []
    files, lines = review_diff(root, sha, s["paths"])
    s["diff_lines"] = lines
    errors, warnings = [], []
    if not files:
        errors.append(f"{sid}：限定 paths 后 diff 为空")
    if lines > max_diff_lines:
        errors.append(f"{sid}：diff 有 {lines} 行，超过上限 {max_diff_lines}")
    seen = {f.path for f in files} | {f.old_path for f in files}
    for p in s["paths"]:
        if p not in seen:
            warnings.append(f"{sid}：{p} 不在提交的 diff 里")
    if s["dataset"] != "clean" and not s["bugs"]:
        errors.append(f"{sid}：没有 bugs")
    by_path = {f.path: f for f in files}
    for bug in s["bugs"]:
        where = f"{sid} 的 {bug['id']}"
        if not bug["description"].strip():
            errors.append(f"{where}：description 为空")
        if not bug["locations"]:
            errors.append(f"{where}：没有 locations")
        for loc in bug["locations"]:
            f = by_path.get(loc["file"])
            if f is None:
                errors.append(f"{where}：{loc['file']} 不在 diff 里")
                continue
            if "code" not in loc:
                lines = run_git(root, ["show", f"{sha}:{loc['file']}"]).splitlines()
                if not 1 <= loc["start_line"] <= loc["end_line"] <= len(lines):
                    errors.append(f"{where}：行号范围不对 {loc['start_line']}-{loc['end_line']}（文件共 {len(lines)} 行）")
                    continue
                loc["code"] = [f"{n}: {lines[n - 1]}" for n in range(loc["start_line"], loc["end_line"] + 1)]
            if not 1 <= loc["start_line"] <= loc["end_line"]:
                errors.append(f"{where}：行号范围不对 {loc['start_line']}-{loc['end_line']}")
            elif not touches_added(f, loc):
                warnings.append(f"{where}：{loc['file']}:{loc['start_line']}-{loc['end_line']} 不在新增的行上")
    return errors, warnings


def assign_splits(
    samples: list[dict[str, Any]],
    previous: dict[str, str],
    seed: int,
    dataset: str,
    group: Callable[[dict[str, Any]], str] | None = None,
    stratum: Callable[[dict[str, Any]], int] | None = None,
) -> None:
    """1/3 test. Samples that already had a split keep it, so tuning on train never leaks into test;
    new samples fill test up to the target in an order fixed by the seed. Samples with the same
    ``group`` (injected copies of one commit) go to the same split.

    With ``stratum`` (for history: the number of logic bugs), the new samples are ordered by it and
    every third one goes to test, so that each stratum is split about 1/3 to 2/3 too, rather than by
    luck: on a few dozen samples, a plain random third can leave test with half its share of logic bugs."""
    key = group or (lambda s: s["id"])
    fixed: dict[str, str] = {}
    for s in samples:
        s["split"] = previous.get(s["id"], "") if previous.get(s["id"]) in ("train", "test") else ""
        if s["split"]:
            fixed.setdefault(key(s), s["split"])
    for s in samples:
        if not s["split"] and key(s) in fixed:
            s["split"] = fixed[key(s)]
    groups = sorted({key(s) for s in samples if not s["split"]})
    rng = random.Random(f"{seed}:{dataset}")
    rng.shuffle(groups)
    target = round(len(samples) * TEST_FRACTION)
    in_test = sum(1 for s in samples if s["split"] == "test")
    if stratum is not None:
        size = {g: sum(stratum(s) for s in samples if key(s) == g) for g in groups}
        groups.sort(key=lambda g: size[g])  # stable: the shuffled order stays within a stratum
        offset = rng.randrange(3)
        every_third = [g for i, g in enumerate(groups) if i % 3 == offset]
        groups = every_third + [g for g in groups if g not in every_third]
    for g in groups:
        members = [s for s in samples if key(s) == g]
        split = "test" if in_test < target else "train"
        for s in members:
            s["split"] = split
        in_test += len(members) if split == "test" else 0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except json.JSONDecodeError as exc:
        raise DataError(f"{path} 不是有效的 JSONL：{exc}") from exc


def finalize(root: Path | None, data_dir: Path, seed: int, max_diff_lines: int, log: Log) -> int:
    cand_dir = data_dir / "candidates"
    kept: dict[str, list[dict[str, Any]]] = {}
    undecided = 0
    errors: list[str] = []
    for name in ("history", "clean", "injected", "manual"):
        path = cand_dir / f"{name}.json"
        if not path.exists():
            if name in ("injected", "manual"):  # optional: made by python -m eval.inject_bugs / by hand
                continue
            print(f"错误：没有 {path}，先不加 --finalize 运行一次生成候选", file=sys.stderr)
            return EXIT_ERROR
        cands = [c for c in load_candidates(path) if isinstance(c, dict)]
        kept[name] = [c for c in cands if c.get("keep") is True]
        undecided += sum(1 for c in cands if c.get("keep") is None and c.get("screen", "likely") != "excluded")
        for c in kept[name]:
            errors += shape_problems(c, name)
    if errors:
        for e in errors:
            print(f"错误：{e}", file=sys.stderr)
        return EXIT_ERROR
    datasets = {
        "history": history_samples(kept["history"], kept.get("manual", [])),
        "clean": clean_samples(kept["clean"]),
    }
    if "injected" in kept:
        datasets["injected"] = injected_samples(kept["injected"])

    warnings: list[str] = []
    for name, samples in datasets.items():
        log(f"检查 {name} 的 {len(samples)} 个样本…")
        dup = sorted(sid for sid, n in Counter(s["id"] for s in samples).items() if n > 1)
        errors += [f"{name} 里有重复的样本 id {sid}（不同仓库的提交前 7 位相同）" for sid in dup]
        for s in samples:
            try:
                where = root if "repo" not in s else repo_root(PROJECT_ROOT / s["repo"])
            except GitError as exc:
                hint = "运行 python -m eval.inject_bugs --repo <repo> --restore" if name == "injected" else "检查候选里的 repo"
                errors.append(f"{s['id']}：打不开仓库 {s['repo']}（{exc}）。{hint}")
                continue
            if where is None:
                errors.append(f"{s['id']}：候选没有 repo 字段，需要用 --repo 指明仓库")
                continue
            e, w = check_sample(where, s, max_diff_lines)
            errors += e
            warnings += w
    overlap = {s["commit"] for s in datasets["history"]} & {s["commit"] for s in datasets["clean"]}
    errors += [f"提交 {sha[:10]} 同时出现在 history 和 clean 里" for sha in sorted(overlap)]
    real = {s["commit"] for s in datasets["history"] + datasets["clean"]}
    warnings += [
        f"{s['id']} 是在 {s['base'][:10]} 上植入的，而这个提交也是 history/clean 的样本，可能在 train/test 之间泄漏"
        for s in datasets.get("injected", [])
        if s["base"] in real
    ]
    for w in warnings:
        print(f"警告：{w}", file=sys.stderr)
    if errors:
        for e in errors:
            print(f"错误：{e}", file=sys.stderr)
        print(f"有 {len(errors)} 个错误，没有写入数据集。改好候选文件后重新运行。", file=sys.stderr)
        return EXIT_ERROR

    # read every old split before writing anything, so a bad file cannot leave half the datasets updated
    previous = {n: {s["id"]: s.get("split", "") for s in read_jsonl(data_dir / f"{n}.jsonl")} for n in datasets}
    for name, samples in datasets.items():
        out = data_dir / f"{name}.jsonl"
        same_commit = (lambda s: s["base"]) if name == "injected" else None
        # history: split each number of logic bugs a third to test, so test has its share of them
        logic_bugs = (lambda s: sum(b["category"] == "logic" for b in s["bugs"])) if name == "history" else None
        # a third of each repository goes to test, so that both languages are in both splits
        by_repo: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
        for s in samples:
            by_repo[s.get("repo")].append(s)
        for repo, group in by_repo.items():
            tag = name if len(by_repo) == 1 else f"{name}:{repo}"  # one repository: the seed as before
            assign_splits(group, previous[name], seed, tag, same_commit, logic_bugs)
        samples.sort(key=lambda s: (s["date"], s["id"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples), encoding="utf-8")
        splits = Counter(s["split"] for s in samples)
        n_bugs = sum(len(s["bugs"]) for s in samples)
        bugs = f"，{n_bugs} 个 bug" if name != "clean" else ""
        print(f"{out}：{len(samples)} 个样本{bugs}（train {splits['train']}，test {splits['test']}）")
    if undecided:
        print(f"还有 {undecided} 个未排除的候选没有标 keep，本次没有使用。")
    return EXIT_OK


# -- CLI ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.build_dataset",
        description="从仓库历史生成 eval 候选（历史修复、干净改动）；人工确认后加 --finalize 写成数据集。",
    )
    p.add_argument("--repo", nargs="+", type=Path,
                   help="要取样的仓库，可以给几个，例如 eval/repos/harbor_ledger eval/repos/orbit_forge；"
                        "--finalize 时只有候选里没写 repo 的旧数据需要它")
    p.add_argument("--rev", default="HEAD", help="只看这个提交及之前的历史，默认 HEAD")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"数据目录，默认 {DATA_DIR}")
    p.add_argument("--finalize", action="store_true", help="把标了 keep: true 的候选检查后写成数据集")
    p.add_argument("--seed", type=int, default=SPLIT_SEED, help=f"划分 train/test 的随机种子，默认 {SPLIT_SEED}")
    p.add_argument("--max-diff-lines", type=int, default=MAX_DIFF_LINES, help="样本 diff 行数上限，与 review 一致")
    p.add_argument("--clean-max-lines", type=int, default=CLEAN_MAX_LINES, help="干净改动的行数上限")
    p.add_argument("-q", "--quiet", action="store_true", help="不输出进度")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    try:
        roots = [repo_root(r) for r in args.repo or []]
        if args.finalize:
            if len(roots) > 1:
                raise DataError("--finalize 最多给一个 --repo（候选里写了 repo 的不需要）")
            return finalize(roots[0] if roots else None, args.data_dir, args.seed, args.max_diff_lines, log)
        if not roots:
            raise DataError("扫描需要 --repo")
        if len({r.name for r in roots}) < len(roots):
            raise DataError("几个 --repo 的目录名相同，分不清")
        return scan(roots, args.rev, args.data_dir, args.max_diff_lines, args.clean_max_lines, log)
    except (GitError, AccessDenied, DataError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_ERROR
    except OSError as exc:
        print(f"错误：读写文件失败：{exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
