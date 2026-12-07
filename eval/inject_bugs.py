"""Build the injected-bug dataset: plant known defects in business logic and keep the ones tests catch.

Design doc, "Eval 方案", 植入 bug::

    uv run python -m eval.inject_bugs --repo /home/shaopeng/smash_mate

1. Workspace: a clone of the repository at ``eval/workspace/<name>``, with ``node_modules``
   symlinked from the source checkout. Tests run and commits are made only there; the source
   checkout is never written to.
2. Mutants: the lines of ``server/modules/*/service.ts`` and ``repository.ts`` at HEAD, with the
   five operators of the design doc (see OPERATORS).
3. Transplant check: ``git blame`` finds the commit L that wrote the mutated lines. A mutant is
   usable only if L wrote all of them with the same text, L has one parent, L's diff of the file is
   at most ``--max-diff-lines`` (review's limit), and L is not already a sample commit in history.json or clean.json
   (an injected copy of a held-out commit would leak it into training). At most PER_BASE samples
   come from one L, each with its own single change.
4. Verify on HEAD: with the mutant applied, ``tsc --noEmit`` must report no new error (a type
   checker would find it) and at least one of the module's tests that pass on HEAD must fail.
   Outcomes are cached per HEAD next to the workspace (``<workspace>.outcomes.json``), so a rerun
   only tests mutants it has not tried. Candidates marked ``"keep": false`` are skipped on a rerun,
   and others take their place.
5. Sample: a commit L' = L with the same change (same parent, message, author and dates), kept under
   ``refs/eval/injected/<id>`` in the workspace and reviewed there as
   ``review --commit L' --paths <file>``. The inputs are recorded, so ``--restore`` makes the same
   commit, with the same sha, in a fresh workspace.

Writes ``eval/data/candidates/injected.json``. Mark ``"keep": true`` there, then run
``python -m eval.build_dataset --repo <repo> --finalize`` to write ``eval/data/injected.jsonl``.

Limitation: the bug is verified on HEAD but reviewed in L. The mutated lines are the same in
both; the code around them may have changed since L.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

from review_agent.repo import GitError, repo_root

from .build_dataset import (
    DATA_DIR,
    EXIT_ERROR,
    EXIT_OK,
    MAX_DIFF_LINES,
    PROJECT_ROOT,
    SPLIT_SEED,
    DataError,
    load_candidates,
    parse_blame,
    review_diff,
    write_candidates,
)

WORKSPACE_DIR = PROJECT_ROOT / "eval" / "workspace"
TARGET_GLOBS = ("server/modules/*/service.ts", "server/modules/*/repository.ts")
# the database smash_mate's own test scripts use (scripts/test-db.sh); the tests reset it
TEST_DATABASE_URL = "postgresql://smashmate:smashmate_test@localhost:5433/smashmate_test?schema=public"
TEST_JWT_SECRET = "eval-test-secret"  # the server refuses to load without one; the tests sign with whatever is set
TEST_TIMEOUT_SECONDS = 600
PER_OPERATOR = 4
MAX_ATTEMPTS = 30
PER_FILE = 2  # effective mutants of one operator per file, so that one big file does not take every slot
PER_BASE = 2  # samples copied from one commit; finalize puts them in the same split
REF_PREFIX = "refs/eval/injected/"

Log = Callable[[str], None]

# -- mutants --------------------------------------------------------------------------------------

OPERATORS = {
    "off_by_one": "off-by-one：比较运算符多/少了等号，或者多/少了 ±1",
    "negate_condition": "条件取反：=== 与 !==、&& 与 || 互换，或去掉 if 里的 !",
    "missing_null_check": "漏掉 null 检查：删掉一个 if (!x) / x == null 时 throw 或 return 的分支",
    "unused_result": "返回值未使用：await 拿到新结果后，后面仍读另一个对象的同名字段",
    "wrong_default": "错误的默认值：?? 或 || 后面的默认值写错",
}


@dataclass
class Mutant:
    operator: str
    file: str
    start: int  # first replaced line at HEAD, 1-based
    original: list[str]  # the replaced lines, without newlines
    replacement: list[str]  # what replaces them; [] deletes them

    @property
    def end(self) -> int:
        return self.start + len(self.original) - 1

    @property
    def id(self) -> str:
        key = "\n".join([self.operator, self.file, str(self.start), *self.original, "=>", *self.replacement])
        return hashlib.sha1(key.encode()).hexdigest()[:8]


_COMMENT = re.compile(r"^\s*(//|/\*|\*)")
_MESSAGE_LINE = re.compile(r"logger\.|console\.|AppError\(|message:")
_CONDITION_CONTEXT = re.compile(r"\bif\s*\(|\bwhile\s*\(|\.(filter|some|every|find|findIndex)\(|\s\?\s|\breturn\b")
_COMPARE = re.compile(r"(?<=\s)(<=|>=|<|>)(?=\s)")
_PLUS_MINUS_ONE = re.compile(r"\s[-+]\s1(?![\d.])")
_EQUALITY = re.compile(r"(?<=\s)(===|!==)(?=\s)")
_LOGICAL = re.compile(r"(?<=\s)(&&|\|\|)(?=\s)")
_IF_NOT = re.compile(r"\bif\s*\(!(?!=)")
# ``if (!x)``, ``if (!a.b || ...)``, ``if (x == null)``: the value is missing. Not ``!list.includes(v)``,
# and not ``if (x !== undefined) { validate x }``, which checks a value that is there.
_NULL_TEST = re.compile(r"\bif\s*\(\s*![\w$.?]+\s*(\)|\|\||&&)|\bif\s*\(.*(?<!!)===?\s*(null|undefined)\b")
_GUARD_ONE_LINE = re.compile(r"^\s*if\s*\(.+\)\s*(throw|return)\b.*;\s*$")
_GUARD_OPEN = re.compile(r"^(\s*)if\s*\(.*\)\s*\{\s*$")
_DEFAULT = re.compile(r"(\?\?|\|\|)\s*(\d+|true|false)\b")
_CONST_AWAIT = re.compile(r"^\s*const\s+([A-Za-z_]\w*)\s*(?::[^=]+)?=\s*await\b")
_MEMBER = re.compile(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b(?!\s*\()")  # a field read, not a method call
_NOT_A_VALUE = {"this", "prisma", "tx", "logger", "req", "res", "z", "Math", "Date", "JSON", "Object", "Array",
                "Promise", "config", "console", "Number", "String", "Boolean"}

_SWAP_COMPARE = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}
_SWAP_EQUALITY = {"===": "!==", "!==": "==="}
_SWAP_LOGICAL = {"&&": "||", "||": "&&"}


def _in_quotes(line: str, pos: int) -> bool:
    """True if ``pos`` is inside a '...' or "..." string. Template literals count as code: they hold SQL."""
    before = re.sub(r"\\.", "", line[:pos])
    return before.count("'") % 2 == 1 or before.count('"') % 2 == 1


def _replace_at(line: str, start: int, end: int, new: str) -> str:
    return line[:start] + new + line[end:]


def _drop_parens(line: str, pos: int) -> str:
    """After ``(page - 1)`` lost its `` - 1`` at ``pos``, write ``page`` rather than ``(page)``, which
    would show where the change was. Parentheses of a call, as in ``list(page)``, stay."""
    if line[pos:pos + 1] != ")":
        return line
    opening = line.rfind("(", 0, pos)
    simple = re.fullmatch(r"[\w$.]+", line[opening + 1:pos])
    if opening < 0 or not simple or re.match(r"[\w$]", line[opening - 1:opening]):  # not a call
        return line
    return line[:opening] + line[opening + 1:pos] + line[pos + 1:]


def _plain(line: str) -> bool:
    return not _COMMENT.match(line) and not _MESSAGE_LINE.search(line)


def _single(op: str, file: str, n: int, line: str, new: str) -> Mutant:
    return Mutant(op, file, n, [line], [new])


def off_by_one(file: str, lines: list[str]) -> Iterator[Mutant]:
    for n, line in enumerate(lines, 1):
        if not _plain(line):
            continue
        for m in _COMPARE.finditer(line):
            if not _in_quotes(line, m.start()):
                new = _replace_at(line, m.start(), m.end(), _SWAP_COMPARE[m.group(1)])
                yield _single("off_by_one", file, n, line, new)
        for m in _PLUS_MINUS_ONE.finditer(line):
            if not _in_quotes(line, m.start()):
                new = _drop_parens(_replace_at(line, m.start(), m.end(), ""), m.start())
                yield _single("off_by_one", file, n, line, new)


def negate_condition(file: str, lines: list[str]) -> Iterator[Mutant]:
    for n, line in enumerate(lines, 1):
        if not _plain(line) or not _CONDITION_CONTEXT.search(line):
            continue
        for pattern, swap in ((_EQUALITY, _SWAP_EQUALITY), (_LOGICAL, _SWAP_LOGICAL)):
            for m in pattern.finditer(line):
                if not _in_quotes(line, m.start()):
                    yield _single("negate_condition", file, n, line,
                                  _replace_at(line, m.start(), m.end(), swap[m.group(1)]))
        m = _IF_NOT.search(line)
        if m:
            yield _single("negate_condition", file, n, line, _replace_at(line, m.end() - 1, m.end(), ""))


def missing_null_check(file: str, lines: list[str]) -> Iterator[Mutant]:
    """Delete ``if (!x) throw/return ...;`` or a short ``if (x == null) { ... return }`` block."""
    for i, line in enumerate(lines):
        if _COMMENT.match(line) or re.match(r"^\s*}\s*else", line) or not _NULL_TEST.search(line):
            continue
        if _GUARD_ONE_LINE.match(line):
            yield Mutant("missing_null_check", file, i + 1, [line], [])
            continue
        m = _GUARD_OPEN.match(line)
        if not m:
            continue
        indent = m.group(1)
        for j in range(i + 1, min(i + 7, len(lines))):
            if lines[j].startswith(f"{indent}}}"):  # the block's closing brace, maybe "} else {"
                body = lines[i + 1:j]
                follows_else = j + 1 < len(lines) and re.match(r"^\s*else\b", lines[j + 1])
                guard = lines[j] == f"{indent}}}" and not follows_else
                if guard and any(re.search(r"\b(throw|return)\b", b) for b in body):
                    yield Mutant("missing_null_check", file, i + 1, lines[i:j + 1], [])
                break


def _method_bounds(lines: list[str], i: int) -> tuple[int, int]:
    """The body around line index ``i``, for code formatted with 2-space indents: from after the
    nearest line above indented at most 2 (a method or function header) to before the next one."""

    def edge(n: int) -> bool:
        text = lines[n]
        return bool(text.strip()) and len(text) - len(text.lstrip()) <= 2

    start = i
    while start > 0 and not edge(start - 1):
        start -= 1
    end = i + 1
    while end < len(lines) and not edge(end):
        end += 1
    return start, end


def unused_result(file: str, lines: list[str]) -> Iterator[Mutant]:
    """``const r = await f(); ... r.x`` becomes ``... o.x``, where ``o.x`` was read earlier in the same method."""
    for i, line in enumerate(lines):
        m = _CONST_AWAIT.match(line)
        if not m:
            continue
        result = m.group(1)
        first, last = _method_bounds(lines, i)
        seen_before: dict[str, set[str]] = defaultdict(set)  # field -> objects it was read from before the call
        for b in lines[first:i]:
            for mm in _MEMBER.finditer(b):
                seen_before[mm.group(2)].add(mm.group(1))
        for j in range(i + 1, last):
            later = lines[j]
            if re.match(rf"^\s*(const|let)\s+{result}\b", later):
                break  # shadowed
            if not _plain(later):
                continue
            for mm in re.finditer(rf"\b{result}\.([A-Za-z_]\w*)\b(?!\s*\()", later):
                others = sorted(o for o in seen_before.get(mm.group(1), ()) if o != result and o not in _NOT_A_VALUE)
                if others and not _in_quotes(later, mm.start()):
                    new = _replace_at(later, mm.start(), mm.start() + len(result), others[0])
                    yield _single("unused_result", file, j + 1, later, new)


def _changed_default(value: str) -> str:
    if value in ("true", "false"):
        return "false" if value == "true" else "true"
    n = int(value)
    return "1" if n == 0 else "0" if n == 1 else str(n // 2)


def wrong_default(file: str, lines: list[str]) -> Iterator[Mutant]:
    for n, line in enumerate(lines, 1):
        if not _plain(line):
            continue
        for m in _DEFAULT.finditer(line):
            if not _in_quotes(line, m.start()):
                yield _single("wrong_default", file, n, line,
                              _replace_at(line, m.start(2), m.end(2), _changed_default(m.group(2))))


GENERATORS: dict[str, Callable[[str, list[str]], Iterator[Mutant]]] = {
    "off_by_one": off_by_one,
    "negate_condition": negate_condition,
    "missing_null_check": missing_null_check,
    "unused_result": unused_result,
    "wrong_default": wrong_default,
}


def generate(file: str, text: str, operators: list[str]) -> list[Mutant]:
    lines = text.splitlines()
    out: list[Mutant] = []
    for op in operators:
        out.extend(m for m in GENERATORS[op](file, lines) if m.replacement != m.original)
    return out


def apply(text: str, start: int, original: list[str], replacement: list[str]) -> str:
    """Replace ``original``, which must sit at line ``start``, with ``replacement``; keeps line endings."""
    lines = text.splitlines(keepends=True)
    got = [ln.rstrip("\r\n") for ln in lines[start - 1:start - 1 + len(original)]]
    if got != original:
        raise ValueError(f"第 {start} 行应为 {original!r}，实际是 {got!r}")
    ending = "\r\n" if lines and lines[start - 1].endswith("\r\n") else "\n"
    return "".join(lines[:start - 1] + [r + ending for r in replacement] + lines[start - 1 + len(original):])


# -- git ------------------------------------------------------------------------------------------


def _git(root: Path, args: list[str], *, input: str | None = None, env: dict[str, str] | None = None) -> str:
    """git with stdin and extra environment, which review_agent.repo.run_git does not take."""
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", "-C", str(root), *args],
        input=input,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, **(env or {})},
        timeout=120,
    )
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip() or f"git {args[0]} 失败")
    return proc.stdout


def ensure_workspace(source: Path, workdir: Path, log: Log) -> str:
    """Clone ``source`` into ``workdir`` once, link node_modules, undo changes left by an interrupted run.
    Returns the workspace HEAD."""
    if not (workdir / ".git").exists():
        workdir.parent.mkdir(parents=True, exist_ok=True)
        log(f"克隆 {source} 到 {workdir}…")
        _git(workdir.parent, ["clone", "--quiet", str(source), str(workdir)])
    modules = workdir / "node_modules"
    if not modules.exists():
        if not (source / "node_modules").is_dir():
            raise DataError(f"{source} 里没有 node_modules，先在那里运行 npm ci")
        modules.symlink_to(source / "node_modules")
    dirty = [ln[3:] for ln in _git(workdir, ["status", "--porcelain", "--untracked-files=no"]).splitlines()]
    if dirty:
        log(f"恢复上次中断时改动的文件：{', '.join(dirty)}")
        _git(workdir, ["checkout", "--", *dirty])
    return _git(workdir, ["rev-parse", "HEAD"]).strip()


def target_files(workdir: Path) -> list[str]:
    return sorted(p for p in _git(workdir, ["ls-files", "--", *TARGET_GLOBS]).splitlines() if p)


def tests_for(workdir: Path, path: str) -> list[str]:
    """The test directories of the module ``path`` belongs to, plus the cross-module path tests."""
    module = PurePosixPath(path).parts[2]
    dirs = [f"tests/{kind}/{module}" for kind in ("contracts", "integration", "unit")] + ["tests/integration/paths"]
    return [d for d in dirs if (workdir / d).is_dir()]


# -- checks ---------------------------------------------------------------------------------------

_TSC_POSITION = re.compile(r"\(\d+,\d+\)")


def type_errors(workdir: Path) -> Counter[str]:
    """``tsc --noEmit`` errors for the server, without positions so that they survive line shifts."""
    proc = subprocess.run(
        ["npx", "tsc", "--noEmit", "-p", "server/tsconfig.json"],
        cwd=workdir, capture_output=True, text=True, timeout=TEST_TIMEOUT_SECONDS,
    )
    return Counter(_TSC_POSITION.sub("", ln) for ln in proc.stdout.splitlines() if "error TS" in ln)


def run_tests(workdir: Path, paths: list[str], database_url: str) -> dict[str, str]:
    """Run the server tests under ``paths``. Maps "file > test name" to its status, and
    "file (加载失败)" to the status of a file that reported no tests."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.json"
        env = {**os.environ, "DATABASE_URL": database_url, "JWT_SECRET": TEST_JWT_SECRET}
        subprocess.run(
            ["npx", "vitest", "run", "--project", "server", "--reporter=json", f"--outputFile={out}", *paths],
            cwd=workdir, env=env, capture_output=True, text=True, timeout=TEST_TIMEOUT_SECONDS,
        )
        if not out.exists():
            raise RuntimeError("vitest 没有生成报告")
        report = json.loads(out.read_text(encoding="utf-8"))
    results: dict[str, str] = {}
    for f in report.get("testResults", []):
        rel = os.path.relpath(f["name"], workdir)
        if not f.get("assertionResults"):
            results[f"{rel} (加载失败)"] = "passed" if f.get("status") == "passed" else "failed"
        for a in f.get("assertionResults", []):
            results[f"{rel} > {a['fullName']}"] = a["status"]
    return results


# -- transplant -----------------------------------------------------------------------------------


@dataclass
class Transplant:
    base: str  # the commit L that wrote the mutated lines
    file: str  # the file's path in L
    line: int  # where the mutated lines start in L
    diff_lines: int


def find_transplant(
    workdir: Path, head: str, mutant: Mutant, max_diff_lines: int, blocked: set[str]
) -> tuple[Transplant | None, str]:
    """The commit that wrote the mutated lines, if the same change can be made there; else (None, reason)."""
    blamed = parse_blame(
        _git(workdir, ["blame", "--line-porcelain", "-L", f"{mutant.start},{mutant.end}", head, "--", mutant.file])
    )
    lines = [blamed.get(n) for n in range(mutant.start, mutant.end + 1)]
    if any(b is None for b in lines):
        return None, "blame 结果不完整"
    shas = {b.sha for b in lines if b}
    if len(shas) != 1:
        return None, "这几行来自不同的提交"
    base = shas.pop()
    if base in blocked:
        return None, "这个提交已经用满，或是历史修复/干净改动的样本"
    file, start = lines[0].filename, lines[0].orig_line  # type: ignore[union-attr]
    if [b.orig_line for b in lines if b] != list(range(start, start + len(lines))):
        return None, "这几行在引入提交里不连续"
    if len(_git(workdir, ["rev-list", "--parents", "-n1", base]).split()) != 2:
        return None, "引入提交是 merge 或根提交"
    text = _git(workdir, ["show", f"{base}:{file}"]).splitlines()
    if text[start - 1:start - 1 + len(mutant.original)] != mutant.original:
        return None, "引入提交里这几行的文本不同"
    files, n_lines = review_diff(workdir, base, [file])
    if n_lines > max_diff_lines:
        return None, f"引入提交改这个文件 {n_lines} 行，超过 {max_diff_lines}"
    added = next((f.added_lines for f in files if f.path == file), set())
    if not all(n in added for n in range(start, start + len(mutant.original))):
        return None, "这几行不是引入提交新增的"
    return Transplant(base, file, start, n_lines), ""


def make_commit(workdir: Path, base: str, file: str, line: int, original: list[str], replacement: list[str],
                ref: str) -> tuple[str, str]:
    """Commit ``base`` again with the change: same parent, tree otherwise, message, author and dates.
    The same inputs give the same sha. Points ``ref`` at it; returns (sha, the changed file's text)."""
    content = apply(_git(workdir, ["show", f"{base}:{file}"]), line, original, replacement)
    blob = _git(workdir, ["hash-object", "-w", "--stdin"], input=content).strip()
    mode = _git(workdir, ["ls-tree", base, "--", file]).split()[0]
    with tempfile.TemporaryDirectory() as tmp:
        index = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git(workdir, ["read-tree", base], env=index)
        _git(workdir, ["update-index", "--cacheinfo", f"{mode},{blob},{file}"], env=index)
        tree = _git(workdir, ["write-tree"], env=index).strip()
    fmt = "%an%x00%ae%x00%aI%x00%cn%x00%ce%x00%cI"
    an, ae, ad, cn, ce, cd = _git(workdir, ["log", "-1", f"--format={fmt}", base]).rstrip("\n").split("\x00")
    message = _git(workdir, ["cat-file", "commit", base]).split("\n\n", 1)[1]  # exactly; %B adds a newline
    env = {"GIT_AUTHOR_NAME": an, "GIT_AUTHOR_EMAIL": ae, "GIT_AUTHOR_DATE": ad,
           "GIT_COMMITTER_NAME": cn, "GIT_COMMITTER_EMAIL": ce, "GIT_COMMITTER_DATE": cd}
    sha = _git(workdir, ["commit-tree", tree, "-p", f"{base}^", "-F", "-"], input=message, env=env).strip()
    _git(workdir, ["update-ref", ref, sha])
    return sha, content


# -- the run --------------------------------------------------------------------------------------

DESCRIPTIONS = {
    "off_by_one": "off-by-one：`{new}` 应为 `{old}`，边界值上的结果不对。",
    "negate_condition": "条件取反：`{new}` 应为 `{old}`，判断结果与预期相反。",
    "missing_null_check": "漏掉 null 检查：这里原本有 `{old}`，删掉后值为空或不存在时代码继续往下执行。",
    "unused_result": "返回值未使用：`{new}` 应为 `{old}`，没用上前面 await 调用的返回值，读到的是另一个对象里的旧数据。",
    "wrong_default": "错误的默认值：`{new}` 应为 `{old}`，调用方不传这个值时行为出错。",
}


@dataclass
class Outcome:
    status: str  # killed / survived / type_error / error
    detail: str = ""
    failed_tests: list[str] = field(default_factory=list)
    tests_run: int = 0


def try_mutant(
    workdir: Path,
    mutant: Mutant,
    *,
    baseline: dict[str, str],
    baseline_types: Counter[str],
    check_types: Callable[[Path], Counter[str]],
    run: Callable[[Path, list[str]], dict[str, str]],
) -> Outcome:
    """Apply the mutant at HEAD in the workspace, type-check and test, then restore the file."""
    path = workdir / mutant.file
    original = path.read_text(encoding="utf-8")
    try:
        path.write_text(apply(original, mutant.start, mutant.original, mutant.replacement), encoding="utf-8")
        new_errors = check_types(workdir) - baseline_types
        if new_errors:
            return Outcome("type_error", next(iter(new_errors)).strip()[:200])
        results = run(workdir, tests_for(workdir, mutant.file))
    except (subprocess.TimeoutExpired, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        return Outcome("error", str(exc)[:200])
    finally:
        path.write_text(original, encoding="utf-8")
    if any(k.endswith("(加载失败)") and v != "passed" for k, v in results.items()):
        return Outcome("error", "有测试文件加载失败", tests_run=len(results))
    failed = sorted(k for k, v in results.items() if v != "passed" and baseline.get(k) == "passed")
    return Outcome("killed" if failed else "survived", failed_tests=failed, tests_run=len(results))


def ordered(mutants: list[Mutant], operators: list[str], seed: int) -> dict[str, list[Mutant]]:
    """Each operator's mutants in an order fixed by the seed, taking files in turn."""
    out: dict[str, list[Mutant]] = {}
    rng = random.Random(f"{seed}:inject")
    for op in operators:
        ms = sorted((m for m in mutants if m.operator == op), key=lambda m: (m.file, m.start, m.id))
        rng.shuffle(ms)
        by_file: dict[str, list[Mutant]] = defaultdict(list)
        for m in ms:
            by_file[m.file].append(m)
        queue: list[Mutant] = []
        while any(by_file.values()):
            for f in list(by_file):
                if by_file[f]:
                    queue.append(by_file[f].pop(0))
        out[op] = queue
    return out


def candidate(mutant: Mutant, t: Transplant, outcome: Outcome, sha: str, content: str, head: str,
              workdir: Path) -> dict[str, Any]:
    old = " ".join(s.strip() for s in mutant.original)
    new = " ".join(s.strip() for s in mutant.replacement)
    description = DESCRIPTIONS[mutant.operator].format(old=old, new=new)
    lines = content.splitlines()
    if mutant.replacement:
        start, end = t.line, t.line + len(mutant.replacement) - 1
    else:  # deleted: the lines on both sides of the gap
        start, end = max(1, t.line - 1), min(len(lines), t.line)
    day, subject = _git(workdir, ["log", "-1", "--date=short", "--format=%ad%x00%s", t.base]).strip().split("\x00", 1)
    try:
        repo = str(workdir.relative_to(PROJECT_ROOT))
    except ValueError:
        repo = str(workdir)
    return {
        "id": f"inject-{mutant.id}",
        "keep": None,
        "note": "",
        "operator": mutant.operator,
        "repo": repo,
        "commit": {"sha": sha, "ref": REF_PREFIX + mutant.id, "base": t.base, "date": day, "subject": subject},
        "paths": [t.file],
        "diff_lines": t.diff_lines,
        "bugs": [{
            "category": "logic",
            "description": description,
            "locations": [{"file": t.file, "start_line": start, "end_line": end,
                           "code": [f"{n}: {lines[n - 1]}" for n in range(start, end + 1)]}],
        }],
        "change": {"file": t.file, "base_line": t.line, "head_line": mutant.start,
                   "original": mutant.original, "replacement": mutant.replacement},
        "verified": {"head": head, "tests_run": outcome.tests_run, "tests_failed": len(outcome.failed_tests),
                     "failed_examples": outcome.failed_tests[:5]},
    }


def used_commits(data_dir: Path) -> set[str]:
    """Commits that history.json or clean.json may turn into samples (all but the rejected ones)."""
    out: set[str] = set()
    for name, key in (("history", "origin"), ("clean", "commit")):
        path = data_dir / "candidates" / f"{name}.json"
        if not path.exists():
            continue
        for c in load_candidates(path):
            if isinstance(c, dict) and c.get("keep") is not False and c.get("screen") != "excluded":
                sha = (c.get(key) or {}).get("sha")
                if isinstance(sha, str):
                    out.add(sha)
    return out


def inject(
    workdir: Path,
    head: str,
    *,
    operators: list[str],
    per_operator: int,
    max_attempts: int,
    max_diff_lines: int,
    seed: int,
    blocked: set[str],
    used: Counter[str],
    rejected: set[str],
    cache: dict[str, Any],
    check_types: Callable[[Path], Counter[str]],
    run: Callable[[Path, list[str]], dict[str, str]],
    log: Log,
) -> tuple[list[dict[str, Any]], Counter[tuple[str, str]]]:
    """Try mutants until each operator has ``per_operator`` that tests catch. ``blocked`` commits are
    never used; ``used`` counts samples already copied from a commit; ``rejected`` holds mutant ids
    a person turned down; ``cache`` (see load_cache) is read and filled in."""
    files = target_files(workdir)
    mutants: list[Mutant] = []
    for f in files:
        mutants += generate(f, (workdir / f).read_text(encoding="utf-8"), operators)
    counts = Counter(m.operator for m in mutants)
    log(f"{len(files)} 个文件，变体数：" + "，".join(f"{op} {counts[op]}" for op in operators))

    if "baseline" in cache:
        baseline, baseline_types = cache["baseline"], Counter(cache["baseline_types"])
    else:
        log("基线：类型检查，以及这些模块的全部测试…")
        baseline_types = check_types(workdir)
        baseline = run(workdir, sorted({d for f in files for d in tests_for(workdir, f)}))
        cache.update(baseline=baseline, baseline_types=dict(baseline_types))
    passing = sum(1 for v in baseline.values() if v == "passed")
    log(f"基线：{passing}/{len(baseline)} 个测试通过，{sum(baseline_types.values())} 个类型错误")

    used = Counter(used)
    stats: Counter[tuple[str, str]] = Counter()
    found: list[dict[str, Any]] = []
    for op, queue in ordered(mutants, operators, seed).items():
        killed = attempts = 0
        per_file: Counter[str] = Counter()
        for m in queue:
            if killed >= per_operator or attempts >= max_attempts:
                break
            if m.id in rejected:
                stats[(op, "rejected")] += 1
                continue
            if per_file[m.file] >= PER_FILE:
                continue
            full = blocked | {b for b, n in used.items() if n >= PER_BASE}
            transplant, _ = find_transplant(workdir, head, m, max_diff_lines, full)
            if transplant is None:
                stats[(op, "not_transplantable")] += 1
                continue
            attempts += 1
            saved = cache["outcomes"].get(m.id)
            if saved is not None:
                outcome = Outcome(**saved)
            else:
                outcome = try_mutant(workdir, m, baseline=baseline, baseline_types=baseline_types,
                                     check_types=check_types, run=run)
                if outcome.status != "error":
                    cache["outcomes"][m.id] = asdict(outcome)
            stats[(op, outcome.status)] += 1
            where = f"  [{op}，第 {attempts} 次{'，缓存' if saved else ''}] {m.file}:{m.start}"
            if outcome.status != "killed":
                log(f"{where} → {outcome.status} {outcome.detail}".rstrip())
                continue
            killed += 1
            per_file[m.file] += 1
            used[transplant.base] += 1
            sha, content = make_commit(workdir, transplant.base, transplant.file, transplant.line,
                                       m.original, m.replacement, REF_PREFIX + m.id)
            found.append(candidate(m, transplant, outcome, sha, content, head, workdir))
            log(f"{where} → 生效 {killed}/{per_operator}（{len(outcome.failed_tests)} 个测试失败），"
                f"放进 {transplant.base[:7]}")
    return found, stats


def prune_refs(workdir: Path, candidates: list[dict[str, Any]]) -> int:
    """Delete refs/eval/injected/* that no candidate names (left by earlier runs). Returns how many."""
    wanted = {c.get("commit", {}).get("ref") for c in candidates}
    stale = [r for r in _git(workdir, ["for-each-ref", "--format=%(refname)", REF_PREFIX]).split() if r not in wanted]
    for ref in stale:
        _git(workdir, ["update-ref", "-d", ref])
    return len(stale)


def cache_path(workdir: Path) -> Path:
    return workdir.parent / f"{workdir.name}.outcomes.json"


def load_cache(path: Path, head: str) -> dict[str, Any]:
    """Baseline and mutant outcomes from earlier runs on the same HEAD; empty if there are none."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        doc = None
    if not isinstance(doc, dict) or doc.get("head") != head or not isinstance(doc.get("outcomes"), dict):
        return {"head": head, "outcomes": {}}
    return doc


def restore(workdir: Path, path: Path, log: Log) -> int:
    """Make the commits of injected.json again in a fresh workspace. Returns how many came out different."""
    bad = 0
    for c in load_candidates(path):
        ch, commit = c["change"], c["commit"]
        sha, _ = make_commit(workdir, commit["base"], ch["file"], ch["base_line"], ch["original"],
                             ch["replacement"], commit["ref"])
        if sha != commit["sha"]:
            bad += 1
            log(f"{c['id']}：重建出的提交 {sha[:10]} 与记录的 {commit['sha'][:10]} 不同")
    return bad


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.inject_bugs",
        description="在业务逻辑里植入已知缺陷，用测试确认生效，放进写那几行代码的提交里，生成植入 bug 候选。",
    )
    p.add_argument("--repo", required=True, help="源仓库（只读），例如 /home/shaopeng/smash_mate")
    p.add_argument("--workdir", type=Path, help=f"工作副本，默认 {WORKSPACE_DIR}/<仓库目录名>")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help=f"数据目录，默认 {DATA_DIR}")
    p.add_argument("--operators", default=",".join(OPERATORS), help="逗号分隔，默认全部：" + "、".join(OPERATORS))
    p.add_argument("--per-operator", type=int, default=PER_OPERATOR, help=f"每类要几个生效的植入，默认 {PER_OPERATOR}")
    p.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS, help=f"每类最多跑几次测试，默认 {MAX_ATTEMPTS}")
    p.add_argument("--max-diff-lines", type=int, default=MAX_DIFF_LINES,
                   help=f"引入提交改目标文件的行数上限，默认 {MAX_DIFF_LINES}")
    p.add_argument("--seed", type=int, default=SPLIT_SEED, help=f"挑选变体的随机种子，默认 {SPLIT_SEED}")
    p.add_argument("--database-url", default=TEST_DATABASE_URL, help="测试库，测试会清空它；默认 smash_mate 的测试库")
    p.add_argument("--restore", action="store_true", help="不跑测试，按 injected.json 在工作副本里重建样本提交")
    p.add_argument("-q", "--quiet", action="store_true", help="不输出进度")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    operators = [o.strip() for o in args.operators.split(",") if o.strip()]
    unknown = [o for o in operators if o not in OPERATORS]
    if unknown:
        print(f"错误：不认识的算子 {', '.join(unknown)}，可选 {', '.join(OPERATORS)}", file=sys.stderr)
        return EXIT_ERROR
    path = args.data_dir / "candidates" / "injected.json"
    try:
        source = repo_root(Path(args.repo))
        workdir = (args.workdir or WORKSPACE_DIR / source.name).resolve()
        head = ensure_workspace(source, workdir, log)
        if args.restore:
            bad = restore(workdir, path, log)
            print(f"已在 {workdir} 重建 {path} 里的提交" + (f"，{bad} 个与记录不同" if bad else ""))
            return EXIT_ERROR if bad else EXIT_OK
        previous = [c for c in (load_candidates(path) if path.exists() else []) if isinstance(c, dict)]
        turned_down = [c for c in previous if c.get("keep") is False and c.get("operator") in operators]
        # candidates of operators this run does not try stay as they are, and keep their commits
        others = [c for c in previous if c.get("operator") not in operators]
        used = Counter(c["commit"]["base"] for c in others)
        cache = load_cache(cache_path(workdir), head)
        try:
            found, stats = inject(
                workdir, head,
                operators=operators, per_operator=args.per_operator, max_attempts=args.max_attempts,
                max_diff_lines=args.max_diff_lines, seed=args.seed,
                blocked=used_commits(args.data_dir), used=used,
                rejected={str(c.get("id", "")).removeprefix("inject-") for c in turned_down},
                cache=cache,
                check_types=type_errors,
                run=lambda wd, paths: run_tests(wd, paths, args.database_url),
                log=log,
            )
        finally:
            cache_path(workdir).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        written = others + found + turned_down  # keep the "no" decisions
        lost = write_candidates(path, "injected", written, head)
        prune_refs(workdir, written)
    except (GitError, DataError, OSError, KeyError, ValueError, subprocess.SubprocessError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_ERROR

    print(f"植入 bug：{len(found)} 个生效（工作副本 {workdir}，HEAD {head[:10]}）")
    for op in operators:
        n = {s: stats[(op, s)] for s in ("killed", "survived", "type_error", "error", "not_transplantable", "rejected")}
        print(f"  {op:<18} 生效 {n['killed']}，测试没发现 {n['survived']}，类型检查能发现 {n['type_error']}，"
              f"出错 {n['error']}，无法放进引入提交 {n['not_transplantable']}"
              + (f"，人工排除 {n['rejected']}" if n["rejected"] else ""))
    if lost:
        print(f"注意：这些候选已有人工决定，但这次没有生成：{', '.join(lost)}")
    print(f"已写入 {path}。把要用的标成 \"keep\": true，然后运行 python -m eval.build_dataset --repo <repo> --finalize。")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
