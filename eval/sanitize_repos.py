"""Make the eval copy of a repository whose docs give its bugs away: the same history, with cleaned docs.

Design doc docs/eval-v2-design.md, "清理文档"::

    uv run python -m eval.sanitize_repos --repo /home/shaopeng/harbor_ledger /home/shaopeng/orbit_forge

harbor_ledger and orbit_forge wrote CLAUDE.md and docs/ in their first commit, and these files
state how to fix most of the bugs that later fix commits repair. The review pipeline puts CLAUDE.md
into the reviewer's prompt, so the eval reviews a copy in which those files are cleaned.

Inputs, kept in this project:

- ``eval/sanitize/<name>/<path>``: the cleaned file for ``<path>`` in the repository.
- ``eval/sanitize/<name>/manifest.json``: ``{"files": {"<path>": "<blob sha of the original>"}}``.

Every commit up to ``--rev`` is rewritten. Where the commit's tree holds a listed path with the
original blob, the cleaned blob takes its place. The rest of the commit object (author, committer,
dates, message) is kept byte for byte, so the same inputs always give the same shas. A tree that holds
a listed path with any other blob is an error: the repository changed the file, and that version
needs its own cleaned copy first.

Outputs:

- ``eval/repos/<name>``: a plain repository holding only the rewritten branch, checked out. It has
  no remote and no original commit or original blob of a cleaned file, so a review cannot reach them.
- ``eval/repos/<name>.json``: the source, the new head, the blobs, and each old sha with its new sha.

Running again with unchanged inputs finds the copy up to date. If the inputs changed, ``--force``
rebuilds it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from review_agent.repo import GitError, repo_root

from .build_dataset import EXIT_ERROR, EXIT_OK, PROJECT_ROOT, DataError

SANITIZE_DIR = PROJECT_ROOT / "eval" / "sanitize"
REPOS_DIR = PROJECT_ROOT / "eval" / "repos"
MANIFEST = "manifest.json"
# headers that sign the commit: a rewritten commit cannot keep a valid signature
SIGNATURE_HEADERS = (b"gpgsig", b"gpgsig-sha256", b"mergetag")

Log = Callable[[str], None]


def _git(root: Path, args: list[str], *, input: bytes | None = None, env: dict[str, str] | None = None) -> bytes:
    """git on bytes: commit objects are rewritten byte for byte."""
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", "-C", str(root), *args],
        input=input,
        capture_output=True,
        env={**os.environ, **(env or {})},
        timeout=120,
    )
    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", "replace").strip()
        raise GitError(msg or f"git {args[0]} 失败，退出码 {proc.returncode}")
    return proc.stdout


def _text(root: Path, args: list[str]) -> str:
    return _git(root, args).decode("utf-8").strip()


def load_spec(spec_dir: Path) -> dict[str, tuple[str, bytes]]:
    """path -> (blob sha of the original, cleaned content)."""
    manifest = spec_dir / MANIFEST
    try:
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    except FileNotFoundError:
        raise DataError(f"找不到 {manifest}") from None
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise DataError(f"{manifest} 格式不对：{exc}") from None
    if not files:
        raise DataError(f"{manifest} 没有列出任何文件")
    spec = {}
    for path, original in files.items():
        cleaned = spec_dir / path
        if not cleaned.is_file():
            raise DataError(f"{manifest} 列出了 {path}，但 {cleaned} 不存在")
        spec[path] = (original, cleaned.read_bytes())
    return spec


def split_commit(raw: bytes) -> tuple[list[bytes], bytes]:
    """Header lines (a continuation line, starting with a space, stays with its header) and the rest."""
    head, sep, message = raw.partition(b"\n\n")
    headers: list[bytes] = []
    for line in head.split(b"\n"):
        if line.startswith(b" ") and headers:
            headers[-1] += b"\n" + line
        else:
            headers.append(line)
    return headers, sep + message


def rewrite_commit(raw: bytes, tree: str, parents: list[str]) -> bytes:
    """``raw`` with its tree and parents replaced; every other byte unchanged."""
    headers, rest = split_commit(raw)
    out: list[bytes] = []
    parents_done = False
    for h in headers:
        key = h.split(b" ", 1)[0]
        if key in SIGNATURE_HEADERS:
            raise DataError("不支持带签名的提交：改写后签名会失效")
        if key == b"tree":
            out.append(b"tree " + tree.encode())
        elif key == b"parent":
            if not parents_done:
                out.extend(b"parent " + p.encode() for p in parents)
                parents_done = True
        else:
            out.append(h)
    return b"\n".join(out) + rest


def _header_values(raw: bytes, key: bytes) -> list[str]:
    headers, _ = split_commit(raw)
    return [h.split(b" ", 1)[1].decode() for h in headers if h.split(b" ", 1)[0] == key]


class Rewriter:
    """Writes the rewritten objects into ``work`` (a bare clone of the source)."""

    def __init__(self, work: Path, spec: dict[str, tuple[str, bytes]]):
        self.work = work
        self.original = {path: original for path, (original, _) in spec.items()}
        self.cleaned = {path: self._write_blob(content) for path, (_, content) in spec.items()}
        self.trees: dict[str, str] = {}
        self.replaced: dict[str, int] = {path: 0 for path in spec}
        self.index = work / "sanitize.index"

    def _write_blob(self, content: bytes) -> str:
        return _git(self.work, ["hash-object", "-w", "--stdin"], input=content).decode().strip()

    def tree(self, tree: str, commit: str) -> str:
        if tree in self.trees:
            return self.trees[tree]
        entries = _text(self.work, ["ls-tree", "-r", "--full-tree", tree, "--", *self.original])
        updates = []
        for line in entries.splitlines():
            meta, path = line.split("\t", 1)
            mode, _, blob = meta.split()
            if blob == self.cleaned[path]:
                continue
            if blob != self.original[path]:
                raise DataError(
                    f"提交 {commit[:7]} 里的 {path} 是 {blob[:7]}，manifest 记的原文是 {self.original[path][:7]}："
                    "仓库改过这个文件，先为这个版本写清理后的副本"
                )
            updates.append((mode, path))
        new = tree
        if updates:
            env = {"GIT_INDEX_FILE": str(self.index)}
            _git(self.work, ["read-tree", tree], env=env)
            for mode, path in updates:
                _git(self.work, ["update-index", "--cacheinfo", f"{mode},{self.cleaned[path]},{path}"], env=env)
                self.replaced[path] += 1
            new = _git(self.work, ["write-tree"], env=env).decode().strip()
        self.trees[tree] = new
        return new

    def history(self, head: str) -> dict[str, str]:
        """old sha -> new sha for every commit reachable from ``head``, oldest first."""
        mapping: dict[str, str] = {}
        for sha in _text(self.work, ["rev-list", "--reverse", "--topo-order", head]).splitlines():
            raw = _git(self.work, ["cat-file", "commit", sha])
            tree = self.tree(_header_values(raw, b"tree")[0], sha)
            parents = [mapping[p] for p in _header_values(raw, b"parent")]
            new = rewrite_commit(raw, tree, parents)
            mapping[sha] = new_sha = _git(self.work, ["hash-object", "-t", "commit", "-w", "--stdin"], input=new).decode().strip()
            if new_sha == sha and new != raw:
                raise DataError(f"改写 {sha[:7]} 后 sha 没变，内容却不同")
        return mapping


def _branch_name(root: Path, rev: str) -> str:
    """The source's current branch when rewriting up to HEAD, else ``main``."""
    if rev == "HEAD":
        try:
            return _text(root, ["symbolic-ref", "--short", "HEAD"])
        except GitError:
            pass
    return "main"


def _missing(root: Path, shas: list[str]) -> bool:
    if not shas:
        return True
    out = _git(root, ["cat-file", "--batch-check"], input="".join(f"{s}\n" for s in shas).encode()).decode()
    return all(line.endswith(" missing") for line in out.splitlines())


def sanitize(source: Path, spec_dir: Path, out: Path, rev: str, force: bool, log: Log) -> dict[str, Any]:
    """Build ``out`` (see the module docstring) and return the record written next to it."""
    root = repo_root(source)
    spec = load_spec(spec_dir)
    head = _text(root, ["rev-parse", "--verify", f"{rev}^{{commit}}"])
    branch = _branch_name(root, rev)
    record_path = out.with_name(out.name + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        work = Path(tmp) / "work.git"
        _git(out.parent, ["clone", "--quiet", "--bare", "--no-local", str(root), str(work)])
        rw = Rewriter(work, spec)
        mapping = rw.history(head)
        new_head = mapping[head]
        unused = [p for p, n in rw.replaced.items() if n == 0 and rw.original[p] != rw.cleaned[p]]
        if unused:
            raise DataError(f"manifest 列出的原文在历史里一次也没出现：{', '.join(unused)}")
        record = {
            "source": str(root),
            "source_head": head,
            "branch": branch,
            "head": new_head,
            "files": {p: {"original": rw.original[p], "cleaned": rw.cleaned[p]} for p in spec},
            "commits": mapping,
        }

        if out.exists():
            current = None
            try:
                current = _text(out, ["rev-parse", "--verify", f"refs/heads/{branch}"])
            except GitError:
                pass
            if current == new_head and not force:
                log(f"{out} 已是最新（{new_head[:7]}）")
                record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return record
            if not force:
                raise DataError(f"{out} 已存在，内容和这次的输入不一致；确认后加 --force 重建")
            log(f"删除旧的 {out}")
            shutil.rmtree(out)

        _git(work, ["update-ref", f"refs/heads/{branch}", new_head])
        _git(out.parent, ["init", "--quiet", "-b", branch, str(out)])
        # the new repository's HEAD already names the (unborn) branch; --update-head-ok lets fetch create it
        _git(out, ["fetch", "--quiet", "--no-tags", "--update-head-ok", str(work), f"refs/heads/{branch}:refs/heads/{branch}"])
        _git(out, ["reset", "--quiet", "--hard"])
        (out / ".git" / "FETCH_HEAD").unlink(missing_ok=True)

    changed = [old for old, new in mapping.items() if old != new]
    leaked = changed + [rw.original[p] for p in spec]
    if not _missing(out, leaked):
        raise DataError(f"{out} 里还能找到原来的提交或原文 blob")
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = ", ".join(f"{p} ×{n}" for p, n in rw.replaced.items())
    log(f"{root.name}: {len(mapping)} 个提交，改写 {len(changed)} 个；替换的树：{counts}；新 HEAD {new_head[:7]} → {out}")
    return record


# -- CLI ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.sanitize_repos",
        description="把泄露了 bug 修法的 CLAUDE.md / docs 换成清理后的版本，重写历史，生成 eval 用的仓库副本。",
    )
    p.add_argument("--repo", required=True, nargs="+", type=Path, help="源仓库（只读），例如 /home/shaopeng/harbor_ledger")
    p.add_argument("--rev", default="HEAD", help="改写到这个提交为止，默认 HEAD")
    p.add_argument("--sanitize-dir", type=Path, default=SANITIZE_DIR, help=f"清理后的文件，默认 {SANITIZE_DIR}/<仓库目录名>")
    p.add_argument("--out-dir", type=Path, default=REPOS_DIR, help=f"输出目录，默认 {REPOS_DIR}")
    p.add_argument("--force", action="store_true", help="输出已存在且和这次的输入不一致时，删掉重建")
    p.add_argument("-q", "--quiet", action="store_true", help="不输出进度")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    try:
        for source in args.repo:
            name = repo_root(source).name
            sanitize(source, args.sanitize_dir / name, (args.out_dir / name).resolve(), args.rev, args.force, log)
    except (GitError, DataError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_ERROR
    except OSError as exc:
        print(f"错误：读写文件失败：{exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
