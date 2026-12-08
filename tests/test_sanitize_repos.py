from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from conftest import git
from eval import sanitize_repos as sr
from eval.build_dataset import DataError

GUIDE = "# Guide\n\n- Runtime: node.\n- Refunds MUST check `paidCents - refundedCents`.\n"
GUIDE_CLEAN = "# Guide\n\n- Runtime: node.\n"
RULES = "# Rules\n\n- Discounts are clamped with `Math.min`.\n"
RULES_CLEAN = "# Rules\n\n- Discounts never exceed the subtotal.\n"


def commit(root: Path, message: str, date: str) -> str:
    git(root, "add", "-A")
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=Lin", "-c", "user.email=lin@example.com", "commit", "-q", "-m", message],
        check=True,
        env={"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date, "PATH": "/usr/bin:/bin"},
    )
    return git(root, "rev-parse", "HEAD").strip()


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, list[str]]:
    """docs in the first commit, then code; the docs never change again."""
    root = tmp_path / "source"
    (root / "docs").mkdir(parents=True)
    (root / "src").mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "CLAUDE.md").write_text(GUIDE)
    (root / "docs" / "rules.md").write_text(RULES)
    (root / "docs" / "prd.md").write_text("# PRD\n")
    shas = [commit(root, "docs: 初始化文档", "2026-11-09T09:15:00+08:00")]
    (root / "src" / "refund.ts").write_text("export const refund = (a: number) => a;\n")
    shas.append(commit(root, "feat(invoice): 退款", "2026-11-10T10:00:00+08:00"))
    (root / "src" / "refund.ts").write_text("export const refund = (a: number) => Math.max(0, a);\n")
    shas.append(commit(root, "fix(invoice): 修复退款\n\n正文第二行\n", "2026-11-11T11:00:00+08:00"))
    return root, shas


def blob(root: Path, path: str) -> str:
    return git(root, "rev-parse", f"HEAD:{path}").strip()


@pytest.fixture
def spec(tmp_path: Path, source: tuple[Path, list[str]]) -> Path:
    root, _ = source
    d = tmp_path / "sanitize" / "source"
    (d / "docs").mkdir(parents=True)
    (d / "CLAUDE.md").write_text(GUIDE_CLEAN)
    (d / "docs" / "rules.md").write_text(RULES_CLEAN)
    files = {"CLAUDE.md": blob(root, "CLAUDE.md"), "docs/rules.md": blob(root, "docs/rules.md")}
    (d / "manifest.json").write_text(json.dumps({"files": files}))
    return d


def run(source: Path, spec: Path, out: Path, force: bool = False) -> dict:
    return sr.sanitize(source, spec, out, "HEAD", force, lambda _m: None)


def log(root: Path) -> list[str]:
    return [
        git(root, "log", "-1", "--format=%an|%ae|%aI|%cn|%ce|%cI|%B", sha)
        for sha in git(root, "rev-list", "--reverse", "HEAD").split()
    ]


def test_rewrites_docs_in_every_commit_and_keeps_the_rest(tmp_path, source, spec):
    root, shas = source
    out = tmp_path / "repos" / "source"
    record = run(root, spec, out)

    new = git(out, "rev-list", "--reverse", "HEAD").split()
    assert len(new) == 3 and set(new).isdisjoint(shas)
    assert record["head"] == new[-1] and record["commits"] == dict(zip(shas, new))
    assert log(out) == log(root)  # authors, committers, dates and messages byte for byte
    for sha in new:
        assert git(out, "show", f"{sha}:CLAUDE.md") == GUIDE_CLEAN
        assert git(out, "show", f"{sha}:docs/rules.md") == RULES_CLEAN
        assert git(out, "show", f"{sha}:docs/prd.md") == "# PRD\n"
    for old, sha in zip(shas, new):  # each commit touches the same files as before
        assert git(out, "show", "--name-only", "--format=", sha) == git(root, "show", "--name-only", "--format=", old)
    assert git(out, "show", "HEAD:src/refund.ts") == git(root, "show", "HEAD:src/refund.ts")
    assert (out / "CLAUDE.md").read_text() == GUIDE_CLEAN  # checked out
    assert git(out, "remote").strip() == ""
    assert git(out, "status", "--porcelain").strip() == ""


def test_output_holds_no_original_objects(tmp_path, source, spec):
    root, shas = source
    out = tmp_path / "repos" / "source"
    run(root, spec, out)
    originals = shas + [blob(root, "CLAUDE.md"), blob(root, "docs/rules.md")]
    check = subprocess.run(
        ["git", "-C", str(out), "cat-file", "--batch-check"], input="\n".join(originals) + "\n",
        capture_output=True, text=True, check=True,
    ).stdout
    assert all(line.endswith(" missing") for line in check.splitlines())


def test_same_inputs_give_same_shas(tmp_path, source, spec):
    root, _ = source
    a = run(root, spec, tmp_path / "a" / "source")
    b = run(root, spec, tmp_path / "b" / "source")
    assert a["commits"] == b["commits"]


def test_rerun_is_up_to_date_and_changed_inputs_need_force(tmp_path, source, spec):
    root, _ = source
    out = tmp_path / "repos" / "source"
    first = run(root, spec, out)
    assert run(root, spec, out)["head"] == first["head"]

    (spec / "CLAUDE.md").write_text(GUIDE_CLEAN + "- Tests: node --test.\n")
    with pytest.raises(DataError, match="--force"):
        run(root, spec, out)
    rebuilt = run(root, spec, out, force=True)
    assert rebuilt["head"] != first["head"]
    assert git(out, "show", "HEAD:CLAUDE.md").endswith("node --test.\n")


def test_a_later_change_to_a_cleaned_file_is_an_error(tmp_path, source, spec):
    root, _ = source
    (root / "CLAUDE.md").write_text(GUIDE + "- New rule.\n")
    commit(root, "docs: 补充规则", "2026-11-12T09:00:00+08:00")
    with pytest.raises(DataError, match="仓库改过这个文件"):
        run(root, spec, tmp_path / "repos" / "source")


def test_manifest_must_name_a_blob_in_history(tmp_path, source, spec):
    root, _ = source
    manifest = json.loads((spec / "manifest.json").read_text())
    manifest["files"]["docs/rules.md"] = "0" * 40
    (spec / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DataError, match="manifest 记的原文"):
        run(root, spec, tmp_path / "repos" / "source")


def test_missing_cleaned_file_is_an_error(tmp_path, source, spec):
    (spec / "docs" / "rules.md").unlink()
    with pytest.raises(DataError, match="不存在"):
        run(source[0], spec, tmp_path / "repos" / "source")


def test_rewrite_commit_keeps_every_other_byte():
    raw = (
        b"tree aaaa\nparent bbbb\nparent cccc\nauthor A <a@x> 1 +0800\ncommitter C <c@x> 2 +0800\n"
        b"encoding UTF-8\n\nmsg\n\nbody \xe4\xb8\xad\n"
    )
    new = sr.rewrite_commit(raw, "dddd", ["eeee", "ffff"])
    assert new == raw.replace(b"tree aaaa", b"tree dddd").replace(b"parent bbbb\nparent cccc", b"parent eeee\nparent ffff")
    root = sr.rewrite_commit(b"tree aaaa\nauthor A <a@x> 1 +0800\n\nm\n", "dddd", [])
    assert root == b"tree dddd\nauthor A <a@x> 1 +0800\n\nm\n"


def test_signed_commits_are_refused():
    raw = b"tree aaaa\nauthor A <a@x> 1 +0800\ngpgsig -----BEGIN PGP SIGNATURE-----\n abc\n -----END PGP SIGNATURE-----\n\nm\n"
    with pytest.raises(DataError, match="签名"):
        sr.rewrite_commit(raw, "dddd", [])
