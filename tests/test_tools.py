from __future__ import annotations

import json
import os
from pathlib import Path

from conftest import CALC_V1, CALC_V2, git
from review_agent.models import SubmitFindings, Verdict
from review_agent.repo import RepoView, Snapshot, resolve_commit
from review_agent.tools import (
    SUBMIT_FINDINGS_TOOL,
    ToolRegistry,
    build_read_tools,
    strict_schema,
    truncate,
)


def registry(repo: Path, snapshot: Snapshot | None = None) -> ToolRegistry:
    return ToolRegistry(build_read_tools(RepoView(repo, snapshot or Snapshot("worktree"))))


def call(reg: ToolRegistry, name: str, **args) -> str:
    return reg.execute(name, json.dumps(args))


# -- schemas --------------------------------------------------------------------------------------


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_strict_schema_shape():
    for model in (SubmitFindings, Verdict):
        schema = strict_schema(model)
        text = json.dumps(schema)
        assert "$ref" not in text and "$defs" not in text
        for node in _walk(schema):
            assert "title" not in node and "default" not in node
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
    finding = strict_schema(SubmitFindings)["properties"]["findings"]["items"]
    assert finding["properties"]["severity"]["enum"] == ["important", "pre_existing", "nit"]


def test_tool_schema_strict_flag(repo: Path):
    reg = ToolRegistry([*build_read_tools(RepoView(repo, Snapshot("worktree"))), SUBMIT_FINDINGS_TOOL])
    strict = reg.schemas(strict=True)
    assert [s["function"]["name"] for s in strict][-1] == "submit_findings"
    assert all(s["function"]["strict"] is True for s in strict)
    assert all("strict" not in s["function"] for s in reg.schemas(strict=False))


# -- read_file ------------------------------------------------------------------------------------


def test_read_file_numbers_and_limits(repo: Path):
    reg = registry(repo)
    out = call(reg, "read_file", path="src/calc.ts", start_line=3, end_line=4)
    assert "第 3-4 行，共 15 行" in out
    assert "     3|   for (let i = 0; i <= items.length; i++) {" in out
    out = call(reg, "read_file", path="./src/calc.ts", start_line=1, end_line=10_000)
    assert "第 1-15 行" in out
    assert "start_line=99" in call(reg, "read_file", path="src/calc.ts", start_line=99, end_line=100)


def test_read_file_refuses_unsafe_paths(repo: Path, tmp_path: Path):
    reg = registry(repo)
    (repo / ".env").write_text("SECRET=1\n")
    (tmp_path / "outside.txt").write_text("outside\n")
    os.symlink(tmp_path / "outside.txt", repo / "link.txt")
    for path in ["../outside.txt", "/etc/passwd", ".env", "keys/server.pem", ".git/config", "link.txt", "-rf"]:
        out = call(reg, "read_file", path=path, start_line=1, end_line=5)
        assert out.startswith("Error:"), (path, out)
    assert call(reg, "read_file", path=".env.example", start_line=1, end_line=5).startswith("Error: 文件不存在")


def test_commit_snapshot_reads_that_version(repo: Path):
    first = resolve_commit(repo, "HEAD~1")
    (repo / "src" / "calc.ts").write_text("// changed in worktree\n")
    old = call(registry(repo, Snapshot("commit", first)), "read_file", path="src/calc.ts", start_line=1, end_line=50)
    assert "i < items.length" in old and f"共 {len(CALC_V1.splitlines())} 行" in old
    head = call(registry(repo, Snapshot("commit", resolve_commit(repo, "HEAD"))), "read_file",
                path="src/calc.ts", start_line=1, end_line=50)
    assert "i <= items.length" in head and f"共 {len(CALC_V2.splitlines())} 行" in head
    work = call(registry(repo), "read_file", path="src/calc.ts", start_line=1, end_line=5)
    assert "changed in worktree" in work


def test_index_snapshot_reads_staged_content(repo: Path):
    (repo / "src" / "use.ts").write_text("export const staged = 1;\n")
    git(repo, "add", "src/use.ts")
    (repo / "src" / "use.ts").write_text("export const unstaged = 2;\n")
    out = call(registry(repo, Snapshot("index")), "read_file", path="src/use.ts", start_line=1, end_line=5)
    assert "staged = 1" in out


# -- other tools ----------------------------------------------------------------------------------


def test_grep_and_list_files(repo: Path):
    head = Snapshot("commit", resolve_commit(repo, "HEAD"))
    reg = registry(repo, head)
    out = call(reg, "grep", pattern=r"average\(", path_glob="src/**/*.ts")
    assert "src/use.ts:4:" in out and "src/calc.ts:9:" in out
    assert not any(line.startswith(head.commit) for line in out.splitlines())
    assert call(reg, "grep", pattern="nothing_matches_this", path_glob="") == "没有匹配"
    assert call(reg, "list_files", path_glob="*.ts").splitlines() == ["src/calc.ts", "src/use.ts"]
    assert call(reg, "list_files", path_glob="") .splitlines() == ["README.md", "src/calc.ts", "src/use.ts"]


def test_git_history_tools(repo: Path):
    reg = registry(repo, Snapshot("commit", resolve_commit(repo, "HEAD")))
    log = call(reg, "git_log", path="src/calc.ts", max_count=50)
    assert "refactor: simplify calc" in log and "feat: calc" in log
    assert "i < items.length" in call(reg, "git_show", rev="HEAD~1", path="src/calc.ts")
    assert "refactor: simplify calc" in call(reg, "git_show", rev="HEAD", path="")
    assert "i <= items.length" in call(reg, "git_blame", path="src/calc.ts", start_line=3, end_line=3)
    assert call(reg, "git_show", rev="--output=/tmp/x", path="").startswith("Error:")


def test_confine_history_hides_later_commits(repo: Path):
    first = resolve_commit(repo, "HEAD~1")
    snap = Snapshot("commit", first)
    confined = ToolRegistry(build_read_tools(RepoView(repo, snap, confine_history=True)))
    # the snapshot itself and its ancestors stay visible
    assert "i < items.length" in call(confined, "git_show", rev=first, path="src/calc.ts")
    # later commits, by name or by sha, and the rev:path spelling are refused
    for rev in ("HEAD", "main", resolve_commit(repo, "HEAD"), "HEAD:src/calc.ts", "nonexistent"):
        out = call(confined, "git_show", rev=rev, path="")
        assert out.startswith("Error: 只能查看本次审查的提交"), (rev, out)
    assert "i <= items.length" not in call(confined, "git_show", rev="HEAD", path="src/calc.ts")
    # off by default
    assert "i <= items.length" in call(registry(repo, snap), "git_show", rev="HEAD", path="src/calc.ts")


def test_registry_errors_and_truncation(repo: Path):
    reg = registry(repo)
    assert reg.execute("rm_rf", "{}").startswith("Error: 没有名为")
    assert reg.execute("read_file", "{not json").startswith("Error: 参数不合法")
    assert reg.execute("read_file", json.dumps({"path": "src/calc.ts"})).startswith("Error: 参数不合法")
    assert truncate("x" * 50, 10).startswith("x" * 10 + "\n…[输出已截断")
