from __future__ import annotations

from pathlib import Path

import pytest

from conftest import git
from review_agent.diff import (
    DiffSpec,
    get_diff,
    parse_diff,
    redact_secrets,
    render_for_model,
    skip_reason,
)
from review_agent.repo import GitError

SAMPLE = """diff --git a/src/a.ts b/src/a.ts
index 1111111..2222222 100644
--- a/src/a.ts
+++ b/src/a.ts
@@ -10,6 +10,7 @@ function f() {
 line10
 line11
-old12
+new12
+new13
 line13
 line14
 line15
diff --git a/src/new.ts b/src/new.ts
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/new.ts
@@ -0,0 +1,2 @@
+export const a = 1;
+export const b = 2;
diff --git a/src/gone.ts b/src/gone.ts
deleted file mode 100644
index 4444444..0000000
--- a/src/gone.ts
+++ /dev/null
@@ -1,2 +0,0 @@
-const x = 1;
-const y = 2;
diff --git a/src/old name.ts b/src/新名字.ts
similarity index 90%
rename from src/old name.ts
rename to src/新名字.ts
index 5555555..6666666 100644
--- "a/src/old name.ts"\t
+++ b/src/新名字.ts
@@ -1,2 +1,2 @@
-const --- = 1;
+const z = 1;
 const w = 2;
diff --git a/logo.png b/logo.png
index 7777777..8888888 100644
Binary files a/logo.png and b/logo.png differ
"""


def test_parse_statuses_and_paths():
    files = {f.path: f for f in parse_diff(SAMPLE)}
    assert set(files) == {"src/a.ts", "src/new.ts", "src/gone.ts", "src/新名字.ts", "logo.png"}
    assert files["src/a.ts"].status == "modified"
    assert files["src/new.ts"].status == "added"
    assert files["src/gone.ts"].status == "deleted"
    renamed = files["src/新名字.ts"]
    assert renamed.status == "renamed" and renamed.old_path == "src/old name.ts"
    assert files["logo.png"].is_binary


def test_line_numbers_and_change_proximity():
    a = next(f for f in parse_diff(SAMPLE) if f.path == "src/a.ts")
    assert a.added_lines == {12, 13}
    assert (a.additions, a.deletions) == (2, 1)
    context = [ln for ln in a.hunks[0].lines if ln.tag == " "]
    assert [ln.new_no for ln in context] == [10, 11, 14, 15, 16]
    assert a.near_change(12) and a.near_change(16) and not a.near_change(30)


def test_removed_line_starting_with_dashes_is_not_a_header():
    renamed = next(f for f in parse_diff(SAMPLE) if f.status == "renamed")
    assert renamed.deletions == 1 and renamed.added_lines == {1}


def test_render_for_model_numbers_lines():
    a = [f for f in parse_diff(SAMPLE) if f.path == "src/a.ts"]
    text = render_for_model(a)
    assert "### src/a.ts（修改）" in text
    assert "    12 +| new12" in text
    assert "       -| old12" in text
    assert "    14  | line13" in text


def test_skip_reasons():
    files = {f.path: f for f in parse_diff(SAMPLE)}
    assert skip_reason(files["logo.png"]) == "二进制文件"
    assert skip_reason(files["src/a.ts"]) is None
    lock = parse_diff(SAMPLE.replace("src/a.ts", "package-lock.json"))[0]
    assert skip_reason(lock) == "lockfile"
    dist = parse_diff(SAMPLE.replace("src/a.ts", "web/dist/app.js"))[0]
    assert skip_reason(dist) == "生成或第三方代码目录"


def test_redact_secrets():
    text = 'const key = "AKIAABCDEFGHIJKLMNOP";\nconst apiKey = "super-secret-value-123";\nconst n = 5;\n'
    redacted, count = redact_secrets(text)
    assert count == 2
    assert "AKIA" not in redacted and "super-secret" not in redacted
    assert "const n = 5;" in redacted


def test_get_diff_modes(repo: Path):
    commit = get_diff(repo, DiffSpec("commit", commit="HEAD"))
    assert commit.snapshot.kind == "commit" and commit.snapshot.commit
    assert "refactor: simplify calc" in commit.commit_message
    assert [f.path for f in parse_diff(commit.text)] == ["src/calc.ts"]

    rng = get_diff(repo, DiffSpec("range", range="HEAD~1...HEAD"))
    assert [f.path for f in parse_diff(rng.text)] == ["src/calc.ts"]
    assert rng.snapshot.commit == commit.snapshot.commit

    (repo / "src" / "use.ts").write_text("export const x = 1;\n")
    work = get_diff(repo, DiffSpec("worktree"))
    assert work.snapshot.kind == "worktree"
    assert [f.path for f in parse_diff(work.text)] == ["src/use.ts"]

    assert get_diff(repo, DiffSpec("staged")).text == ""
    git(repo, "add", "src/use.ts")
    staged = get_diff(repo, DiffSpec("staged"))
    assert staged.snapshot.kind == "index"
    assert [f.path for f in parse_diff(staged.text)] == ["src/use.ts"]


def test_get_diff_paths_filter(repo: Path):
    raw = get_diff(repo, DiffSpec("range", range="HEAD~1..HEAD", paths=["README.md"]))
    assert raw.text == ""


def test_get_diff_rejects_option_like_revisions(repo: Path):
    with pytest.raises(Exception):
        get_diff(repo, DiffSpec("commit", commit="--output=/tmp/x"))
    with pytest.raises(GitError):
        get_diff(repo, DiffSpec("range", range="main"))
