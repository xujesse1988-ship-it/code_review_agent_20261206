from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from conftest import git
from eval import build_dataset as bd

# Lines: 3 = off-by-one (fixed by removal), 9/10 = where the empty-list guard gets inserted.
CALC = """export function sum(items: number[]): number {
  let total = 0;
  for (let i = 0; i <= items.length; i++) {
    total += items[i];
  }
  return total;
}

export function average(items: number[]): number {
  return sum(items) / items.length;
}
"""

UI = """export function Header() {
  return <div className="header">Title</div>;
}
"""

FORMAT = """export function money(cents: number): string {
  return (cents / 100).toFixed(2);
}
"""


def commit(root: Path, message: str) -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    return git(root, "rev-parse", "HEAD").strip()


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """calc (two bugs, fixed later), ui (a layout fix), format (never fixed), and a test-only fix."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "tests").mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "README.md").write_text("# demo\n")
    commit(root, "chore: init")
    shas: dict[str, str] = {}

    (root / "src" / "calc.ts").write_text(CALC)
    shas["calc"] = commit(root, "feat: calc")

    (root / "src" / "format.ts").write_text(FORMAT)
    (root / "docs" / "format.md").write_text("# money\n")
    (root / "tests" / "format.test.ts").write_text("test('money', () => {});\n")
    shas["format"] = commit(root, "feat: money format")

    (root / "src" / "ui.tsx").write_text(UI)
    shas["ui"] = commit(root, "feat: header")

    (root / "src" / "calc.ts").write_text(CALC.replace("i <= items.length", "i < items.length"))
    shas["fix_sum"] = commit(root, "fix: 修复 sum 越界读取")

    lines = (root / "src" / "calc.ts").read_text().splitlines(keepends=True)
    lines.insert(9, "  if (items.length === 0) return 0;\n")
    (root / "src" / "calc.ts").write_text("".join(lines))
    shas["fix_avg"] = commit(root, "fix: average of an empty list is NaN")

    (root / "src" / "ui.tsx").write_text(UI.replace('"header"', '"header center"'))
    shas["fix_ui"] = commit(root, "fix(web): align header button")

    (root / "tests" / "format.test.ts").write_text("test('money', () => { expect(1).toBe(1); });\n")
    shas["fix_test"] = commit(root, "fix(e2e): 修复选择器")
    return root, shas


def candidates(data: Path, kind: str) -> list[dict]:
    return json.loads((data / "candidates" / f"{kind}.json").read_text())["candidates"]


def save_candidates(data: Path, kind: str, cands: list[dict]) -> None:
    path = data / "candidates" / f"{kind}.json"
    doc = json.loads(path.read_text())
    doc["candidates"] = cands
    path.write_text(json.dumps(doc, ensure_ascii=False))


def jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines()]


# -- scan -----------------------------------------------------------------------------------------


def test_scan_traces_fixes_to_the_commit_that_wrote_the_lines(history, tmp_path, capsys):
    root, shas = history
    data = tmp_path / "data"
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "-q"]) == 0

    hist = {c["fix"]["sha"]: c for c in candidates(data, "history")}
    assert set(hist) == {shas["fix_sum"], shas["fix_avg"], shas["fix_ui"]}  # the test-only fix is not a candidate

    removed = hist[shas["fix_sum"]]
    assert removed["screen"] == "likely"
    assert removed["origin"]["sha"] == shas["calc"]
    assert removed["paths"] == ["src/calc.ts"]
    assert removed["warnings"] == []
    [bug] = removed["bugs"]
    assert bug["description"] == "fix: 修复 sum 越界读取"
    assert bug["category"] == "logic"
    assert [(loc["file"], loc["start_line"], loc["end_line"], loc["kind"]) for loc in bug["locations"]] == [
        ("src/calc.ts", 3, 3, "removed")
    ]
    assert bug["locations"][0]["code"] == ["3:   for (let i = 0; i <= items.length; i++) {"]

    inserted = hist[shas["fix_avg"]]
    assert inserted["screen"] == "maybe"
    assert inserted["origin"]["sha"] == shas["calc"]
    [loc] = inserted["bugs"][0]["locations"]
    assert (loc["start_line"], loc["end_line"], loc["kind"]) == (9, 10, "anchor")

    assert hist[shas["fix_ui"]]["screen"] == "excluded"
    assert hist[shas["fix_ui"]]["origin"]["sha"] == shas["ui"]

    # calc and ui had lines fixed later; format's only later fix touched a test file
    [clean] = candidates(data, "clean")
    assert clean["commit"]["sha"] == shas["format"]
    assert clean["paths"] == ["src/format.ts"]
    assert clean["diff_lines"] == 3

    out = capsys.readouterr().out
    assert "likely 1，maybe 1，excluded 1" in out


def test_rescan_keeps_human_edits(history, tmp_path):
    root, shas = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    hist = candidates(data, "history")
    for c in hist:
        if c["fix"]["sha"] == shas["fix_sum"]:
            c["keep"] = True
            c["bugs"][0]["description"] = "sum 的循环多读一位，结果是 NaN"
        if c["fix"]["sha"] == shas["fix_avg"]:
            c["note"] = "还没看"
    save_candidates(data, "history", hist)

    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    hist = {c["fix"]["sha"]: c for c in candidates(data, "history")}
    assert hist[shas["fix_sum"]]["keep"] is True
    assert hist[shas["fix_sum"]]["bugs"][0]["description"] == "sum 的循环多读一位，结果是 NaN"
    assert hist[shas["fix_avg"]]["keep"] is None
    assert hist[shas["fix_avg"]]["note"] == "还没看"


def test_scan_reports_a_broken_candidate_file(history, tmp_path, capsys):
    root, _ = history
    data = tmp_path / "data"
    (data / "candidates").mkdir(parents=True)
    (data / "candidates" / "history.json").write_text('{"candidates": [}')
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "-q"]) == bd.EXIT_ERROR
    assert "不是有效的 JSON" in capsys.readouterr().err


# -- finalize -------------------------------------------------------------------------------------


def keep_all(data: Path, kind: str) -> None:
    cands = candidates(data, kind)
    for c in cands:
        c["keep"] = c.get("screen") != "excluded"
    save_candidates(data, kind, cands)


def test_finalize_merges_fixes_of_the_same_commit(history, tmp_path):
    root, shas = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    keep_all(data, "history")
    keep_all(data, "clean")
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == 0

    [sample] = jsonl(data / "history.jsonl")
    assert sample["id"] == f"history-{shas['calc'][:7]}"
    assert sample["commit"] == shas["calc"]
    assert sample["subject"] == "feat: calc"
    assert sample["paths"] == ["src/calc.ts"]
    assert sample["split"] in ("train", "test")
    assert sorted(b["fix_commit"] for b in sample["bugs"]) == sorted([shas["fix_sum"], shas["fix_avg"]])
    assert all(b["category"] == "logic" for b in sample["bugs"])
    assert all(set(loc) == {"file", "start_line", "end_line", "code"} for b in sample["bugs"] for loc in b["locations"])

    [clean] = jsonl(data / "clean.jsonl")
    assert clean["commit"] == shas["format"] and clean["bugs"] == [] and clean["diff_lines"] == 3


def write_manual(data: Path, *cands: dict) -> None:
    (data / "candidates" / "manual.json").write_text(json.dumps({"candidates": list(cands)}, ensure_ascii=False))


def manual(sha: str, **changes) -> dict:
    """money() was never fixed: a hand-written bug on its only real line."""
    c = {
        "id": "manual-format", "keep": True, "found_by": "整理数据时人工审查发现",
        "origin": {"sha": sha}, "paths": ["src/format.ts"],
        "bugs": [{"description": "负数金额格式不对", "locations": [{"file": "src/format.ts", "start_line": 2, "end_line": 2}]}],
    }
    c.update(changes)
    return c


def test_finalize_adds_hand_written_history_samples(history, tmp_path):
    root, shas = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    keep_all(data, "history")
    stale = manual(shas["format"])
    stale["bugs"][0]["locations"][0]["code"] = ["9: 旧的代码"]  # code is always read again from the commit
    write_manual(data, stale, manual(shas["ui"], id="manual-ui", keep=None))
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == 0

    by_id = {s["id"]: s for s in jsonl(data / "history.jsonl")}
    assert set(by_id) == {f"history-{shas['calc'][:7]}", f"history-{shas['format'][:7]}"}  # manual-ui is undecided
    s = by_id[f"history-{shas['format'][:7]}"]
    assert (s["subject"], s["paths"], s["diff_lines"]) == ("feat: money format", ["src/format.ts"], 3)
    assert s["bugs"] == [{
        "id": f"{shas['format'][:7]}-m1", "found_by": "整理数据时人工审查发现", "category": "logic",
        "description": "负数金额格式不对",
        "locations": [{"file": "src/format.ts", "start_line": 2, "end_line": 2,
                       "code": ["2:   return (cents / 100).toFixed(2);"]}],
    }]


@pytest.mark.parametrize("change, error", [
    ({"found_by": " "}, "found_by 要写明"),
    ({"origin": {}}, "缺少 origin.sha"),
    ({"bugs": [{"description": "d", "locations": [{"file": "src/format.ts", "start_line": 2, "end_line": 7}]}]},
     "行号范围不对 2-7（文件共 3 行）"),
    ({"paths": ["src/format.ts", "docs/format.md"],
      "bugs": [{"description": "d", "locations": [{"file": "src/calc.ts", "start_line": 1, "end_line": 1}]}]},
     "src/calc.ts 不在 diff 里"),
])
def test_finalize_checks_hand_written_samples(history, tmp_path, capsys, change, error):
    root, shas = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    write_manual(data, manual(shas["format"], **change))
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert error in capsys.readouterr().err
    assert not (data / "history.jsonl").exists()


def test_finalize_refuses_a_hand_written_bug_in_a_clean_sample(history, tmp_path, capsys):
    root, shas = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    keep_all(data, "clean")  # the money format commit is a clean candidate
    write_manual(data, manual(shas["format"]))
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert f"提交 {shas['format'][:10]} 同时出现在 history 和 clean 里" in capsys.readouterr().err


def test_finalize_refuses_a_location_outside_the_diff(history, tmp_path, capsys):
    root, _ = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    hist = candidates(data, "history")
    for c in hist:
        if c["screen"] == "likely":
            c["keep"] = True
            c["bugs"][0]["locations"][0]["file"] = "src/format.ts"
    save_candidates(data, "history", hist)

    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert "src/format.ts 不在 diff 里" in capsys.readouterr().err
    assert not (data / "history.jsonl").exists()


def test_finalize_refuses_malformed_edits(history, tmp_path, capsys):
    root, _ = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    hist = candidates(data, "history")
    for c in hist:
        if c["screen"] == "likely":
            c["keep"] = True
            c["bugs"][0]["locations"][0]["start_line"] = "3"
    save_candidates(data, "history", hist)

    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert "start_line、end_line（整数）" in capsys.readouterr().err


def test_finalize_refuses_an_unknown_category(history, tmp_path, capsys):
    root, _ = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    hist = candidates(data, "history")
    for c in hist:
        if c["screen"] == "likely":
            c["keep"] = True
            c["bugs"][0]["category"] = "style"
    save_candidates(data, "history", hist)

    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert "category 必须是" in capsys.readouterr().err


def test_finalize_needs_a_scan_first(history, tmp_path, capsys):
    root, _ = history
    assert bd.main(["--repo", str(root), "--data-dir", str(tmp_path / "data"), "--finalize"]) == bd.EXIT_ERROR
    assert "先不加 --finalize 运行一次" in capsys.readouterr().err


# -- pieces ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, expected",
    [
        ("server/modules/venue/service.ts", True),
        ("web/features/activity/components/venue-search-input.tsx", True),
        ("server/infra/config.ts", True),
        ("tests/contracts/venue.test.ts", False),
        ("web/features/x/__tests__/a.tsx", False),
        ("web/features/x/a.spec.ts", False),
        ("mini/src/pages/login/index.config.ts", False),
        ("mini/config/index.ts", False),
        ("server/types/express.d.ts", False),
        ("server/prisma/seed.ts", False),
        ("docs/prototypes/a.js", False),
        ("presentation2/assets/app.js", False),
        ("web/styles/app.scss", False),
        ("vitest.config.ts", False),
        ("src/orbit_forge/api/handlers.py", True),
        ("src/orbit_forge/__init__.py", True),
        ("tests/test_api_server.py", False),
        ("src/pkg/test_helpers.py", False),
        ("src/pkg/helpers_test.py", False),
        ("conftest.py", False),
    ],
)
def test_is_source(path, expected):
    assert bd.is_source(path) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", True),
        ("  });", True),
        ("  // a comment", True),
        ("   * jsdoc line", True),
        ("import { a } from './a';", True),
        ("} from './a';", True),
        ("  return total * 2;", False),
        ("  for (let i = 0; i <= n; i++) {", False),
    ],
)
def test_is_trivial(text, expected):
    assert bd.is_trivial(text) is expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("    # a comment", True),
        ("from orbit_forge.shared import clock", True),
        ("import json", True),
        ('    """Coordinates project tenancy."""', True),
        ("    '''", True),
        ("    )", True),
        ("        if step.attempt <= step.max_retries + 1:", False),
        ('    return {"items": items}', False),
    ],
)
def test_is_trivial_python(text, expected):
    assert bd.is_trivial(text, "src/pkg/mod.py") is expected


def test_a_hash_line_is_code_in_typescript():
    assert bd.is_trivial("  #count = 0;", "src/a.ts") is False
    assert bd.is_trivial("  #count = 0;", "src/a.py") is True


def test_insertion_anchors_skip_trivial_neighbours():
    lines = ["a = 1;", "}", "", "b = 2;", "c = 3;"]
    assert bd.insertion_anchors(lines, 3) == {1, 4}  # above: skip "" and "}"; below: line 4
    assert bd.insertion_anchors(lines, 0) == {1}  # insertion at the top: nothing above
    assert bd.insertion_anchors(lines, 5) == {5}  # at the end: nothing below


def test_cluster_groups_nearby_lines_and_prefers_removed():
    t = lambda line, kind="removed", file="a.ts": bd.Traced("c1", file, line, f"code{line}", kind)  # noqa: E731
    locs = bd.cluster([t(10), t(14, "anchor"), t(14), t(30), t(2, file="b.ts")])
    assert [(l["file"], l["start_line"], l["end_line"], l["kind"]) for l in locs] == [
        ("a.ts", 10, 14, "removed"),
        ("a.ts", 30, 30, "removed"),
        ("b.ts", 2, 2, "removed"),
    ]


@pytest.mark.parametrize(
    "subject, screen",
    [
        ("fix(venue): 修复 upsertVenues 返回值未使用导致计数不准确", "likely"),
        ("fix(web): prevent infinite loop in venue search input", "likely"),
        ("fix(server): show in-progress activities in activity list", "maybe"),
        ("fix(user): 修复 review 反馈 — 频率限制查询、竞态条件、冗余导出", "likely"),
        ("fix(activity): 修复 lint 错误 — 移除 any 类型和未使用变量", "maybe"),
        ("fix(web): add back button to coach profile page", "excluded"),
        ("fix(layout): 缩减底部导航栏上下 padding", "excluded"),
        ("fix(web-app/coaching): 补充 PrivateLessonBookingPage 的 CoachBriefHeader", "maybe"),
    ],
)
def test_screen_subject(subject, screen):
    assert bd.screen_subject(subject)[0] == screen


def test_assign_splits_is_a_third_and_keeps_earlier_assignments():
    samples = [{"id": f"s{i}", "split": ""} for i in range(9)]
    bd.assign_splits(samples, {}, 7, "history")
    first = {s["id"]: s["split"] for s in samples}
    assert Counter(first.values()) == {"train": 6, "test": 3}

    again = [{"id": f"s{i}", "split": ""} for i in range(9)]
    bd.assign_splits(again, {}, 7, "history")
    assert {s["id"]: s["split"] for s in again} == first  # same seed, same split

    grown = [{"id": f"s{i}", "split": ""} for i in range(12)]
    bd.assign_splits(grown, first, 7, "history")
    assert all(s["split"] == first[s["id"]] for s in grown[:9])
    assert Counter(s["split"] for s in grown) == {"train": 8, "test": 4}

    shrunk = [{"id": f"s{i}", "split": ""} for i in range(3)] + [{"id": "new", "split": ""}]
    bd.assign_splits(shrunk, {**first, "s0": "test", "s1": "test", "s2": "test"}, 7, "history")
    assert shrunk[-1]["split"] == "train"  # test is already over target: never move a sample, new ones go to train


def test_assign_splits_keeps_a_group_together():
    samples = [{"id": f"s{i}", "base": f"b{i // 2}", "split": ""} for i in range(12)]
    bd.assign_splits(samples, {}, 7, "injected", lambda s: s["base"])
    by_base: dict[str, set[str]] = {}
    for s in samples:
        by_base.setdefault(s["base"], set()).add(s["split"])
    assert all(len(splits) == 1 for splits in by_base.values())
    assert Counter(s["split"] for s in samples) == {"train": 8, "test": 4}

    later = [*samples, {"id": "s12", "base": "b0", "split": ""}]
    bd.assign_splits(later, {s["id"]: s["split"] for s in samples}, 7, "injected", lambda s: s["base"])
    assert later[-1]["split"] == samples[0]["split"]  # joins the split its commit already has


PY_RETRY = """def retry_allowed(attempt: int, max_retries: int) -> bool:
    # attempt is 1-based
    return attempt <= max_retries + 1


def label(n: int) -> str:
    return f"#{n}"
"""


@pytest.fixture
def py_history(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A Python repository: retry_allowed has an off-by-one that a later fix removes."""
    root = tmp_path / "pyrepo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "README.md").write_text("# py\n")
    commit(root, "chore: init")
    shas: dict[str, str] = {}
    (root / "src" / "pkg" / "retry.py").write_text(PY_RETRY)
    (root / "tests" / "test_retry.py").write_text("def test_ok():\n    pass\n")
    shas["retry"] = commit(root, "feat(runs): 重试判断")
    (root / "src" / "pkg" / "retry.py").write_text(PY_RETRY.replace("max_retries + 1", "max_retries"))
    (root / "tests" / "test_retry.py").write_text("def test_ok():\n    assert True\n")
    shas["fix"] = commit(root, "fix(runs): 修复重试次数上限越界")
    return root, shas


def test_scan_of_two_repositories_records_the_repo_of_each_candidate(history, py_history, tmp_path):
    ts_root, ts = history
    py_root, py = py_history
    data = tmp_path / "data"
    assert bd.main(["--repo", str(ts_root), str(py_root), "--data-dir", str(data), "-q"]) == 0

    hist = {c["fix"]["sha"]: c for c in candidates(data, "history")}
    assert hist[py["fix"]]["repo"] == str(py_root) and hist[ts["fix_sum"]]["repo"] == str(ts_root)
    assert hist[py["fix"]]["origin"]["sha"] == py["retry"]
    [bug] = hist[py["fix"]]["bugs"]
    assert [loc["code"] for loc in bug["locations"]] == [["3:     return attempt <= max_retries + 1"]]
    doc = json.loads((data / "candidates" / "history.json").read_text())
    assert set(doc["repo_heads"]) == {str(ts_root), str(py_root)}


def test_rescanning_one_repository_keeps_the_other_ones_candidates(history, py_history, tmp_path):
    ts_root, ts = history
    py_root, py = py_history
    data = tmp_path / "data"
    bd.main(["--repo", str(ts_root), str(py_root), "--data-dir", str(data), "-q"])
    cands = candidates(data, "history")
    for c in cands:
        if c["fix"]["sha"] == ts["fix_sum"]:
            c["keep"] = True
    save_candidates(data, "history", cands)

    assert bd.main(["--repo", str(py_root), "--data-dir", str(data), "-q"]) == 0
    hist = {c["fix"]["sha"]: c for c in candidates(data, "history")}
    assert set(hist) == {ts["fix_sum"], ts["fix_avg"], ts["fix_ui"], py["fix"]}
    assert hist[ts["fix_sum"]]["keep"] is True
    doc = json.loads((data / "candidates" / "history.json").read_text())
    assert set(doc["repo_heads"]) == {str(ts_root), str(py_root)}


def test_finalize_without_repo_uses_the_repo_of_each_candidate(history, py_history, tmp_path):
    ts_root, ts = history
    py_root, py = py_history
    data = tmp_path / "data"
    bd.main(["--repo", str(ts_root), str(py_root), "--data-dir", str(data), "-q"])
    keep_all(data, "history")
    keep_all(data, "clean")
    assert bd.main(["--data-dir", str(data), "--finalize", "-q"]) == 0
    samples = {s["commit"]: s for s in jsonl(data / "history.jsonl")}
    assert samples[py["retry"]]["repo"] == str(py_root)
    assert samples[py["retry"]]["subject"] == "feat(runs): 重试判断"
    assert samples[ts["calc"]]["repo"] == str(ts_root)


def test_finalize_needs_repo_for_candidates_without_one(history, tmp_path, capsys):
    root, _ = history
    data = tmp_path / "data"
    bd.main(["--repo", str(root), "--data-dir", str(data), "-q"])
    keep_all(data, "history")
    cands = candidates(data, "history")
    for c in cands:
        c.pop("repo")
    save_candidates(data, "history", cands)
    assert bd.main(["--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert "--repo" in capsys.readouterr().err
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == 0


def test_assign_splits_per_repository_gives_each_a_third(tmp_path):
    samples = [{"id": f"a{i}", "repo": "A", "split": ""} for i in range(6)]
    samples += [{"id": f"b{i}", "repo": "B", "split": ""} for i in range(3)]
    for repo in ("A", "B"):
        bd.assign_splits([s for s in samples if s["repo"] == repo], {}, 7, f"history:{repo}")
    assert Counter(s["split"] for s in samples if s["repo"] == "A") == {"train": 4, "test": 2}
    assert Counter(s["split"] for s in samples if s["repo"] == "B") == {"train": 2, "test": 1}


def test_parse_blame_line_porcelain():
    sha = "a" * 40
    text = (
        f"{sha} 12 3 1\nauthor X\nsummary feat: x\nfilename src/old.ts\n\t  return 1;\n"
        f"{sha} 13 4\nauthor X\nsummary feat: x\nfilename src/old.ts\n\t\tindented();\n"
    )
    out = bd.parse_blame(text)
    assert out[3] == bd.BlameLine(sha, 12, "src/old.ts", "  return 1;")
    assert out[4].code == "\tindented();"


def test_assign_splits_by_stratum_gives_each_stratum_its_third():
    # 6 samples without a logic bug, 6 with one, 6 with two
    samples = [{"id": f"s{i}", "split": "", "n": i // 6} for i in range(18)]
    bd.assign_splits(samples, {}, 7, "history:x", stratum=lambda s: s["n"])
    test = [s for s in samples if s["split"] == "test"]
    assert len(test) == 6
    assert Counter(s["n"] for s in test) == {0: 2, 1: 2, 2: 2}
    # a sample that already had a split keeps it
    again = [dict(s, split="") for s in samples]
    bd.assign_splits(again, {s["id"]: s["split"] for s in samples}, 99, "history:x", stratum=lambda s: s["n"])
    assert [s["split"] for s in again] == [s["split"] for s in samples]
