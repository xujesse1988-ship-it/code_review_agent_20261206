from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from conftest import git
from eval import build_dataset as bd
from eval import inject_bugs as ib

SERVICE_V1 = """export class ShopService {
  constructor(private repo: ShopRepository) {}

  async getOrder(id: string) {
    const order = await this.repo.findOrder(id);
    if (!order) {
      throw new AppError(404, 'NOT_FOUND', '订单不存在');
    }
    return order;
  }

  async listOrders(query: ListQuery) {
    const page = query.page ?? 1;
    const pageSize = query.pageSize ?? 20;
    if (pageSize > 100) return [];
    return this.repo.list(page - 1, pageSize);
  }
}
"""

# a later commit rewrites the listOrders guard, so blame splits listOrders across two commits
SERVICE_V2 = SERVICE_V1.replace("if (pageSize > 100) return [];", "if (pageSize >= 100) return [];")


def commit(root: Path, message: str) -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    return git(root, "rev-parse", "HEAD").strip()


@pytest.fixture
def shop(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "shop"
    (root / "server" / "modules" / "shop").mkdir(parents=True)
    (root / "tests" / "contracts" / "shop").mkdir(parents=True)
    (root / "node_modules").mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / ".gitignore").write_text("node_modules/\n")
    (root / "tests" / "contracts" / "shop" / "shop.test.ts").write_text("test('x', () => {});\n")
    shas = {"init": commit(root, "chore: init")}
    (root / "server" / "modules" / "shop" / "service.ts").write_text(SERVICE_V1)
    shas["service"] = commit(root, "feat(shop): orders")
    (root / "server" / "modules" / "shop" / "service.ts").write_text(SERVICE_V2)
    shas["limit"] = commit(root, "refactor(shop): page size limit")
    return root, shas


def workspace(shop: tuple[Path, dict[str, str]], tmp_path: Path) -> tuple[Path, str]:
    root, _ = shop
    workdir = tmp_path / "ws" / "shop"
    head = ib.ensure_workspace(root, workdir, lambda _: None)
    return workdir, head


# -- operators ------------------------------------------------------------------------------------


def mutants(op: str, text: str) -> list[tuple[int, list[str], list[str]]]:
    return [(m.start, m.original, m.replacement) for m in ib.generate("f.ts", text, [op])]


def test_off_by_one_flips_comparisons_and_drops_plus_minus_one():
    got = mutants("off_by_one", "if (a > 100) return;\nlist(page - 1);\nlog('a > b');\nskip: (q.page - 1) * size,\n")
    assert got == [
        (1, ["if (a > 100) return;"], ["if (a >= 100) return;"]),
        (2, ["list(page - 1);"], ["list(page);"]),
        (4, ["skip: (q.page - 1) * size,"], ["skip: q.page * size,"]),  # not "(q.page) * size"
    ]


def test_negate_condition_only_in_conditions_and_not_in_messages():
    text = "if (a === b && c) {\nconst x = a === b;\nthrow new AppError(400, 'X', a === b);\n"
    assert mutants("negate_condition", text) == [
        (1, ["if (a === b && c) {"], ["if (a !== b && c) {"]),
        (1, ["if (a === b && c) {"], ["if (a === b || c) {"]),
    ]


def test_missing_null_check_deletes_guards_on_missing_values_only():
    text = (
        "  if (!order) {\n    throw new AppError(404);\n  }\n"
        "  if (!TYPES.includes(t)) {\n    throw new AppError(400);\n  }\n"
        "  if (x == null) return;\n"
        "  if (!a) {\n    return 1;\n  } else {\n    return 2;\n  }\n"
        "  if (bio !== undefined) {\n    if (bio.length > 200) throw new AppError(400);\n  }\n"
    )
    got = mutants("missing_null_check", text)
    assert [(start, original) for start, original, _ in got] == [
        (1, ["  if (!order) {", "    throw new AppError(404);", "  }"]),
        (7, ["  if (x == null) return;"]),
    ]
    assert all(replacement == [] for _, _, replacement in got)


def test_unused_result_swaps_a_field_read_within_the_same_method():
    text = (
        "  async a(input: Input) {\n"
        "    other.bio;\n"
        "  }\n"
        "  async b(input: Input) {\n"
        "    check(input.bio);\n"
        "    const updated = await this.repo.update(input);\n"
        "    return { bio: updated.bio, nick: updated.nick, list: updated.map(f) };\n"
        "  }\n"
    )
    assert mutants("unused_result", text) == [
        (7, ["    return { bio: updated.bio, nick: updated.nick, list: updated.map(f) };"],
         ["    return { bio: input.bio, nick: updated.nick, list: updated.map(f) };"]),
    ]


def test_wrong_default():
    assert mutants("wrong_default", "a ?? 20;\nb || 0;\nc ?? true;\nd ?? 1;\n") == [
        (1, ["a ?? 20;"], ["a ?? 10;"]),
        (2, ["b || 0;"], ["b || 1;"]),
        (3, ["c ?? true;"], ["c ?? false;"]),
        (4, ["d ?? 1;"], ["d ?? 0;"]),
    ]


def test_apply_replaces_deletes_and_refuses_a_mismatch():
    assert ib.apply("a\nb\nc\n", 2, ["b"], ["B"]) == "a\nB\nc\n"
    assert ib.apply("a\r\nb\r\nc\r\n", 2, ["b"], ["B"]) == "a\r\nB\r\nc\r\n"
    assert ib.apply("a\nb\nc\n", 1, ["a", "b"], []) == "c\n"
    with pytest.raises(ValueError):
        ib.apply("a\nb\n", 1, ["b"], ["x"])


# -- transplant and commits -----------------------------------------------------------------------


def find(workdir: Path, head: str, op: str, line: str, blocked: set[str] = frozenset()):
    text = (workdir / "server/modules/shop/service.ts").read_text()
    m = next(m for m in ib.generate("server/modules/shop/service.ts", text, [op]) if m.original[0].strip() == line)
    return m, ib.find_transplant(workdir, head, m, 800, set(blocked))


def test_find_transplant_goes_to_the_commit_that_wrote_the_lines(shop, tmp_path):
    workdir, head = workspace(shop, tmp_path)
    _, shas = shop
    _, (t, _) = find(workdir, head, "wrong_default", "const pageSize = query.pageSize ?? 20;")
    assert (t.base, t.file, t.line) == (shas["service"], "server/modules/shop/service.ts", 14)
    _, (t, _) = find(workdir, head, "off_by_one", "if (pageSize >= 100) return [];")
    assert t.base == shas["limit"]
    _, (t, why) = find(workdir, head, "wrong_default", "const pageSize = query.pageSize ?? 20;", {shas["service"]})
    assert t is None and "用满" in why


def test_make_commit_copies_the_base_with_one_change_and_the_same_sha_each_time(shop, tmp_path):
    workdir, head = workspace(shop, tmp_path)
    _, shas = shop
    m, (t, _) = find(workdir, head, "wrong_default", "const pageSize = query.pageSize ?? 20;")
    args = (workdir, t.base, t.file, t.line, m.original, m.replacement, "refs/eval/injected/x")
    sha, content = ib.make_commit(*args)
    again, _ = ib.make_commit(*args)
    assert sha == again
    assert git(workdir, "rev-parse", "refs/eval/injected/x").strip() == sha
    assert git(workdir, "rev-parse", f"{sha}^").strip() == shas["init"]
    fmt = "%an %ae %aI %cI %B"
    assert git(workdir, "log", "-1", f"--format={fmt}", sha) == git(workdir, "log", "-1", f"--format={fmt}", t.base)
    diff = git(workdir, "diff", "-U0", t.base, sha)
    assert "-    const pageSize = query.pageSize ?? 20;" in diff
    assert "+    const pageSize = query.pageSize ?? 10;" in diff
    assert content.splitlines()[13] == "    const pageSize = query.pageSize ?? 10;"


# -- the run --------------------------------------------------------------------------------------


def fake_tests(killing: dict[str, str]):
    """A runner where a test fails when its line is missing from service.ts."""

    def run(workdir: Path, paths: list[str]) -> dict[str, str]:
        text = (workdir / "server/modules/shop/service.ts").read_text()
        return {f"t > {name}": ("passed" if line in text else "failed") for name, line in killing.items()}

    return run


def no_type_errors(workdir: Path) -> Counter[str]:
    return Counter()


def shop_profile(run, types=no_type_errors) -> ib.Profile:
    """smash_mate's targets and test layout, with fake tests and type checks."""
    sm = ib.PROFILES["smash_mate"]
    return ib.Profile(targets=sm.targets, tests_for=sm.tests_for, run=lambda wd, paths, env: run(wd, paths),
                      check_types=types)


def run_inject(workdir: Path, head: str, **kw) -> tuple[list[dict], Counter]:
    args = dict(operators=list(ib.OPERATORS), per_operator=2, max_attempts=10, max_diff_lines=800, seed=1,
                blocked=set(), used=Counter(), rejected=set(), cache={"head": head, "outcomes": {}},
                targets=ib.PROFILES["smash_mate"].targets, tests_for=ib.smash_mate_tests_for,
                check_types=no_type_errors, log=lambda _: None)
    args.update(kw)
    return ib.inject(workdir, head, **args)


def test_inject_keeps_only_mutants_the_tests_catch(shop, tmp_path, monkeypatch):
    workdir, head = workspace(shop, tmp_path)
    _, shas = shop
    run = fake_tests({"default page size": "pageSize ?? 20", "not found": "throw new AppError(404"})
    found, _ = run_inject(workdir, head, operators=["wrong_default", "missing_null_check"], run=run)
    assert [c["operator"] for c in found] == ["wrong_default", "missing_null_check"]  # two per commit

    monkeypatch.setattr(ib, "PER_BASE", 1)
    found, stats = run_inject(workdir, head, operators=["wrong_default", "missing_null_check"], run=run)
    assert [c["operator"] for c in found] == ["wrong_default"]  # both lie in shas["service"]
    assert stats[("missing_null_check", "not_transplantable")] == 1
    c = found[0]
    assert c["commit"]["base"] == shas["service"] and c["repo"] == str(workdir)
    assert c["verified"]["tests_failed"] == 1
    loc = c["bugs"][0]["locations"][0]
    shown = git(workdir, "show", f"{c['commit']['sha']}:{loc['file']}").splitlines()[loc["start_line"] - 1]
    assert loc["code"] == [f"{loc['start_line']}: {shown}"] and c["change"]["replacement"] == [shown]
    assert git(workdir, "status", "--porcelain", "--untracked-files=no") == ""  # the file was put back


def test_inject_drops_type_errors_and_survivors(shop, tmp_path):
    workdir, head = workspace(shop, tmp_path)

    def types(wd: Path) -> Counter[str]:
        text = (wd / "server/modules/shop/service.ts").read_text()
        return Counter() if "if (!order)" in text else Counter({"error TS18047: 'order' is possibly 'null'.": 1})

    found, stats = run_inject(workdir, head, operators=["missing_null_check", "off_by_one"],
                              run=fake_tests({"never fails": "export class"}), check_types=types)
    assert found == []
    assert stats[("missing_null_check", "type_error")] == 1
    assert stats[("off_by_one", "survived")] >= 1


def test_main_writes_candidates_finalize_uses_them_and_restore_rebuilds(shop, tmp_path, monkeypatch, capsys):
    root, shas = shop
    data = tmp_path / "data"
    for kind in ("history", "clean"):
        bd.write_candidates(data / "candidates" / f"{kind}.json", kind, [], shas["limit"])
    monkeypatch.setitem(ib.PROFILES, "shop", shop_profile(fake_tests({"size": "pageSize ?? 20"})))
    workdir = tmp_path / "ws" / "shop"
    argv = ["--repo", str(root), "--workdir", str(workdir), "--data-dir", str(data), "-q"]
    assert ib.main([*argv, "--operators", "wrong_default"]) == bd.EXIT_OK

    path = data / "candidates" / "injected.json"
    doc = json.loads(path.read_text())
    assert [c["operator"] for c in doc["candidates"]] == ["wrong_default"]
    doc["candidates"][0]["keep"] = True
    path.write_text(json.dumps(doc, ensure_ascii=False))
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_OK
    [sample] = [json.loads(ln) for ln in (data / "injected.jsonl").read_text().splitlines()]
    assert sample["commit"] == doc["candidates"][0]["commit"]["sha"]
    assert sample["base"] == shas["service"] and sample["bugs"][0]["operator"] == "wrong_default"

    fresh = tmp_path / "ws2" / "shop"
    assert ib.main(["--repo", str(root), "--workdir", str(fresh), "--data-dir", str(data), "-q", "--restore"]) == 0
    assert git(fresh, "rev-parse", doc["candidates"][0]["commit"]["ref"]).strip() == sample["commit"]


def test_finalize_reports_a_missing_workspace(shop, tmp_path, capsys):
    root, shas = shop
    data = tmp_path / "data"
    for kind in ("history", "clean"):
        bd.write_candidates(data / "candidates" / f"{kind}.json", kind, [], shas["limit"])
    cand = {
        "id": "inject-abc", "keep": True, "operator": "off_by_one", "repo": str(tmp_path / "gone"),
        "commit": {"sha": shas["service"], "base": shas["service"]}, "paths": ["server/modules/shop/service.ts"],
        "bugs": [{"category": "logic", "description": "x",
                  "locations": [{"file": "server/modules/shop/service.ts", "start_line": 1, "end_line": 1}]}],
    }
    bd.write_candidates(data / "candidates" / "injected.json", "injected", [cand], shas["limit"])
    assert bd.main(["--repo", str(root), "--data-dir", str(data), "--finalize", "-q"]) == bd.EXIT_ERROR
    assert "--restore" in capsys.readouterr().err
    assert not (data / "injected.jsonl").exists()


def test_used_commits_skips_rejected_and_excluded_candidates(tmp_path):
    data = tmp_path / "data"
    history = [
        {"id": "a", "keep": True, "screen": "likely", "origin": {"sha": "a" * 40}},
        {"id": "b", "keep": False, "screen": "likely", "origin": {"sha": "b" * 40}},
        {"id": "c", "keep": None, "screen": "excluded", "origin": {"sha": "c" * 40}},
        {"id": "d", "keep": None, "screen": "maybe", "origin": {"sha": "d" * 40}},
    ]
    bd.write_candidates(data / "candidates" / "history.json", "history", history, "h")
    bd.write_candidates(data / "candidates" / "clean.json", "clean", [{"id": "e", "commit": {"sha": "e" * 40}}], "h")
    assert ib.used_commits(data) == {"a" * 40, "d" * 40, "e" * 40}


def test_a_rerun_uses_cached_outcomes_and_replaces_rejected_candidates(shop, tmp_path, monkeypatch):
    root, shas = shop
    data = tmp_path / "data"
    calls = []

    def run(wd: Path, paths: list[str]) -> dict[str, str]:
        calls.append(paths)
        return fake_tests({"page": "query.page ?? 1", "size": "pageSize ?? 20"})(wd, paths)

    monkeypatch.setitem(ib.PROFILES, "shop", shop_profile(run))
    monkeypatch.setattr(ib, "PER_BASE", 1)
    argv = ["--repo", str(root), "--workdir", str(tmp_path / "ws" / "shop"), "--data-dir", str(data), "-q",
            "--operators", "wrong_default"]
    assert ib.main(argv) == bd.EXIT_OK
    path = data / "candidates" / "injected.json"
    first = json.loads(path.read_text())["candidates"]
    assert len(first) == 1  # both mutants are in the same commit: one sample per commit
    tried = len(calls)

    assert ib.main(argv) == bd.EXIT_OK
    assert len(calls) == tried  # nothing tested again, not even the baseline
    assert json.loads(path.read_text())["candidates"] == first

    doc = json.loads(path.read_text())
    doc["candidates"][0].update(keep=False, note="改动等价")
    path.write_text(json.dumps(doc, ensure_ascii=False))
    assert ib.main(argv) == bd.EXIT_OK
    after = json.loads(path.read_text())["candidates"]
    assert [c["keep"] for c in after] == [None, False]
    assert after[0]["id"] != first[0]["id"] and after[1]["note"] == "改动等价"

    workdir = tmp_path / "ws" / "shop"
    git(workdir, "update-ref", "refs/eval/injected/stale", shas["service"])
    assert ib.main(argv) == bd.EXIT_OK
    refs = set(git(workdir, "for-each-ref", "--format=%(refname)", "refs/eval/injected/").split())
    assert refs == {c["commit"]["ref"] for c in after}  # the stale one is gone, the rejected one stays


def test_a_run_with_some_operators_keeps_the_candidates_of_the_others(shop, tmp_path, monkeypatch):
    root, _ = shop
    data = tmp_path / "data"
    monkeypatch.setitem(ib.PROFILES, "shop", shop_profile(fake_tests({"limit": "pageSize >= 100"})))
    argv = ["--repo", str(root), "--workdir", str(tmp_path / "ws" / "shop"), "--data-dir", str(data), "-q"]
    assert ib.main([*argv, "--operators", "off_by_one"]) == bd.EXIT_OK
    assert ib.main([*argv, "--operators", "wrong_default"]) == bd.EXIT_OK
    kept = json.loads((data / "candidates" / "injected.json").read_text())["candidates"]
    assert [c["operator"] for c in kept] == ["off_by_one"]


# -- profiles and several repositories ------------------------------------------------------------


def test_a_repository_without_a_profile_is_refused(shop, tmp_path, capsys):
    root, _ = shop
    argv = ["--repo", str(root), "--workdir", str(tmp_path / "ws" / "shop"), "--data-dir", str(tmp_path / "d"), "-q"]
    assert ib.main(argv) == bd.EXIT_ERROR
    assert "--profile" in capsys.readouterr().err


def test_target_patterns_cross_directories(tmp_path):
    root = tmp_path / "r"
    for path in ("server/app.ts", "server/modules/wallet/holds.ts", "server/db/schema.ts", "client/stores/a.ts",
                 "tests/wallet.test.ts"):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("export {};\n")
    git(root, "init", "-q", "-b", "main")
    commit(root, "init")
    harbor = ib.PROFILES["harbor_ledger"]
    assert ib.target_files(root, harbor.targets) == ["client/stores/a.ts", "server/app.ts",
                                                     "server/modules/wallet/holds.ts"]
    assert harbor.tests_for(root, "server/app.ts") == ["tests/wallet.test.ts"]


def test_repositories_share_injected_json(shop, tmp_path, monkeypatch):
    root, _ = shop
    mall = tmp_path / "mall"
    (mall / "server" / "modules" / "mall").mkdir(parents=True)
    git(mall, "init", "-q", "-b", "main")
    (mall / "README.md").write_text("# mall\n")
    commit(mall, "chore: init")
    (mall / "server" / "modules" / "mall" / "service.ts").write_text(SERVICE_V1.replace("Shop", "Mall"))
    commit(mall, "feat(mall): orders")

    def run(wd: Path, paths: list[str]) -> dict[str, str]:
        text = "".join(p.read_text() for p in wd.glob("server/modules/*/service.ts"))
        return {"t > size": "passed" if "pageSize ?? 20" in text else "failed"}

    monkeypatch.setitem(ib.PROFILES, "shop", shop_profile(run))
    data = tmp_path / "data"
    for name, src in (("shop", root), ("mall", mall)):
        argv = ["--repo", str(src), "--workdir", str(tmp_path / "ws" / name), "--data-dir", str(data), "-q",
                "--profile", "shop", "--operators", "wrong_default"]
        assert ib.main(argv) == bd.EXIT_OK
    path = data / "candidates" / "injected.json"
    doc = json.loads(path.read_text())
    by_repo = Counter(Path(c["repo"]).name for c in doc["candidates"])
    assert by_repo == {"shop": 1, "mall": 1}
    assert {Path(r).name for r in doc["repo_heads"]} == {"shop", "mall"}

    # running one repository again leaves the other's candidates and decisions alone
    for c in doc["candidates"]:
        c["keep"] = Path(c["repo"]).name == "mall"
    path.write_text(json.dumps(doc, ensure_ascii=False))
    argv = ["--repo", str(root), "--workdir", str(tmp_path / "ws" / "shop"), "--data-dir", str(data), "-q",
            "--profile", "shop", "--operators", "wrong_default"]
    assert ib.main(argv) == bd.EXIT_OK
    after = json.loads(path.read_text())["candidates"]
    assert sorted(after, key=lambda c: c["id"]) == sorted(doc["candidates"], key=lambda c: c["id"])

    # a fresh workspace gets back only its own repository's commits (mall's are not in shop)
    fresh = tmp_path / "ws2" / "shop"
    assert ib.main(["--repo", str(root), "--workdir", str(fresh), "--data-dir", str(data), "-q",
                    "--profile", "shop", "--restore"]) == bd.EXIT_OK
    shop_ref = next(c["commit"]["ref"] for c in doc["candidates"] if Path(c["repo"]).name == "shop")
    assert git(fresh, "for-each-ref", "--format=%(refname)", ib.REF_PREFIX).split() == [shop_ref]


RETRY = """def retry_allowed(attempt: int, max_retries: int = 3) -> bool:
    if attempt is None:
        raise ValueError("attempt")
    return attempt <= max_retries
"""

RETRY_TEST = """import unittest

from orbit_forge.retry import retry_allowed


class RetryTests(unittest.TestCase):
    def test_the_last_retry_is_allowed(self):
        self.assertTrue(retry_allowed(3))

    def test_no_retry_beyond_the_limit(self):
        self.assertFalse(retry_allowed(4))
"""


def test_python_profile_runs_unittest_on_real_mutants(tmp_path):
    root = tmp_path / "src_repos" / "orbit_forge"
    (root / "src" / "orbit_forge").mkdir(parents=True)
    (root / "tests").mkdir()
    git(root, "init", "-q", "-b", "main")
    (root / "README.md").write_text("# orbit\n")
    commit(root, "chore: init")
    (root / "src" / "orbit_forge" / "__init__.py").write_text("")
    (root / "src" / "orbit_forge" / "retry.py").write_text(RETRY)
    (root / "tests" / "test_retry.py").write_text(RETRY_TEST)
    feat = commit(root, "feat(runs): 重试上限")

    data = tmp_path / "data"
    workdir = tmp_path / "ws" / "orbit_forge"
    argv = ["--repo", str(root), "--workdir", str(workdir), "--data-dir", str(data), "-q",
            "--operators", "off_by_one,wrong_default,missing_null_check"]
    assert ib.main(argv) == bd.EXIT_OK
    cands = {c["operator"]: c for c in json.loads((data / "candidates" / "injected.json").read_text())["candidates"]}
    # off_by_one and wrong_default break a test; the None guard is not tested, so it survives
    assert set(cands) == {"off_by_one", "wrong_default"}
    c = cands["off_by_one"]
    assert c["commit"]["base"] == feat and c["paths"] == ["src/orbit_forge/retry.py"]
    assert c["change"]["replacement"] == ["    return attempt < max_retries"]
    assert c["verified"]["failed_examples"] == ["tests.test_retry.RetryTests.test_the_last_retry_is_allowed"]
    assert c["verified"]["tests_run"] == 2
    assert git(workdir, "status", "--porcelain") == ""  # no __pycache__ either
