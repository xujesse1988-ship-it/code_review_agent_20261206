from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from conftest import git
from eval import repro
from eval import run as er

# refund() caps a refund at the paid amount but forgets what was refunded before
REFUNDS = """def refundable(paid: int, refunded: int, amount: int) -> bool:
    return 0 < amount <= paid
"""

FAILS = """import unittest
from pkg.refunds import refundable


class RefundTests(unittest.TestCase):
    def test_second_refund_cannot_exceed_what_is_left(self):
        self.assertFalse(refundable(paid=100, refunded=80, amount=50))
"""

PASSES = FAILS.replace("refunded=80, amount=50", "refunded=0, amount=50").replace("assertFalse", "assertTrue")
BROKEN = FAILS.replace("from pkg.refunds", "from pkg.nowhere")


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path, str]:
    """A Python repository with one commit, and a dataset dir whose history sample reviews it."""
    root = tmp_path / "repo"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "src" / "pkg" / "__init__.py").write_text("")
    (root / "src" / "pkg" / "refunds.py").write_text(REFUNDS)
    (root / "tests" / "__init__.py").write_text("")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "feat(invoice): 退款")
    sha = git(root, "rev-parse", "HEAD").strip()
    data = tmp_path / "data"
    data.mkdir()
    sample = {"id": "history-abc1234", "dataset": "history", "split": "train", "commit": sha,
              "paths": ["src/pkg/refunds.py"], "bugs": [], "repo": str(root)}
    (data / "history.jsonl").write_text(json.dumps(sample) + "\n")
    return root, data, sha


def write_test(data: Path, name: str, text: str) -> Path:
    path = data / "repro" / "history-abc1234" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_failing_test_means_real(setup, capsys):
    root, data, _ = setup
    test = write_test(data, "test_cumulative_refund.py", FAILS)
    assert repro.main([str(test)]) == repro.EXIT_REAL
    out = capsys.readouterr().out
    assert "→ real" in out and "test_second_refund_cannot_exceed_what_is_left" in out and "AssertionError" in out
    assert git(root, "status", "--porcelain") == ""  # the repository was not touched


def test_a_passing_test_means_false(setup, capsys):
    _, data, _ = setup
    test = write_test(data, "test_first_refund.py", PASSES)
    assert repro.main([str(test)]) == repro.EXIT_FALSE
    assert "→ false" in capsys.readouterr().out


def test_a_test_that_does_not_load_gives_no_verdict(setup, capsys):
    _, data, _ = setup
    test = write_test(data, "test_broken.py", BROKEN)
    assert repro.main([str(test)]) == repro.EXIT_NO_VERDICT
    assert "没能加载" in capsys.readouterr().out


def test_the_verdict_is_written_into_the_result_file(setup, tmp_path, monkeypatch, capsys):
    _, data, sha = setup
    monkeypatch.setattr(repro, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(er, "PROJECT_ROOT", tmp_path)
    finding = {"file": "src/pkg/refunds.py", "line": 2, "summary": "累计退款", "stage": "reported", "label": None}
    record = {"id": "history-abc1234", "run": 1, "findings": [dict(finding), dict(finding)]}
    result = tmp_path / "results" / "r.json"
    result.parent.mkdir()
    result.write_text(json.dumps({"version": er.RESULT_VERSION, "config": {}, "samples": [record]}))

    test = write_test(data, "test_cumulative_refund.py", FAILS)
    assert repro.main([str(test), "--result", str(result), "--finding", "1"]) == repro.EXIT_REAL
    [rec] = json.loads(result.read_text())["samples"]
    assert rec["findings"][0]["label"] is None
    assert rec["findings"][1]["label"] == "real"
    assert rec["findings"][1]["repro"] == "data/repro/history-abc1234/test_cumulative_refund.py"
    assert er.label_problems({"config": {}, "samples": [{**rec, "judgments": []}]}) == []

    assert repro.main([str(test), "--result", str(result), "--finding", "5"]) == repro.EXIT_NO_VERDICT
    assert "没有 findings[5]" in capsys.readouterr().err


def test_a_test_outside_the_repro_layout_needs_dataset_and_sample(setup, tmp_path, capsys):
    _, data, _ = setup
    test = tmp_path / "test_loose.py"
    test.write_text(PASSES)
    assert repro.main([str(test)]) == repro.EXIT_NO_VERDICT
    assert "--dataset 和 --sample" in capsys.readouterr().err
    assert repro.main([str(test), "--dataset", str(data), "--sample", "history-abc1234"]) == repro.EXIT_FALSE


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_typescript_test_runs_with_node(tmp_path, capsys):
    root = tmp_path / "repo"
    (root / "server").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "server" / "tiers.ts").write_text(
        "export function unitsInTier(total: number, from: number): number {\n  return total - from;\n}\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "feat(pricing): 阶梯")
    sha = git(root, "rev-parse", "HEAD").strip()
    data = tmp_path / "data"
    data.mkdir()
    (data / "clean.jsonl").write_text(json.dumps(
        {"id": "clean-def5678", "dataset": "clean", "split": "train", "commit": sha, "paths": [], "bugs": [],
         "repo": str(root)}) + "\n")
    test = data / "repro" / "clean-def5678" / "tiers-inclusive.test.ts"
    test.parent.mkdir(parents=True)
    test.write_text(
        "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
        "import { unitsInTier } from '../server/tiers.ts';\n\n"
        "test('tiers are 1-based and inclusive', () => {\n  assert.equal(unitsInTier(1000, 1), 1000);\n});\n")
    assert repro.main([str(test)]) == repro.EXIT_REAL
    assert "tiers are 1-based and inclusive" in capsys.readouterr().out
