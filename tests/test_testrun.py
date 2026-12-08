from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from eval import testrun


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_node_names_tests_by_file_and_suite_and_marks_files_that_do_not_load(tmp_path: Path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "a.test.ts").write_text(
        "import { describe, test } from 'node:test';\nimport assert from 'node:assert/strict';\n"
        "describe('wallet', () => {\n"
        "  test('debits', () => { assert.equal(1, 1); });\n"
        "  test('refuses overdraft', () => { assert.equal(1, 2); });\n"
        "});\n"
        "test.skip('later', () => {});\n")
    (tmp_path / "tests" / "b.test.ts").write_text("import { x } from '../server/missing.ts';\n")
    run = testrun.run_tests(tmp_path, ["tests/a.test.ts", "tests/b.test.ts"])
    assert run.status == {
        "tests/a.test.ts > wallet > debits": "passed",
        "tests/a.test.ts > wallet > refuses overdraft": "failed",
        "tests/a.test.ts > later": "skipped",
        "tests/b.test.ts (加载失败)": "failed",
    }
    assert run.failed == ["tests/a.test.ts > wallet > refuses overdraft"]
    assert run.load_failures == ["tests/b.test.ts (加载失败)"]
    assert "1 !== 2" in run.messages["tests/a.test.ts > wallet > refuses overdraft"]


def test_unittest_ids_errors_and_modules_that_do_not_load(tmp_path: Path):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "__init__.py").write_text("def half(n):\n    return n // 2\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text(
        "import unittest\nfrom pkg import half\n\n"
        "class T(unittest.TestCase):\n"
        "    def test_half(self):\n        self.assertEqual(half(4), 2)\n"
        "    def test_wrong(self):\n        self.assertEqual(half(5), 3)\n"
        "    def test_crash(self):\n        half(None)\n"
        "    @unittest.skip('later')\n    def test_skip(self):\n        pass\n")
    (tmp_path / "tests" / "test_b.py").write_text("import pkg.missing\n")
    run = testrun.run_tests(tmp_path, ["tests/test_a.py", "tests/test_b.py"])
    assert run.status == {
        "tests.test_a.T.test_half": "passed",
        "tests.test_a.T.test_wrong": "failed",
        "tests.test_a.T.test_crash": "failed",  # an exception in the code under test is a failure
        "tests.test_a.T.test_skip": "skipped",
        "tests.test_b (加载失败)": "failed",
    }
    assert run.load_failures == ["tests.test_b (加载失败)"]
    assert "TypeError" in run.messages["tests.test_a.T.test_crash"]
    assert not list(tmp_path.rglob("__pycache__"))


def test_one_language_per_run(tmp_path: Path):
    with pytest.raises(ValueError):
        testrun.run_tests(tmp_path, ["tests/a.test.ts", "tests/test_b.py"])
