"""Run a repository's tests and report each one's result, for eval.inject_bugs and eval.repro.

Two runners, chosen by the test file's suffix:

- ``node --test`` (TypeScript and JavaScript, harbor_ledger), read through its junit reporter;
- ``unittest`` (Python, orbit_forge), through a small runner that writes JSON.

Keys are ``<file> > <test name>`` for node and the unittest id for Python. A test file that could
not load (a syntax or import error, or a crash outside any test) gets the key ``<file> (加载失败)``:
such a failure says nothing about the behaviour under test. Statuses are passed, failed, skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

NODE = "node"
PYTHON = "python3"
TIMEOUT_SECONDS = 600
LOAD_FAILED = " (加载失败)"
NODE_SUFFIXES = (".ts", ".mts", ".js", ".mjs")
MESSAGE_CHARS = 800

# Runs unittest on the named modules (or discovers tests/test_*.py) and writes {id: [status, message]}.
_UNITTEST_RUNNER = r"""
import json, sys, unittest
out, names = sys.argv[1], sys.argv[2:]
loader = unittest.TestLoader()
suite = loader.loadTestsFromNames(names) if names else loader.discover("tests", pattern="test_*.py", top_level_dir=".")
LOAD = " (加载失败)"
# a module that fails to import is named by its last part; give back the name that was asked for
ASKED = {n.rsplit(".", 1)[-1]: n for n in names}

class Result(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.found = {}

    def key(self, test):
        if isinstance(test, unittest.loader._FailedTest):
            return ASKED.get(test._testMethodName, test._testMethodName) + LOAD
        if type(test).__name__ == "_ErrorHolder":
            return test.description + LOAD
        return test.id()

    def put(self, test, status, err=None):
        k = self.key(test)
        if self.found.get(k, ["passed"])[0] == "failed":
            return
        self.found[k] = [status, self._exc_info_to_string(err, test)[-800:] if err else ""]

    def addSuccess(self, test): self.put(test, "passed")
    def addFailure(self, test, err): self.put(test, "failed", err)
    def addError(self, test, err): self.put(test, "failed", err)
    def addSkip(self, test, reason): self.put(test, "skipped")
    def addExpectedFailure(self, test, err): self.put(test, "passed")
    def addUnexpectedSuccess(self, test): self.put(test, "failed")
    def addSubTest(self, test, subtest, err):
        if err is not None:
            self.put(test, "failed", err)

result = Result()
suite.run(result)
with open(out, "w", encoding="utf-8") as f:
    json.dump(result.found, f, ensure_ascii=False)
"""


@dataclass
class TestRun:
    status: dict[str, str] = field(default_factory=dict)  # key -> passed / failed / skipped
    messages: dict[str, str] = field(default_factory=dict)  # key -> why it failed
    output: str = ""  # the runner's own stdout and stderr, for when nothing else explains a failure

    @property
    def load_failures(self) -> list[str]:
        return sorted(k for k, v in self.status.items() if k.endswith(LOAD_FAILED) and v != "passed")

    @property
    def failed(self) -> list[str]:
        return sorted(k for k, v in self.status.items() if v == "failed" and not k.endswith(LOAD_FAILED))


def is_node_test(path: str) -> bool:
    return path.endswith(NODE_SUFFIXES)


def run_tests(workdir: Path, files: list[str], *, env: dict[str, str] | None = None) -> TestRun:
    """Run ``files`` (paths relative to ``workdir``), all with the runner their suffix names."""
    kinds = {is_node_test(f) for f in files}
    if len(kinds) != 1:
        raise ValueError("要一起运行的测试文件需要是同一种语言" if files else "没有测试文件")
    return node_tests(workdir, files, env=env) if kinds.pop() else python_tests(workdir, files, env=env)


def node_tests(workdir: Path, files: list[str], *, env: dict[str, str] | None = None) -> TestRun:
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        proc = subprocess.run(
            [NODE, "--test", "--test-reporter=junit", f"--test-reporter-destination={report}", *files],
            cwd=workdir, env={**os.environ, **(env or {})}, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
        if not report.exists() or not report.read_text(encoding="utf-8").strip():
            raise RuntimeError(f"node --test 没有生成报告：{(proc.stderr or proc.stdout)[-500:]}")
        root = ET.parse(report).getroot()
    run = TestRun(output=(proc.stdout + proc.stderr)[-4000:])
    _walk_junit(root, [], workdir, run)
    return run


def _walk_junit(node: ET.Element, suites: list[str], workdir: Path, run: TestRun) -> None:
    for child in node:
        if child.tag == "testsuite":
            _walk_junit(child, [*suites, child.get("name", "")], workdir, run)
        elif child.tag == "testcase":
            name = child.get("name", "")
            file = child.get("file", "")
            rel = os.path.relpath(file, workdir) if file else ""
            failure = child.find("failure")
            skipped = child.find("skipped")
            status = "failed" if failure is not None else "skipped" if skipped is not None else "passed"
            # a test named after its own file is node reporting that the file did not load or crashed
            if not suites and rel and PurePosixPath(name) == PurePosixPath(rel):
                key = rel + LOAD_FAILED
            else:
                key = f"{rel} > " + " > ".join([*suites, name]) if rel else " > ".join([*suites, name])
            run.status[key] = status
            if failure is not None:
                run.messages[key] = (failure.get("message", "") + "\n" + (failure.text or "")).strip()[:MESSAGE_CHARS]


def python_tests(workdir: Path, files: list[str], *, env: dict[str, str] | None = None) -> TestRun:
    """``files`` like tests/test_x.py; none means every tests/test_*.py. ``src`` is on the path."""
    modules = [str(PurePosixPath(f).with_suffix("")).replace("/", ".") for f in files]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        base = {**os.environ, "PYTHONPATH": "src", "PYTHONDONTWRITEBYTECODE": "1"}
        proc = subprocess.run(
            [PYTHON, "-c", _UNITTEST_RUNNER, str(out), *modules],
            cwd=workdir, env={**base, **(env or {})}, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
        )
        if not out.exists():
            raise RuntimeError(f"unittest 没有生成结果：{(proc.stderr or proc.stdout)[-500:]}")
        found = json.loads(out.read_text(encoding="utf-8"))
    run = TestRun(output=(proc.stdout + proc.stderr)[-4000:])
    for key, (status, message) in found.items():
        run.status[key] = status
        if message:
            run.messages[key] = message
    return run
