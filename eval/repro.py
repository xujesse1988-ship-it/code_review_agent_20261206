"""Run a reproduction test for a finding, on the commit the finding was reported against.

Design doc docs/eval-v2-design.md, "标签"::

    uv run python -m eval.repro eval/data/v2/repro/history-48a5180/scope-guard.test.ts
    uv run python -m eval.repro eval/data/v2/repro/clean-1a2b3c4/test_masking.py \\
        --result eval/results/<文件>.json --finding 2

A finding that matches no gold bug is labelled by a test written from its failure_scenario: the
test asserts the behaviour the finding says is broken. The test lives in
``<dataset dir>/repro/<sample id>/``, and the sample, read from that dataset, names the repository
and the commit. The commit's tree is exported to a temporary directory (the repository is not
touched), the test is copied into its ``tests/`` directory and run there with the repository's own
runner (eval.testrun): ``node --test`` for ``.ts``, unittest with ``src`` on the path for ``.py``.

- The test fails: the failure the finding describes happens. Label ``real``.
- The test passes: it does not happen. Label ``false``.
- The test file does not load (syntax or import error), or holds no test: no verdict; fix the test.

With ``--result`` and ``--finding`` the verdict is written to that finding of the sample's record
(``label`` and ``repro``, the test's path); run ``python -m eval.run --score`` afterwards. A finding
for which no test can be written is labelled ``unclear`` by hand.

Exit codes: 0 the test passes (false), 1 it fails (real), 2 no verdict.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from review_agent.repo import GitError

from .build_dataset import PROJECT_ROOT, DataError, read_jsonl
from .run import DATASETS, load_result, run_key, sample_root, save
from .testrun import TestRun, is_node_test, run_tests

EXIT_FALSE, EXIT_REAL, EXIT_NO_VERDICT = 0, 1, 2
REPRO_DIR = "repro"


def find_sample(data_dir: Path, sample_id: str) -> dict[str, Any]:
    for name in DATASETS:
        for s in read_jsonl(data_dir / f"{name}.jsonl"):
            if s.get("id") == sample_id:
                return s
    raise DataError(f"{data_dir} 的数据集里没有样本 {sample_id}")


def where_from_path(test: Path) -> tuple[Path, str]:
    """(dataset dir, sample id) for a test at ``<dataset dir>/repro/<sample id>/<file>``."""
    sample_dir = test.resolve().parent
    if sample_dir.parent.name != REPRO_DIR:
        raise DataError(f"{test} 不在 <数据集目录>/{REPRO_DIR}/<样本 id>/ 下；用 --dataset 和 --sample 指明")
    return sample_dir.parent.parent, sample_dir.name


def export_commit(root: Path, commit: str, dest: Path) -> None:
    """The commit's tree, as files in ``dest``; the repository's working tree is not used."""
    proc = subprocess.run(["git", "-C", str(root), "archive", "--format=tar", commit],
                          capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise GitError(proc.stderr.decode("utf-8", "replace").strip() or "git archive 失败")
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        tar.extractall(dest, filter="data")


def run_repro(test: Path, root: Path, commit: str) -> TestRun:
    if not (is_node_test(test.name) or test.suffix == ".py"):
        raise DataError(f"不认识的测试文件类型：{test.name}（支持 .ts/.js/.mjs 和 .py）")
    with tempfile.TemporaryDirectory(prefix="repro-") as tmp:
        tree = Path(tmp)
        export_commit(root, commit, tree)
        target = tree / "tests" / test.name
        if target.exists():
            raise DataError(f"提交里已经有 tests/{test.name}，给复现测试换个文件名")
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(test, target)
        return run_tests(tree, [f"tests/{test.name}"])


def verdict(run: TestRun) -> tuple[int, str]:
    if run.load_failures:
        return EXIT_NO_VERDICT, "测试文件没能加载（语法或导入错误，或在测试之外崩溃），没有结论；改好测试再跑"
    if not run.status:
        return EXIT_NO_VERDICT, "没有找到任何测试，没有结论"
    if run.failed:
        return EXIT_REAL, "测试失败：发现说的失败确实会发生 → real"
    return EXIT_FALSE, "测试通过：发现说的失败没有发生 → false"


def write_label(result: Path, sample_id: str, run: int, index: int, label: str, test: Path) -> None:
    doc = load_result(result)
    record = next((r for r in doc["samples"] if run_key(r) == (sample_id, run)), None)
    if record is None:
        raise DataError(f"{result} 里没有 {sample_id} 的第 {run} 次审查")
    if not 0 <= index < len(record["findings"]):
        raise DataError(f"{sample_id} 第 {run} 次审查只有 {len(record['findings'])} 条 finding，没有 findings[{index}]")
    try:
        repro = str(test.resolve().relative_to(PROJECT_ROOT))
    except ValueError as exc:
        raise DataError(f"复现测试要放在本项目里（{PROJECT_ROOT}），才能记进结果文件") from exc
    record["findings"][index].update(label=label, repro=repro)
    save(result, doc)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m eval.repro",
        description="在发现所针对的提交上运行它的复现测试：测试失败 → real，测试通过 → false。",
    )
    p.add_argument("test", type=Path, help="复现测试，放在 <数据集目录>/repro/<样本 id>/ 下")
    p.add_argument("--dataset", type=Path, help="数据集目录；默认从测试的路径推出")
    p.add_argument("--sample", help="样本 id；默认是测试所在目录的名字")
    p.add_argument("--result", type=Path, help="把结论写进这个结果文件（需要同时给 --finding）")
    p.add_argument("--finding", type=int, metavar="N", help="结果文件里这个样本的 findings[N]")
    p.add_argument("--run", type=int, default=1, metavar="K", help="样本跑了几次时，写进第 K 次，默认 1")
    p.add_argument("-v", "--verbose", action="store_true", help="同时显示测试运行器的输出")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if (args.result is None) != (args.finding is None):
            raise DataError("--result 和 --finding 要一起给")
        if not args.test.is_file():
            raise DataError(f"找不到测试文件 {args.test}")
        data_dir, sample_id = where_from_path(args.test) if not (args.dataset and args.sample) else (None, None)
        data_dir = args.dataset or data_dir
        sample_id = args.sample or sample_id
        sample = find_sample(data_dir, sample_id)
        root = sample_root(sample, None)
        run = run_repro(args.test, root, sample["commit"])
    except (DataError, GitError, ValueError, RuntimeError, subprocess.SubprocessError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_NO_VERDICT

    code, summary = verdict(run)
    print(f"{sample_id}（{sample['commit'][:10]}，{root}）：{args.test.name}")
    for key in run.load_failures + run.failed:
        print(f"  ✖ {key}")
        for line in run.messages.get(key, "").splitlines()[:12]:
            print(f"      {line}")
    passed = sum(1 for v in run.status.values() if v == "passed")
    print(f"  {len(run.status)} 个测试，通过 {passed}")
    if args.verbose or (code == EXIT_NO_VERDICT and not run.messages):
        print(run.output)
    print(summary)
    if args.result is not None and code != EXIT_NO_VERDICT:
        label = "real" if code == EXIT_REAL else "false"
        try:
            write_label(args.result, sample_id, args.run, args.finding, label, args.test)
        except DataError as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return EXIT_NO_VERDICT
        print(f"已在 {args.result} 里把 {sample_id} findings[{args.finding}] 标为 {label}。"
              f"再运行 python -m eval.run --score {args.result}")
    return code


if __name__ == "__main__":
    sys.exit(main())
