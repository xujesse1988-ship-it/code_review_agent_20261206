from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from conftest import FakeLLM, git, tool_turn
from eval import run as er
from review_agent.llm import LLMError
from review_agent.prompts import DEDUPE_SYSTEM, LENS_NAMES, REVIEWER_SYSTEM, VERIFIER_SYSTEM
from test_pipeline import lens_of


def _sample(sid: str, dataset: str, commit: str, bugs: list[dict], **extra) -> dict:
    return {"id": sid, "dataset": dataset, "split": "train", "commit": commit, "date": "2026-04-01",
            "subject": "s", "diff_lines": 10, "paths": ["src/calc.ts"], "bugs": bugs, **extra}


def _bug(bid: str, start: int, end: int, description: str, **extra) -> dict:
    return {"id": bid, "category": "logic", "description": description,
            "locations": [{"file": "src/calc.ts", "start_line": start, "end_line": end, "code": [f"{start}: ..."]}],
            **extra}


@pytest.fixture
def data(repo: Path, tmp_path: Path) -> Path:
    """history and injected samples on the buggy commit, a clean sample on the first commit."""
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", str(repo), str(clone))
    head, first = git(repo, "rev-parse", "HEAD").strip(), git(repo, "rev-parse", "HEAD~1").strip()
    d = tmp_path / "data"
    d.mkdir()
    rows = {
        "history": [_sample("history-aaa", "history", head, [
            _bug("fix1-1", 3, 3, "循环条件写成 i <= items.length，越界读到 undefined"),
            _bug("fix1-2", 9, 10, "average 删掉了空数组判断，空数组时除以零"),
        ])],
        "clean": [_sample("clean-bbb", "clean", first, [])],
        "injected": [_sample("injected-ccc", "injected", head,
                             [_bug("m1-1", 3, 3, "off-by-one", operator="off_by_one")], repo=str(clone), base=head)],
    }
    for name, samples in rows.items():
        (d / f"{name}.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in samples))
    return d


def finding(line: int, summary: str) -> dict:
    return {"file": "src/calc.ts", "line": line, "severity": "important", "category": "logic",
            "summary": summary, "failure_scenario": "输入 → 错误", "suggested_fix": ""}


SAME = {(3, "fix1-1"), (3, "m1-1"), (9, "fix1-2")}


class Script:
    """Reviewer: git_show HEAD, then submit; verifier refutes line 9; judge says same for SAME pairs."""

    def __init__(self, *, buggy_findings=(3, 9, 13), fail_clean: bool = False):
        self.buggy_findings = buggy_findings
        self.fail_clean = fail_clean
        self.show_results: dict[str, str] = {}
        self.reviews: list[str] = []

    def __call__(self, messages, tools):
        system, user = messages[0]["content"], messages[1]["content"]
        buggy = "i <= items.length" in user
        kind = "buggy" if buggy else "clean"
        if system == REVIEWER_SYSTEM:
            if messages[-1]["role"] == "user":
                self.reviews.append(kind)
                if kind == "clean" and self.fail_clean:
                    raise LLMError("rate_limit", "slow down")
                return tool_turn(("git_show", {"rev": "HEAD", "path": "src/calc.ts"}))
            self.show_results[kind] = messages[-1]["content"]
            found = [finding(n, f"第 {n} 行") for n in self.buggy_findings] if buggy else [finding(17, "lastPage 不对")]
            return tool_turn(("submit_findings", {"findings": found}))
        if system == VERIFIER_SYSTEM:
            line = json.loads(user.rsplit("<candidate>\n", 1)[1].split("\n</candidate>", 1)[0])["line"]
            return tool_turn(("submit_verdict", {"verdict": "refuted" if line == 9 else "confirmed", "evidence": "e"}))
        assert system == er.JUDGE_SYSTEM
        line = int(re.search(r"位置：src/calc.ts:(\d+)\n问题", user).group(1))
        bug = "fix1-1" if "越界" in user else "fix1-2" if "除以零" in user else "m1-1"
        verdict = "same" if (line, bug) in SAME else "different"
        return tool_turn(("submit_judgment", {"verdict": verdict, "reason": "r"}))


def run(data: Path, out: Path, repo: Path, script: Script, *extra: str) -> int:
    """Runs with the logic_api lens alone unless ``extra`` names lenses: Script answers every lens alike."""
    lens = () if "--lens" in extra else ("--lens", "logic_api")
    return er.main(["--repo", str(repo), "--dataset", str(data), "--split", "all", "--out", str(out), *lens, *extra],
                   llm=FakeLLM(script))


def test_end_to_end(data: Path, repo: Path, tmp_path: Path, capsys):
    script = Script()
    out = tmp_path / "results" / "r1.json"
    assert run(data, out, repo, script) == er.EXIT_OK
    doc = json.loads(out.read_text())
    m = doc["metrics"]["datasets"]

    h = m["history"]
    assert (h["bugs"], h["hit"], h["hit_candidates"]) == (2, 1, 2)  # fix1-2 only found by a refuted finding
    assert h["findings"] == {"reported": 2, "real": 1, "false": 0, "unclear": 0, "unknown": 1, "refuted": 1,
                             "refuted_real": 1,
                             "plausible": 0, "plausible_real": 0, "per_sample": 2.0}
    assert [f["stage"] for f in doc["samples"][0]["findings"]] == ["reported", "refuted", "reported"]  # reviewer order
    assert (h["precision_low"], h["precision_high"]) == (0.5, 1.0)
    assert m["injected"]["by_operator"] == {"off_by_one": {"bugs": 1, "hit": 1, "hit_candidates": 1,
                                                           "recall_ci": [0.207, 1.0]}}
    assert h["recall_ci"] == er.wilson(1, 2) == [0.095, 0.905]
    assert m["clean"]["findings"]["unknown"] == 1 and m["clean"]["recall"] is None
    # judged only pairs within 5 lines: history 3/fix1-1, 9/fix1-2, 13/fix1-2; injected 3/m1-1
    assert doc["metrics"]["judgments"] == {"same": 3, "different": 1}
    assert [r["id"] for r in doc["samples"]] == ["history-aaa", "clean-bbb", "injected-ccc"]
    assert doc["config"]["prompt_hash"] == er.prompt_hash(["logic_api"])
    # every reviewer here makes one git_show call and submits on its second turn
    assert {(r["reviewer_status"], r["reviewer_turns"], r["reviewer_tool_calls"]) for r in doc["samples"]} == {
        ("ok", 2, 2)}
    assert doc["metrics"]["reviewer"] == {"samples": 3, "completed": 3, "at_limit": 0, "turns_recorded": 3,
                                          "turns_median": 2, "turns_max": 2, "tool_calls_median": 2}
    hist_calls, clean_calls = doc["samples"][0]["reviewer_calls"], doc["samples"][1]["reviewer_calls"]
    assert [(c["turn"], c["tool"]) for c in hist_calls] == [(1, "git_show"), (2, "submit_findings")]
    assert hist_calls[0]["args"] == {"rev": "HEAD", "path": "src/calc.ts"}
    assert script.show_results["buggy"].endswith("\n[已用 1/30 轮]")
    assert hist_calls[0]["output_chars"] == len(script.show_results["buggy"].removesuffix("\n[已用 1/30 轮]"))
    assert (hist_calls[0]["error"], hist_calls[0]["truncated"]) == ("", False)
    assert [f["line"] for f in hist_calls[1]["args"]["findings"]] == [3, 9, 13]
    assert clean_calls[0]["error"].startswith("Error: 只能查看本次审查的提交")

    # every model request is in the call log beside the result, tagged with what it was for
    assert doc["call_log"] == "r1.calls.jsonl"
    calls = [json.loads(line) for line in (out.parent / "r1.calls.jsonl").read_text().splitlines()]
    requests = sum(r["usage"]["requests"] + r["judge_usage"]["requests"] for r in doc["samples"])
    assert len(calls) == requests == 3 * 2 + 7 + 4  # reviewers, verifiers (3 + 1 + 3 candidates), judges
    assert {(c["sample"], c["run"], c["stage"]) for c in calls if c["stage"] != "verifier"} >= {
        ("history-aaa", 1, "reviewer"), ("history-aaa", 1, "judge"), ("clean-bbb", 1, "reviewer")}
    judge = next(c for c in calls if c["stage"] == "judge" and c["sample"] == "history-aaa" and c["finding"] == 1)
    assert judge["bug"] == "fix1-2" and "除以零" in judge["messages"][1]["content"]
    verifier = [(c["sample"], c["candidate"]) for c in calls if c["stage"] == "verifier" and c["where"] == "src/calc.ts:9"]
    assert sorted(verifier) == [("history-aaa", 1), ("injected-ccc", 1)]  # = their index in findings

    # the clean sample is the first commit: git_show HEAD (a later commit) is refused
    assert script.show_results["clean"].startswith("Error: 只能查看本次审查的提交")
    assert "i <= items.length" in script.show_results["buggy"]

    report = capsys.readouterr().out
    assert "  history" + " " * 15 + "1/2  50%  [10%–90%]" + " " * 5 + "2/2 100%" in report
    assert "被误杀" in report and "待人工判定（3 条）" in report
    assert "reviewer：完成 3/3，用满 30 轮仍未提交 0 个；轮数中位 2（history 2、clean 2、injected 2）" in report


def test_score_uses_labels_and_corrected_judgments(data: Path, repo: Path, tmp_path: Path, capsys):
    out = tmp_path / "results" / "r1.json"
    run(data, out, repo, Script())
    doc = json.loads(out.read_text())
    hist = doc["samples"][0]
    unmatched = next(i for i, f in enumerate(hist["findings"]) if f["line"] == 13)
    hist["findings"][unmatched]["label"] = "real"
    doc["samples"][1]["findings"][0]["label"] = "false"
    # a person decides the judge was wrong about line 13 vs fix1-2
    next(j for j in hist["judgments"] if j["finding"] == unmatched)["verdict"] = "same"
    out.write_text(json.dumps(doc, ensure_ascii=False))

    assert er.main(["--score", str(out)]) == er.EXIT_OK
    m = json.loads(out.read_text())["metrics"]
    assert m["datasets"]["history"]["hit"] == 2
    assert m["datasets"]["clean"]["findings"]["false"] == 1
    assert m["findings"]["unknown"] == 1  # injected line 13 is still waiting
    assert "待人工判定（1 条）" in capsys.readouterr().out

    # a person's label decides whether a refuted candidate was a real problem: gold hit or not
    doc = json.loads(out.read_text())
    refuted = next(f for f in hist["findings"] if f["line"] == 9)
    assert refuted["stage"] == "refuted"
    next(f for f in doc["samples"][0]["findings"] if f["line"] == 9)["label"] = "false"
    doc["samples"][1]["findings"][0].update(stage="refuted", label="real")
    out.write_text(json.dumps(doc, ensure_ascii=False))
    assert er.main(["--score", str(out)]) == er.EXIT_OK
    d = json.loads(out.read_text())["metrics"]["datasets"]
    assert (d["history"]["findings"]["refuted_real"], d["clean"]["findings"]["refuted_real"]) == (0, 1)
    assert "驳回 3 条，其中真问题 1 条（被误杀）" in capsys.readouterr().out  # injected 9 is refuted too

    doc = json.loads(out.read_text())
    doc["samples"][1]["findings"][0]["label"] = "maybe"
    out.write_text(json.dumps(doc))
    assert er.main(["--score", str(out)]) == er.EXIT_ERROR
    assert "label 只能是" in capsys.readouterr().err


def test_unclear_is_left_out_of_precision(data: Path, repo: Path, tmp_path: Path, capsys):
    out = tmp_path / "results" / "r1.json"
    run(data, out, repo, Script())
    doc = json.loads(out.read_text())
    hist = doc["samples"][0]
    line13 = next(i for i, f in enumerate(hist["findings"]) if f["line"] == 13)
    hist["findings"][line13]["label"] = "unclear"
    doc["samples"][1]["findings"][0]["label"] = "false"
    inj = doc["samples"][2]
    inj["findings"][next(i for i, f in enumerate(inj["findings"]) if f["line"] == 13)]["label"] = "real"
    out.write_text(json.dumps(doc, ensure_ascii=False))

    assert er.main(["--score", str(out)]) == er.EXIT_OK
    m = json.loads(out.read_text())["metrics"]
    assert m["datasets"]["history"]["findings"]["unclear"] == 1
    # 5 reported: history 3 (gold) and 13 (unclear), clean 17 (false), injected 3 (gold) and 13 (real)
    assert m["findings"] == {"reported": 5, "real": 3, "false": 1, "unclear": 1, "unknown": 0}
    assert m["precision_low"] == m["precision_high"] == 3 / 4
    assert m["precision_ci"] == er.wilson(3, 4)
    assert m["datasets"]["history"]["precision_low"] == 1.0
    report = capsys.readouterr().out
    assert "判为 unclear（不计入精度）1 条" in report and "精度 75%，95% 区间 [30%–95%]" in report
    assert "每个样本误报 1.00" not in report  # one clean sample: no interval


def test_intervals_count_each_sample_once():
    assert er.wilson(6, 9) == [0.354, 0.879]
    assert er.wilson(0, 0) is None
    assert er.interval(12, 18, 2.0) == er.wilson(6, 9)  # reviewed twice: still 9 bugs, not 18

    def rec(sid: str, labels: list) -> dict:
        return {"id": sid, "findings": [{"stage": "reported", "label": lab} for lab in labels], "judgments": []}

    fp = er.false_per_sample([rec("a", ["false"]), rec("b", []), rec("c", ["real"])])
    assert fp == {"false_per_sample": 0.333, "false_per_sample_ci": [0.0, 0.987]}
    # two runs of a: 1 and 0 false findings average to 0.5
    assert er.false_per_sample([rec("a", ["false"]), rec("a", []), rec("b", [])])["false_per_sample"] == 0.25
    # a finding still waiting for a label: the mean is a lower bound, no interval
    assert er.false_per_sample([rec("a", ["false"]), rec("b", [None])])["false_per_sample_ci"] is None


def test_repro_must_name_an_existing_file(data: Path, repo: Path, tmp_path: Path, capsys):
    out = tmp_path / "results" / "r1.json"
    run(data, out, repo, Script())
    doc = json.loads(out.read_text())
    doc["samples"][1]["findings"][0].update(label="false", repro="eval/data/v2/repro/nowhere.test.ts")
    out.write_text(json.dumps(doc, ensure_ascii=False))
    assert er.main(["--score", str(out)]) == er.EXIT_ERROR
    assert "repro 应是复现测试的路径" in capsys.readouterr().err


def test_repo_metrics_split_recall_and_precision_by_project():
    def rec(sid: str, repo: str, hit: bool, labels: list[str]) -> dict:
        findings = [{"stage": "reported", "label": lab} for lab in labels]
        judgments = [{"finding": 0, "bug": f"{sid}-1", "verdict": "same"}] if hit else []
        return {"id": sid, "repo": repo, "bugs": [{"id": f"{sid}-1", "category": "logic"}],
                "findings": findings, "judgments": judgments}

    records = [
        rec("history-a", "eval/repos/harbor_ledger", True, [None, "false"]),
        rec("history-b", "eval/repos/orbit_forge", False, ["unclear"]),
        rec("injected-c", "eval/workspace/orbit_forge", True, [None]),
    ]
    records[2]["bugs"][0]["operator"] = "off_by_one"
    m = er.repo_metrics(records)
    assert set(m) == {"harbor_ledger", "orbit_forge"}  # the workspace clone counts as its project
    assert (m["harbor_ledger"]["hit"], m["harbor_ledger"]["bugs"], m["harbor_ledger"]["precision_low"]) == (1, 1, 0.5)
    orbit = m["orbit_forge"]
    assert (orbit["hit"], orbit["bugs"], orbit["history_logic_hit"], orbit["history_logic"]) == (1, 2, 0, 1)
    assert orbit["precision_low"] == 1.0  # the unclear finding is left out; the injected hit counts
    assert er.repo_metrics(records[:1]) == {}  # one project: nothing to split


def test_resume_reruns_only_unfinished(data: Path, repo: Path, tmp_path: Path):
    out = tmp_path / "results" / "r1.json"
    assert run(data, out, repo, Script(fail_clean=True)) == er.EXIT_ERROR
    doc = json.loads(out.read_text())
    assert {r["id"]: r["status"] for r in doc["samples"]} == {
        "history-aaa": "ok", "clean-bbb": "incomplete", "injected-ccc": "ok"}

    script = Script()
    assert er.main(["--resume", str(out)], llm=FakeLLM(script)) == er.EXIT_OK
    assert script.reviews == ["clean"]
    doc = json.loads(out.read_text())
    assert [r["status"] for r in doc["samples"]] == ["ok", "ok", "ok"]
    assert [r["id"] for r in doc["samples"]] == ["history-aaa", "clean-bbb", "injected-ccc"]
    # the resumed run appends to the same call log, after the failed request
    calls = [json.loads(line) for line in (out.parent / "r1.calls.jsonl").read_text().splitlines()]
    clean = [c for c in calls if c["sample"] == "clean-bbb" and c["stage"] == "reviewer"]
    assert [("error" in c, c["turn"]) for c in clean] == [(True, 1), (False, 1), (False, 2)]


def test_report_compares_with_previous_run(data: Path, repo: Path, tmp_path: Path, capsys):
    first = tmp_path / "results" / "r1.json"
    run(data, first, repo, Script())
    doc = json.loads(first.read_text())
    doc["started"] = "2000-01-01T00:00:00+00:00"
    del doc["config"]["verifier_max_turns"]  # recorded since 12-07; older results ran with 15
    first.write_text(json.dumps(doc, ensure_ascii=False))
    capsys.readouterr()

    run(data, tmp_path / "results" / "r2.json", repo, Script(buggy_findings=(13,)))
    report = capsys.readouterr().out
    assert "与上次比较（" in report and "共同完成的样本 3 个" in report
    assert "配置变化：verifier_max_turns 15 → 25" in report
    assert "history 召回 1/2  50% → 0/2   0%" in report
    assert "不再命中：history-aaa/fix1-1，injected-ccc/m1-1" in report
    assert "reviewer 轮数中位 2 → 2" in report


def test_missing_workspace_fails_before_any_call(data: Path, repo: Path, tmp_path: Path, capsys):
    row = json.loads((data / "injected.jsonl").read_text())
    row["repo"] = str(tmp_path / "gone")
    (data / "injected.jsonl").write_text(json.dumps(row) + "\n")
    llm = FakeLLM(Script())
    code = er.main(["--repo", str(repo), "--dataset", str(data), "--split", "all"], llm=llm)
    assert code == er.EXIT_ERROR and not llm.calls
    assert "--restore" in capsys.readouterr().err


def test_dry_run_and_no_judge(data: Path, repo: Path, tmp_path: Path):
    llm = FakeLLM(Script())
    out = tmp_path / "results" / "dry.json"
    assert er.main(["--repo", str(repo), "--dataset", str(data), "--split", "all", "--out", str(out), "--dry-run"],
                   llm=llm) == er.EXIT_OK
    assert not llm.calls and not out.exists()

    out = tmp_path / "results" / "nj.json"
    assert run(data, out, repo, Script(), "--no-judge", "--datasets", "history") == er.EXIT_OK
    doc = json.loads(out.read_text())
    assert {j["verdict"] for j in doc["samples"][0]["judgments"]} == {"location_only"}
    # by location alone line 13 also "hits" fix1-2, which the judge had rejected
    assert doc["metrics"]["datasets"]["history"]["hit"] == 2


def test_pick_takes_datasets_in_turn_and_is_stable():
    samples = [{"id": f"{d}-{i}", "dataset": d} for d in er.DATASETS for i in range(5)]
    ten = er.pick(samples, limit=10)
    assert [s["dataset"] for s in ten[:3]] == list(er.DATASETS)
    assert sorted(s["dataset"] for s in ten).count("history") == 4
    assert er.pick(samples, limit=4) == ten[:4]
    assert er.pick(samples, ids=["clean-2", "history-0"]) == [samples[7], samples[0]]
    with pytest.raises(er.DataError):
        er.pick(samples, ids=["nope"])


class Stall(Script):
    """The clean sample's reviewer keeps reading and never submits."""

    def __call__(self, messages, tools):
        if messages[0]["content"] == REVIEWER_SYSTEM and "i <= items.length" not in messages[1]["content"]:
            return tool_turn(("read_file", {"path": "src/calc.ts"}))
        return super().__call__(messages, tools)


def test_reviewer_that_never_submits_is_a_failure(data: Path, repo: Path, tmp_path: Path, capsys,
                                                    monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "results" / "r1.json"
    real = er.ReviewConfig
    monkeypatch.setattr(er, "ReviewConfig", lambda **kw: real(**{"reviewer_max_turns": 4, **kw}))
    assert run(data, out, repo, Stall()) == er.EXIT_ERROR
    doc = json.loads(out.read_text())
    clean = doc["samples"][1]
    assert doc["config"]["reviewer_max_turns"] == 4
    assert (clean["status"], clean["reviewer_status"], clean["reviewer_turns"]) == ("incomplete", "max_turns", 4)
    # a review that ran out of turns has its full conversation in the call log
    calls = [json.loads(line) for line in (out.parent / "r1.calls.jsonl").read_text().splitlines()]
    assert [c["turn"] for c in calls if c["sample"] == "clean-bbb"] == [1, 2, 3, 4]
    assert all("reasoning_content" in c["reply"] for c in calls if c["sample"] == "clean-bbb")
    assert clean["findings"] == []  # nothing is forced out of it
    # what it spent its turns on stays in the result
    assert [(c["turn"], c["tool"], c["args"]) for c in clean["reviewer_calls"]] == [
        (n, "read_file", {"path": "src/calc.ts"}) for n in range(1, 5)]
    assert doc["metrics"]["reviewer"]["at_limit"] == 1
    assert doc["metrics"]["reviewer"]["completed"] == 2
    report = capsys.readouterr()
    assert "reviewer：完成 2/3，用满 4 轮仍未提交 1 个" in report.out
    assert "clean-bbb：未完成（reviewer:logic_api max_turns 达到轮数上限 4，仍未提交），报告 0 条，reviewer 4 轮" in report.err


def test_old_results_without_turns_still_score(data: Path, repo: Path, tmp_path: Path, capsys):
    out = tmp_path / "results" / "r1.json"
    run(data, out, repo, Script())
    doc = json.loads(out.read_text())
    for r in doc["samples"]:
        for k in ("reviewer_status", "reviewer_turns", "reviewer_tool_calls", "run"):
            del r[k]
    del doc["config"]["reviewer_max_turns"]
    del doc["config"]["repeat"]
    out.write_text(json.dumps(doc, ensure_ascii=False))
    assert er.main(["--score", str(out)]) == er.EXIT_OK
    assert json.loads(out.read_text())["metrics"]["reviewer"]["turns_recorded"] == 0
    assert "reviewer：完成 3/3，用满 30 轮仍未提交 0 个\n" in capsys.readouterr().out


def test_compares_with_the_run_sharing_most_samples(data: Path, repo: Path, tmp_path: Path, capsys):
    results = tmp_path / "results"
    run(data, results / "full.json", repo, Script())
    run(data, results / "one.json", repo, Script(), "--ids", "clean-bbb")
    for name, started in (("full.json", "2000-01-01T00:00:00+00:00"), ("one.json", "2000-01-02T00:00:00+00:00")):
        doc = json.loads((results / name).read_text())
        doc["started"] = started
        (results / name).write_text(json.dumps(doc, ensure_ascii=False))
    capsys.readouterr()

    run(data, results / "again.json", repo, Script())
    assert "与上次比较（" in (report := capsys.readouterr().out)
    assert "full.json，共同完成的样本 3 个" in report


class Rounds(Script):
    """Buggy reviews submit the next entry of ``rounds`` in turn (run with --jobs 1 to fix the order)."""

    def __init__(self, rounds, **kw):
        super().__init__(**kw)
        self.rounds = list(rounds)
        self.submitted = 0

    def __call__(self, messages, tools):
        if (messages[0]["content"] == REVIEWER_SYSTEM and messages[-1]["role"] != "user"
                and "i <= items.length" in messages[1]["content"]):
            self.buggy_findings = self.rounds[self.submitted % len(self.rounds)]
            self.submitted += 1
        return super().__call__(messages, tools)


def test_repeat_pools_runs_and_reports_hit_rates(data: Path, repo: Path, tmp_path: Path, capsys):
    results = tmp_path / "results"
    run(data, results / "once.json", repo, Script())
    doc = json.loads((results / "once.json").read_text())
    doc["started"] = "2000-01-01T00:00:00+00:00"
    (results / "once.json").write_text(json.dumps(doc, ensure_ascii=False))
    capsys.readouterr()

    out = results / "twice.json"
    # history#1 and injected#1 find line 3; history#2 and injected#2 only line 13
    assert run(data, out, repo, Rounds([(3, 9, 13), (13,)]), "--repeat", "2", "--jobs", "1") == er.EXIT_OK
    doc = json.loads(out.read_text())
    assert doc["config"]["repeat"] == 2
    assert [er.run_key(r) for r in doc["samples"]] == [
        ("history-aaa", 1), ("history-aaa", 2), ("clean-bbb", 1), ("clean-bbb", 2),
        ("injected-ccc", 1), ("injected-ccc", 2)]
    h = doc["metrics"]["datasets"]["history"]
    assert (h["samples"], h["runs"], h["bugs"], h["hit"]) == (1, 2, 4, 1)
    assert h["findings"]["per_sample"] == 1.5  # 2 reported in run 1 (line 9 refuted), 1 in run 2

    report = capsys.readouterr().out
    assert "3 个样本（history 1、clean 1、injected 1），每个样本跑 2 次" in report
    assert "history-aaa：每次报告 2、1 条；fix1-1 命中 1/2，fix1-2 命中 0/2" in report
    assert "clean-bbb：每次报告 1、1 条\n" in report
    assert "once.json，共同完成的样本 3 个" in report
    assert "配置变化：repeat 1 → 2" in report
    assert "history 召回 1/2  50% → 1/4  25%" in report
    assert "命中率变化：history-aaa/fix1-1 1/1 → 1/2，injected-ccc/m1-1 1/1 → 1/2" in report
    assert "history-aaa#2 findings[0] src/calc.ts:13" in report


def test_resume_with_repeat_reruns_only_unfinished_runs(data: Path, repo: Path, tmp_path: Path, capsys):
    out = tmp_path / "results" / "r1.json"
    assert run(data, out, repo, Script(fail_clean=True), "--repeat", "2") == er.EXIT_ERROR
    doc = json.loads(out.read_text())
    assert {er.run_key(r): r["status"] for r in doc["samples"] if r["status"] != "ok"} == {
        ("clean-bbb", 1): "incomplete", ("clean-bbb", 2): "incomplete"}
    assert "有 2 次审查没有完成" in capsys.readouterr().out

    script = Script()
    assert er.main(["--resume", str(out)], llm=FakeLLM(script)) == er.EXIT_OK
    assert script.reviews == ["clean", "clean"]
    doc = json.loads(out.read_text())
    assert [er.run_key(r) for r in doc["samples"]] == [
        ("history-aaa", 1), ("history-aaa", 2), ("clean-bbb", 1), ("clean-bbb", 2),
        ("injected-ccc", 1), ("injected-ccc", 2)]
    assert all(r["status"] == "ok" for r in doc["samples"])
    assert er.main(["--repo", str(repo), "--dataset", str(data), "--repeat", "0"]) == er.EXIT_ERROR


class Reverifier(Script):
    """A new verifier: lets line 9 through, calls line 13 plausible. Nothing else may be asked."""

    VERDICTS = {3: "confirmed", 9: "confirmed", 13: "plausible", 17: "refuted"}

    def __init__(self):
        super().__init__()
        self.seen: list[dict] = []

    def __call__(self, messages, tools):
        assert messages[0]["content"] == VERIFIER_SYSTEM, "only the verifier may run"
        cand = json.loads(messages[1]["content"].rsplit("<candidate>\n", 1)[1].split("\n</candidate>", 1)[0])
        self.seen.append(cand)
        return tool_turn(("submit_verdict", {"verdict": self.VERDICTS[cand["line"]], "evidence": "新依据"}))


def test_reverify_reuses_candidates_matches_and_labels(data: Path, repo: Path, tmp_path: Path, capsys):
    results = tmp_path / "results"
    src = results / "src.json"
    run(data, src, repo, Script())
    doc = json.loads(src.read_text())
    hist = doc["samples"][0]
    line13 = next(i for i, f in enumerate(hist["findings"]) if f["line"] == 13)
    hist["findings"][line13]["label"] = "false"
    # the pipeline had downgraded this one; the verifier must see what the reviewer submitted
    hist["findings"][line13].update(severity="pre_existing", note="行号不在改动附近，已从 important 调整为 pre_existing")
    for record in doc["samples"]:  # results from before 12-08 have no reviewer fields
        for key in ("reviewer_turns", "reviewer_tool_calls", "reviewer_status"):
            del record[key]
    src.write_text(json.dumps(doc, ensure_ascii=False))
    (data / "clean.jsonl").write_text("")  # clean-bbb has since left the dataset
    capsys.readouterr()

    out = results / "again.json"
    script = Reverifier()
    assert er.main(["--reverify", str(src), "--out", str(out)], llm=FakeLLM(script)) == er.EXIT_OK
    assert {c["severity"] for c in script.seen} == {"important"}
    assert sorted(c["line"] for c in script.seen) == [3, 3, 9, 9, 13, 13]  # history and injected: 3, 9, 13

    new, old = json.loads(out.read_text()), json.loads(src.read_text())
    assert new["config"]["reverify_of"] == str(src.resolve())
    assert [r["id"] for r in new["samples"]] == ["history-aaa", "injected-ccc"]
    h_new, h_old = new["samples"][0], old["samples"][0]
    assert h_new["judgments"] == h_old["judgments"]
    assert [f["stage"] for f in h_new["findings"]] == ["reported", "reported", "plausible"]
    assert h_new["findings"][line13]["label"] == "false" and h_new["findings"][line13]["evidence"] == "新依据"
    m = new["metrics"]["datasets"]["history"]
    assert (m["hit"], m["findings"]["plausible"], m["findings"]["refuted"]) == (2, 1, 0)

    captured = capsys.readouterr()
    report = captured.out
    assert "跳过已经不在数据集里的样本：clean-bbb" in captured.err
    assert "6 条候选" in captured.err
    assert "history-aaa：完成，报告 2 条，命中 2/2 个 bug，复核 3 条候选" in captured.err
    assert "只重跑了 verifier" in report
    assert "判为 plausible、没有展示 2 条，其中真问题 0 条" in report
    assert "src.json，共同完成的样本 2 个" in report
    assert "history 召回 1/2  50% → 2/2 100%" in report
    # history 13 (labelled false) is now hidden as plausible; injected 9, let through, waits for a label
    assert "精度 50%–75% → 75%–100%；误报 1 → 0 条" in report
    assert "新命中：history-aaa/fix1-2" in report
    assert "injected-ccc findings[1] src/calc.ts:9" in report

    assert er.main(["--score", str(out)]) == er.EXIT_OK
    assert "src.json，共同完成的样本 2 个" in capsys.readouterr().out


def test_a_dataset_dir_without_injected_runs_history_and_clean(data: Path, repo: Path, tmp_path: Path, capsys):
    (data / "injected.jsonl").unlink()
    out = tmp_path / "results" / "r.json"
    assert er.main(["--dataset", str(data), "--repo", str(repo), "--split", "all", "--dry-run", "--out", str(out)]) == 0
    assert "history 1、clean 1" in capsys.readouterr().err
    assert er.main(["--dataset", str(data), "--repo", str(repo), "--datasets", "injected", "--dry-run"]) == er.EXIT_ERROR


class LensScript(Script):
    """logic_api reports as Script does; on the buggy commit security_concurrency reports line 4 (the line-3 bug,
    seen as a security problem), which the dedupe call merges into logic_api's line 3."""

    def __call__(self, messages, tools):
        system, user = messages[0]["content"], messages[1]["content"]
        if system == REVIEWER_SYSTEM and messages[-1]["role"] != "user" and lens_of(messages) != "logic_api":
            found = []
            if lens_of(messages) == "security_concurrency" and "i <= items.length" in user:
                found = [{**finding(4, "越界读到相邻数据"), "category": "security"}]
            return tool_turn(("submit_findings", {"findings": found}))
        if system == DEDUPE_SYSTEM:
            self.dedupe = user
            return tool_turn(("submit_duplicates", {"duplicates": [{"ids": ["F1", "F2"], "reason": "同一个越界"}]}))
        if system == er.JUDGE_SYSTEM and "位置：src/calc.ts:4\n" in user and "i <= items.length" in user:
            return tool_turn(("submit_judgment", {"verdict": "same", "reason": "r"}))
        return super().__call__(messages, tools)


def test_all_lenses(data: Path, repo: Path, tmp_path: Path, capsys):
    out = tmp_path / "results" / "r1.json"
    script = LensScript()
    assert er.main(["--repo", str(repo), "--dataset", str(data), "--split", "all", "--out", str(out),
                    "--ids", "history-aaa"], llm=FakeLLM(script)) == er.EXIT_OK
    doc = json.loads(out.read_text())
    assert doc["config"]["lenses"] == list(LENS_NAMES)
    assert doc["config"]["prompt_hash"] == er.prompt_hash(LENS_NAMES) == er.prompt_hash() != er.prompt_hash(["logic_api"])
    (rec,) = doc["samples"]
    assert [(x["lens"], x["status"], x["turns"], x["submitted"]) for x in rec["reviewer_lenses"]] == [
        ("logic_api", "ok", 2, 3), ("security_concurrency", "ok", 2, 1)]
    assert {c["lens"] for c in rec["reviewer_calls"]} == set(LENS_NAMES)
    assert [(f["line"], f["lens"], f["stage"], f["kept"]) for f in rec["findings"]] == [
        (3, "logic_api", "reported", None), (9, "logic_api", "refuted", None), (13, "logic_api", "reported", None),
        (4, "security_concurrency", "duplicate", 0)]
    assert "[F2] src/calc.ts:4 · security_concurrency 视角 · security" in script.dedupe

    lenses = doc["metrics"]["lenses"]
    assert list(lenses) == ["logic_api", "security_concurrency"]
    assert {k: lenses["logic_api"][k] for k in ("candidates", "reported", "refuted", "real", "unknown", "bugs_hit",
                                            "bugs_only", "turns_median")} == {
        "candidates": 3, "reported": 2, "refuted": 1, "real": 1, "unknown": 1, "bugs_hit": 1, "bugs_only": 0,
        "turns_median": 2}
    # security_concurrency's finding was merged into logic_api's: it found fix1-1 too, so neither has it alone
    sec = lenses["security_concurrency"]
    assert (sec["candidates"], sec["duplicate"], sec["bugs_hit"], sec["bugs_only"]) == (1, 1, 1, 0)
    report = capsys.readouterr().out
    assert "视角 logic_api、security_concurrency" in report
    assert re.search(r"\n  security_concurrency\s+1\s+0\s+0\s+0\s+1\s+—\s+1（0）", report)

    # a later run with the logic_api lens alone lists the change in the comparison
    doc["started"] = "2000-01-01T00:00:00+00:00"
    out.write_text(json.dumps(doc, ensure_ascii=False))
    run(data, tmp_path / "results" / "r2.json", repo, Script(), "--ids", "history-aaa")
    assert "lenses ['logic_api', 'security_concurrency'] → ['logic_api']" in capsys.readouterr().out
    # the same lenses in another order are no change
    prev = {"config": {**doc["config"], "lenses": list(reversed(LENS_NAMES))}, "samples": doc["samples"]}
    assert not any("配置变化" in line for line in er.compare(doc, prev, out))


def test_a_repeat_counts_for_the_finding_kept_in_its_place():
    def rec(*findings: tuple[str, int | None]) -> dict:
        # finding 0 hits the bug; the others are where the dedupe sent it
        return {"id": "s", "bugs": [{"id": "b1", "category": "logic"}],
                "findings": [{"stage": stage, "kept": kept, "lens": lens, "label": None}
                             for (stage, kept), lens in zip(findings, ("security", "logic", "concurrency"))],
                "judgments": [{"finding": 0, "bug": "b1", "verdict": "same"}]}

    reported_far = rec(("duplicate", 1), ("reported", None))  # kept 6 lines away: never judged against b1
    assert er.bug_hits(reported_far) == {"b1": (True, True)}
    chain = rec(("duplicate", 1), ("duplicate", 2), ("reported", None))
    assert er.bug_hits(chain) == {"b1": (True, True)}
    hidden = rec(("duplicate", 1), ("plausible", None))
    assert er.bug_hits(hidden) == {"b1": (False, True)}
    old = rec(("duplicate", None))  # written before kept was recorded
    assert er.bug_hits(old) == {"b1": (False, True)}
    lenses = er.lens_metrics([reported_far, hidden])
    assert lenses["security"]["bugs_hit"] == 1  # through reported_far only, as in the overall recall


class ErrorAndStall(Script):
    """logic_api fails at once; security_concurrency keeps reading and never submits."""

    def __call__(self, messages, tools):
        if messages[0]["content"] == REVIEWER_SYSTEM:
            if lens_of(messages) == "logic_api":
                raise LLMError("rate_limit", "slow down")
            return tool_turn(("read_file", {"path": "src/calc.ts"}))
        return super().__call__(messages, tools)


def test_a_lens_out_of_turns_counts_even_after_another_failed(data: Path, repo: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "results" / "r1.json"
    real = er.ReviewConfig
    monkeypatch.setattr(er, "ReviewConfig", lambda **kw: real(**{"reviewer_max_turns": 3, **kw}))
    run(data, out, repo, ErrorAndStall(), "--lens", "logic_api,security_concurrency", "--ids", "history-aaa")
    doc = json.loads(out.read_text())
    (rec,) = doc["samples"]
    assert [(x["lens"], x["status"]) for x in rec["reviewer_lenses"]] == [("logic_api", "error"), ("security_concurrency", "max_turns")]
    assert rec["reviewer_status"] == "max_turns"
    assert doc["metrics"]["reviewer"]["at_limit"] == 1
