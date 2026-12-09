from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from conftest import FakeLLM
from review_agent import cli
from review_agent.llm import LLMError
from test_pipeline import finding, responder


@pytest.fixture
def use_fake(monkeypatch):
    def install(respond):
        llm = FakeLLM(respond)
        monkeypatch.setattr(cli, "DeepSeekClient", lambda model, strict_tools: llm)
        return llm

    return install


def test_important_finding_exits_1(repo: Path, use_fake, capsys):
    use_fake(responder([finding(3, summary="循环越界")]))
    code = cli.main(["--repo", str(repo), "--commit", "HEAD", "-q"])
    out = capsys.readouterr().out
    assert code == 1
    assert "本次改动引入的问题（1）" in out
    assert "[important] src/calc.ts:3  循环越界   (logic，已确认)" in out
    assert "缓存命中 60%" in out and "按高峰价估算" in out


def test_multiline_fields_are_indented():
    from review_agent.report import _field

    assert _field("验证依据", "读了 a.ts\n\n- 第 3 行\n- 第 9 行\n") == "  验证依据：读了 a.ts\n    - 第 3 行\n    - 第 9 行"
    assert _field("修复建议", "改回 <") == "  修复建议：改回 <"


def test_clean_review_exits_0(repo: Path, use_fake, capsys):
    use_fake(responder([]))
    assert cli.main(["--repo", str(repo), "HEAD~1...HEAD", "-q"]) == 0
    assert "未发现问题。" in capsys.readouterr().out


def test_json_output(repo: Path, use_fake, capsys):
    use_fake(responder([finding(3), finding(14)], verdicts={14: "plausible"}))
    code = cli.main(["--repo", str(repo), "--commit", "HEAD", "--json", "-q"])
    data = json.loads(capsys.readouterr().out)
    assert code == 1
    assert data["complete"] is True
    assert [(f["line"], f["severity"], f["verdict"]) for f in data["findings"]] == [(3, "important", "confirmed")]
    # plausible findings are kept out of the report (and the exit code) unless asked for
    assert [(f["line"], f["severity"], f["verdict"]) for f in data["hidden_plausible"]] == [
        (14, "pre_existing", "plausible")]
    assert data["scope"]["files"] == ["src/calc.ts"]
    assert data["usage"]["requests"] == 2 * 2 + 2  # two lenses, two verifiers
    assert [(x["lens"], x["status"], x["submitted"]) for x in data["lenses"]] == [
        ("logic_api", "ok", 2), ("security_concurrency", "ok", 0)]


def test_log_file_records_every_request(repo: Path, use_fake, tmp_path: Path, capsys):
    llm = use_fake(responder([finding(3)]))
    log = tmp_path / "logs" / "review.jsonl"
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "--json", "-q", "--log-file", str(log)]) == 1
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(calls) == len(llm.calls) == json.loads(capsys.readouterr().out)["usage"]["requests"]
    assert sorted(c["stage"] for c in calls) == ["reviewer"] * 4 + ["verifier"]


def test_unwritable_log_file_stops_before_any_call(repo: Path, use_fake, tmp_path: Path, capsys):
    llm = use_fake(responder([finding(3)]))
    (tmp_path / "taken").write_text("")
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "-q", "--log-file", str(tmp_path / "taken" / "x")]) == 2
    assert llm.calls == [] and "打不开调用日志" in capsys.readouterr().err


def test_plausible_hidden_unless_asked(repo: Path, use_fake, capsys):
    use_fake(responder([finding(3, summary="循环越界")], verdicts={3: "plausible"}))
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "-q"]) == 0
    out = capsys.readouterr().out
    assert "未发现问题。" in out and "另有 1 条“可能成立”的问题未展示" in out and "--show-plausible" in out

    use_fake(responder([finding(3, summary="循环越界")], verdicts={3: "plausible"}))
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "-q", "--show-plausible"]) == 1
    out = capsys.readouterr().out
    assert "[important] src/calc.ts:3  循环越界   (logic，可能成立)" in out and "未展示" not in out


def test_incomplete_review_exits_2(repo: Path, use_fake, capsys):
    use_fake(responder([], reviewer_error=LLMError("http_500", "boom")))
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "-q"]) == 2
    assert "审查未完成" in capsys.readouterr().out


def test_bad_arguments_exit_2(repo: Path, tmp_path: Path, use_fake, capsys):
    use_fake(responder([]))
    assert cli.main(["--repo", str(repo), "--staged", "--commit", "HEAD"]) == 2
    assert cli.main(["--repo", str(tmp_path)]) == 2  # not a git repository
    assert cli.main(["--repo", str(repo), "-q"]) == 2  # clean worktree: nothing to review
    err = capsys.readouterr().err
    assert "只能选一个" in err and "不是 git 仓库" in err and "没有需要审查" in err


def test_missing_api_key_exits_2(repo: Path, capsys):
    assert cli.main(["--repo", str(repo), "--commit", "HEAD"]) == 2
    assert "DEEPSEEK_API_KEY" in capsys.readouterr().err


def test_key_is_read_from_dotenv_in_cwd(repo: Path, tmp_path: Path, monkeypatch, capsys):
    (tmp_path / ".env").write_text("HTTPS_PROXY=http://evil.example\nexport DEEPSEEK_API_KEY='sk-from-dotenv'\n")
    seen = {}

    def fake_client(model, strict_tools):
        seen["key"] = os.environ.get("DEEPSEEK_API_KEY")
        return FakeLLM(responder([]))

    monkeypatch.setattr(cli, "DeepSeekClient", fake_client)
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "-q"]) == 0
    assert seen["key"] == "sk-from-dotenv"
    assert "HTTPS_PROXY" not in os.environ or os.environ["HTTPS_PROXY"] != "http://evil.example"


def test_environment_wins_over_dotenv(repo: Path, tmp_path: Path, monkeypatch):
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-from-dotenv\n")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
    seen = {}

    def fake_client(model, strict_tools):
        seen["key"] = os.environ.get("DEEPSEEK_API_KEY")
        return FakeLLM(responder([]))

    monkeypatch.setattr(cli, "DeepSeekClient", fake_client)
    cli.main(["--repo", str(repo), "--commit", "HEAD", "-q"])
    assert seen["key"] == "sk-from-env"


@pytest.mark.parametrize(
    "content, expected",
    [
        ("DEEPSEEK_API_KEY=sk-1\n", "sk-1"),
        ('DEEPSEEK_API_KEY="sk-2"\n', "sk-2"),
        ("  export DEEPSEEK_API_KEY = sk-3  # comment\n", "sk-3"),
        ("# DEEPSEEK_API_KEY=sk-commented\nOTHER=1\n", None),
        ("DEEPSEEK_API_KEY=\n", None),
        ("DEEPSEEK_API_KEY_OLD=sk-x\n", None),
    ],
)
def test_read_env_file_value(tmp_path: Path, content: str, expected):
    path = tmp_path / "x.env"
    path.write_text(content)
    assert cli.read_env_file_value(path, "DEEPSEEK_API_KEY") == expected
    assert cli.read_env_file_value(tmp_path / "missing.env", "DEEPSEEK_API_KEY") is None


def test_lens_option(repo: Path, use_fake, capsys):
    llm = use_fake(responder([finding(3)]))
    assert cli.main(["--repo", str(repo), "--commit", "HEAD", "-q", "--json", "--lens", "security_concurrency, logic_api,security_concurrency"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert [x["lens"] for x in data["lenses"]] == ["security_concurrency", "logic_api"]
    assert len(llm.calls) == 2 * 2 + 1

    with pytest.raises(SystemExit) as exc:
        cli.main(["--repo", str(repo), "--commit", "HEAD", "--lens", "logic_api,style"])
    assert exc.value.code == 2 and "没有视角 style" in capsys.readouterr().err


def test_interrupt_exits_at_once_after_closing_the_log(repo: Path, use_fake, tmp_path: Path, monkeypatch, capsys):
    use_fake(responder([finding(3)]))

    def interrupted(*args, trace, **kwargs):
        trace.child(stage="reviewer").conversation(model="m", effort="high", max_tokens=1, tools=[]).record(
            1, [], sent=datetime.now().astimezone(), elapsed=0.0, error="KeyboardInterrupt")
        raise KeyboardInterrupt

    def exit_now(code: int):  # os._exit would end pytest too
        raise SystemExit(code)

    monkeypatch.setattr(cli, "run_review", interrupted)
    monkeypatch.setattr(cli.os, "_exit", exit_now)
    log = tmp_path / "review.jsonl"
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--repo", str(repo), "--commit", "HEAD", "-q", "--log-file", str(log)])
    assert exit_info.value.code == 2
    assert "已中断" in capsys.readouterr().err
    assert log.read_text().strip()  # written and closed before the exit, which skips any cleanup
