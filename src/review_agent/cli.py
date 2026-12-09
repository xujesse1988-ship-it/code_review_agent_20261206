"""命令行入口：``review``。

进程退出码约定：
- ``0``：未发现 ``important`` 级别的问题；
- ``1``：存在至少一条 ``important`` 级别的问题；
- ``2``：审查未能启动或未正常完成（参数错误、git 错误、diff 过大、模型异常或被中断）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .calllog import CallLog
from .diff import DiffSpec
from .llm import DEFAULT_MODEL, DeepSeekClient, LLMError
from .pipeline import ReviewAborted, ReviewConfig, run_review
from .prompts import LENS_NAMES
from .repo import GitError, repo_root
from .report import render_text, to_json

# CLI 退出码常量：无重要问题 / 发现重要问题 / 执行错误或中断
EXIT_OK, EXIT_FINDINGS, EXIT_ERROR = 0, 1, 2

# 读取 DeepSeek API 密钥使用的环境变量名
API_KEY_VAR = "DEEPSEEK_API_KEY"


def read_env_file_value(path: Path, name: str) -> str | None:
    """从 dotenv 风格的文件中提取单个指定变量 ``name`` 的值，不存在或不可读则返回 None。

    仅读取目标变量而非将整个文件导入进程环境变量，因为不可信仓库的 ``.env`` 文件
    可能包含 ``HTTPS_PROXY`` 等配置，进而劫持本工具发往模型 API 的请求。
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        if not sep or key.strip() != name:
            continue
        value = value.strip()
        # 去掉成对包裹的单/双引号，或剥离无引号值尾部附带的行内注释
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        return value or None
    return None


def build_parser() -> argparse.ArgumentParser:
    """构建 ``review`` 命令的参数解析器。"""
    p = argparse.ArgumentParser(
        prog="review",
        description="审查 git diff 中的正确性问题：logic_api（逻辑与接口约定）、security_concurrency（安全、并发与资源）两个视角并行（DeepSeek）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  review                     # 工作区未提交的改动（相对 HEAD）\n"
            "  review --staged            # 暂存区\n"
            "  review main...HEAD         # 两个 ref 之间\n"
            "  review --commit a1b2c3d    # 单个提交\n"
            "  review main...HEAD --json  # 输出 JSON\n"
            "  review --lens logic_api         # 只跑逻辑与接口约定这个视角\n"
        ),
    )
    p.add_argument("range", nargs="?", help="要审查的范围，写成 A...B 或 A..B")
    p.add_argument("--staged", action="store_true", help="审查暂存区的改动")
    p.add_argument("--commit", help="审查单个提交")
    p.add_argument("--paths", nargs="+", default=[], metavar="PATH", help="只审查这些路径")
    p.add_argument("--repo", default=".", help="仓库路径，默认当前目录")
    p.add_argument("--json", action="store_true", help="输出 JSON")
    p.add_argument("--lens", type=parse_lenses, default=LENS_NAMES, metavar="LENSES",
                   help=f"只跑这些视角，逗号分隔；默认全部：{','.join(LENS_NAMES)}")
    p.add_argument("--show-nits", action="store_true", help="同时展示 nit")
    p.add_argument("--show-plausible", action="store_true",
                   help="同时展示 verifier 判为“可能成立”的问题（成立与否取决于代码里确认不了的条件）")
    p.add_argument("--no-verify", action="store_true", help="跳过 verifier（用于对比 verifier 的效果）")
    p.add_argument("--model", default=os.environ.get("REVIEW_MODEL", DEFAULT_MODEL), help=f"模型，默认 {DEFAULT_MODEL}")
    p.add_argument("--effort", default="high", help="原样传给 reasoning_effort，默认 high")
    p.add_argument("--max-diff-lines", type=int, default=1500, help="改动行数上限，默认 1500")
    p.add_argument("--concurrency", type=int, default=4, help="verifier 并发数，默认 4")
    p.add_argument("--no-strict", action="store_true", help="不使用 strict 工具模式（走非 beta 地址）")
    p.add_argument("--log-file", type=Path, metavar="PATH",
                   help="把每次模型调用（发送的消息、完整回复、用量）追加到这个 JSONL 文件")
    p.add_argument("-v", "--verbose", action="store_true", help="显示工具调用、丢弃的候选和验证依据")
    p.add_argument("-q", "--quiet", action="store_true", help="不输出进度")
    return p


def parse_lenses(text: str) -> tuple[str, ...]:
    """解析逗号分隔的审查视角字符串，自动去重并校验名称合法性。

    例如 ``logic_api,security_concurrency`` → ``("logic_api", "security_concurrency")``。
    """
    names = tuple(dict.fromkeys(x.strip() for x in text.split(",") if x.strip()))
    unknown = [x for x in names if x not in LENS_NAMES]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"没有视角 {', '.join(unknown) or '（空）'}，可选：{', '.join(LENS_NAMES)}")
    return names


def spec_from_args(args: argparse.Namespace) -> DiffSpec:
    """将解析后的 CLI 参数转换为对应的 ``DiffSpec``；同时指定多种范围时抛出 ``ValueError``。"""
    chosen = sum(bool(x) for x in (args.range, args.staged, args.commit))
    if chosen > 1:
        raise ValueError("范围、--staged、--commit 只能选一个")
    if args.staged:
        return DiffSpec("staged", paths=args.paths)
    if args.commit:
        return DiffSpec("commit", commit=args.commit, paths=args.paths)
    if args.range:
        return DiffSpec("range", range=args.range, paths=args.paths)
    return DiffSpec("worktree", paths=args.paths)


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口：解析参数、初始化客户端与调用日志、运行审查并按约定返回退出码。"""
    args = build_parser().parse_args(argv)

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    def tool_log(msg: str) -> None:
        if args.verbose and not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    try:
        spec = spec_from_args(args)
        root = repo_root(Path(args.repo))
        # 若环境变量未设置 API Key，仅从当前工作目录的 .env 按需读取该变量
        if not os.environ.get(API_KEY_VAR):
            key = read_env_file_value(Path.cwd() / ".env", API_KEY_VAR)
            if key:
                os.environ[API_KEY_VAR] = key
        llm = DeepSeekClient(args.model, strict_tools=not args.no_strict)
    except (ValueError, GitError, LLMError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_ERROR

    config = ReviewConfig(
        lenses=args.lens,
        effort=args.effort,
        verify=not args.no_verify,
        show_nits=args.show_nits,
        show_plausible=args.show_plausible,
        verifier_concurrency=args.concurrency,
        strict_tools=not args.no_strict,
        max_diff_lines=args.max_diff_lines,
    )
    try:
        calls = CallLog(args.log_file) if args.log_file else None
    except OSError as exc:
        print(f"错误：打不开调用日志 {args.log_file}：{exc}", file=sys.stderr)
        return EXIT_ERROR
    interrupted = False
    try:
        result = run_review(root, spec, llm, config, log=log, tool_log=tool_log,
                            trace=calls.trace() if calls else None)
    except ReviewAborted as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if calls:
            calls.close()
            if calls.failure:
                print(f"警告：调用日志写到一半失败，之后的调用没有记录：{calls.failure}", file=sys.stderr)
    if interrupted:
        print("已中断", file=sys.stderr, flush=True)
        # 仍在等待模型响应的工作线程已被通知停止，但不会被阻塞等待；正常 return 会触发 Python
        # 退出时 join 线程池非守护线程，而在高推理强度下单次等待可能长达数分钟，因此直接 os._exit。
        os._exit(EXIT_ERROR)

    if args.json:
        print(json.dumps(to_json(result), ensure_ascii=False, indent=2))
    else:
        print(render_text(result, color=sys.stdout.isatty(), verbose=args.verbose), end="")

    if not result.reviewer_ok:
        return EXIT_ERROR
    return EXIT_FINDINGS if any(f.severity == "important" for f in result.findings) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
