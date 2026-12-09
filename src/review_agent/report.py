"""审查结果的终端文本格式化与 JSON 序列化输出。"""

from __future__ import annotations

from typing import Any

from .models import Finding
from .pipeline import ReviewResult

# ANSI 终端颜色/样式转义码映射（按严重程度与文本层次着色）
_COLORS = {"important": "31", "pre_existing": "33", "nit": "36", "dim": "2", "bold": "1"}
# 验证结论对应的中文展示标签
_VERDICT_LABEL = {"confirmed": "已确认", "plausible": "可能成立", None: "未验证"}


def _c(text: str, code: str, color: bool) -> str:
    """按需为文本包裹 ANSI 颜色转义序列。"""
    return f"\033[{_COLORS.get(code, code)}m{text}\033[0m" if color else text


def render_text(result: ReviewResult, *, color: bool = False, verbose: bool = False) -> str:
    """将 ``ReviewResult`` 渲染为人类可读的终端报告文本。"""
    lines: list[str] = []
    # 头部范围摘要与脱敏提醒
    skipped = f"，跳过 {len(result.skipped)} 个文件" if result.skipped else ""
    lenses = f"；视角：{'、'.join(r.lens for r in result.reviewers)}" if result.reviewers else ""
    lines.append(
        f"审查范围：{result.description}，{len(result.files)} 个文件，"
        f"+{result.additions}/-{result.deletions} 行{skipped}{lenses}"
    )
    if result.redactions:
        lines.append(_c(f"注意：diff 中有 {result.redactions} 处疑似密钥，发送前已打码", "33", color))
    lines.append("")

    # 按严重程度分组输出所有可见问题
    groups = [
        ("important", "本次改动引入的问题"),
        ("pre_existing", "改动前已存在的问题"),
        ("nit", "小问题"),
    ]
    shown = 0
    for severity, title in groups:
        items = [f for f in result.findings if f.severity == severity]
        if not items:
            continue
        lines.append(_c(f"{title}（{len(items)}）", "bold", color))
        for f in items:
            lines.extend(_render_finding(f, color, verbose))
            shown += 1
        lines.append("")

    # 审查完整性告警或“未发现问题”提示
    if not result.reviewer_ok:
        lines.append(_c("审查未完成，以下结果可能不全：", "31", color))
        for inc in result.incomplete:
            if inc.stage.startswith("reviewer"):
                lines.append(f"  {inc.stage}：{inc.status} {inc.error}".rstrip())
        lines.append("")
    elif shown == 0:
        lines.append("未发现问题。")
        lines.append("")

    # 验证、去重未完成警告及隐藏项/详细调试信息（verbose 模式）
    unverified = [i for i in result.incomplete if i.stage == "verifier"]
    if unverified:
        lines.append(_c(f"{len(unverified)} 条问题验证未完成，已按“未验证”保留。", "33", color))
    for inc in result.incomplete:
        if inc.stage == "dedupe":
            lines.append(_c(f"跨视角去重没有完成（{inc.status}），不同视角报告的同一个问题可能重复出现。", "33", color))
    if result.hidden_plausible:
        lines.append(_c(f"另有 {len(result.hidden_plausible)} 条“可能成立”的问题未展示（成立与否取决于代码里确认不了的条件），"
                        "加 --show-plausible 查看。", "dim", color))
    if result.hidden_nits:
        lines.append(_c(f"另有 {result.hidden_nits} 条 nit 未展示，加 --show-nits 查看。", "dim", color))
    if verbose and len(result.reviewers) > 1:
        lines.append(_c("各视角：" + "；".join(
            f"{r.lens} {r.turns} 轮、{r.tool_calls} 次工具调用、提交 {r.submitted} 条"
            + ("" if r.status == "ok" else f"（未完成：{r.status}）") for r in result.reviewers), "dim", color))
    if verbose and result.dropped:
        lines.append(_c(f"已丢弃 {len(result.dropped)} 条候选：", "dim", color))
        for d in result.dropped:
            lines.append(_c(f"  {d.finding.file}:{d.finding.line} {d.finding.summary} —— {d.reason}", "dim", color))
    if verbose and result.skipped:
        lines.append(_c("跳过的文件：" + "，".join(f"{p}（{r}）" for p, r in result.skipped), "dim", color))
    lines.append(_c(_usage_line(result), "dim", color))
    return "\n".join(lines).rstrip() + "\n"


def _render_finding(f: Finding, color: bool, verbose: bool) -> list[str]:
    """将单条 ``Finding`` 格式化为终端多行文本。"""
    head = f"[{f.severity}] {f.file}:{f.line}  {f.summary}   ({f.category}，{_VERDICT_LABEL.get(f.verdict, f.verdict)})"
    out = [_c(head, f.severity, color)]
    out.append(_field("失败场景", f.failure_scenario))
    if f.suggested_fix.strip():
        out.append(_field("修复建议", f.suggested_fix))
    if f.note:
        out.append(_c(_field("备注", f.note), "dim", color))
    if verbose and f.evidence:
        out.append(_c(_field("验证依据", f.evidence), "dim", color))
    return out


def _field(label: str, text: str) -> str:
    """格式化 ``  label：text`` 字段块：过滤空行，并将续行缩进对齐到正文下方。"""
    lines = [ln.rstrip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return f"  {label}："
    return "\n".join([f"  {label}：{lines[0]}", *(f"    {ln}" for ln in lines[1:])])


def _usage_line(result: ReviewResult) -> str:
    """拼装报告末尾的模型用量、缓存命中率、耗时与估算费用摘要行。"""
    u = result.usage
    parts = [f"模型 {result.model}", f"请求 {u.requests} 次", f"输入 {u.input_tokens:,} token"]
    rate = u.cache_hit_rate
    if rate is not None:
        parts[-1] += f"（缓存命中 {rate:.0%}）"
    parts.append(f"输出 {u.output_tokens:,} token")
    parts.append(f"耗时 {result.elapsed:.0f} 秒")
    cost = u.estimate_cost(result.model)
    if cost is not None:
        parts.append(f"费用约 ${cost:.3f}（按高峰价估算，为上限）")
    return "用量：" + "，".join(parts)


def to_json(result: ReviewResult) -> dict[str, Any]:
    """将 ``ReviewResult`` 转换为可 JSON 序列化的结构化字典（对应 ``--json`` 输出）。"""
    u = result.usage
    return {
        "scope": {
            "description": result.description,
            "snapshot": {"kind": result.snapshot.kind, "commit": result.snapshot.commit},
            "files": [f.path for f in result.files],
            "additions": result.additions,
            "deletions": result.deletions,
            "skipped": [{"path": p, "reason": r} for p, r in result.skipped],
            "redactions": result.redactions,
        },
        "complete": result.reviewer_ok,
        "lenses": [
            {"lens": r.lens, "status": r.status, "error": r.error, "turns": r.turns, "tool_calls": r.tool_calls,
             "submitted": r.submitted}
            for r in result.reviewers
        ],
        "findings": [f.model_dump() for f in result.findings],
        "hidden_nits": result.hidden_nits,
        "hidden_plausible": [f.model_dump() for f in result.hidden_plausible],
        "dropped": [{"reason": d.reason, **d.finding.model_dump()} for d in result.dropped],
        "incomplete": [
            {"stage": i.stage, "status": i.status, "error": i.error, "finding": i.finding.model_dump() if i.finding else None}
            for i in result.incomplete
        ],
        "usage": {
            "model": result.model,
            "requests": u.requests,
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "cache_hit_tokens": u.cache_hit_tokens,
            "cache_miss_tokens": u.cache_miss_tokens,
            "estimated_cost_usd_peak": u.estimate_cost(result.model),
            "elapsed_seconds": round(result.elapsed, 1),
            "reviewer_turns": result.reviewer_turns,
            "reviewer_tool_calls": result.reviewer_tool_calls,
        },
    }
