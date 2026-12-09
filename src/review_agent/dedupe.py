"""跨视角去重：不同视角可能在代码相近位置报告同一个底层缺陷。

首先由纯代码筛选待判重分组：同一文件中来自不同视角、且行号间距不超过
``CROSS_LENS_WINDOW`` 的问题会被连通聚成一组。随后仅发起一次低推理强度、无只读工具的
大模型调用，判断组内哪些问题描述同一缺陷；代码会保留每个重复簇中排序优先级最高的那条，
并丢弃其余条目。同一视角产出的两条问题永远不会被合并（即便通过第三方问题或传递链也不行），
因为同一 reviewer 已将它们作为独立问题报告（同视角重复由流水线的纯代码近邻检查处理）。
"""

from __future__ import annotations

from dataclasses import dataclass

from .agent_loop import AgentResult, AgentSpec, run_agent
from .calllog import Trace
from .llm import LLMClient
from .models import Finding, SubmitDuplicates
from .prompts import DEDUPE_NUDGE, DEDUPE_SYSTEM, dedupe_user_message
from .tools import SUBMIT_DUPLICATES, SUBMIT_DUPLICATES_TOOL, ToolRegistry

# 判定不同视角问题“位置相近”的最大行号差（与评测集匹配 gold bug 的窗口保持一致）
CROSS_LENS_WINDOW = 5
# 跨视角去重仅比对文字描述，使用低推理强度即可
DEDUPE_EFFORT = "low"
# 最多 2 轮：首轮直接提交，若忘记调用提交工具则再催促 1 轮
DEDUPE_MAX_TURNS = 2
# 去重响应单次最大输出 token 数
DEDUPE_MAX_TOKENS = 8_000


@dataclass
class Duplicate:
    """跨视角去重识别出的一条重复关系记录。"""

    dropped: Finding  # 被合并丢弃的问题
    kept: Finding  # 最终保留的代表问题
    reason: str  # 模型给出的合并理由


def nearby_groups(findings: list[Finding], window: int = CROSS_LENS_WINDOW) -> list[list[Finding]]:
    """使用并查集将同文件、不同视角且行号差不超过 ``window`` 的问题聚为若干组。

    仅返回包含至少 2 条问题的分组；组间及组内成员均保持 ``findings`` 的原始顺序。
    """
    parent = list(range(len(findings)))

    def root(i: int) -> int:
        # 路径压缩查找并查集根节点
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(findings):
        for j in range(i + 1, len(findings)):
            b = findings[j]
            if a.file == b.file and a.lens != b.lens and abs(a.line - b.line) <= window:
                parent[root(j)] = root(i)
    groups: dict[int, list[Finding]] = {}
    for i, f in enumerate(findings):
        groups.setdefault(root(i), []).append(f)
    return [g for g in groups.values() if len(g) > 1]


def find_duplicates(
    llm: LLMClient,
    findings: list[Finding],
    *,
    strict_tools: bool,
    trace: Trace | None = None,
) -> tuple[list[Duplicate], AgentResult | None]:
    """识别不同视角之间的重复问题，返回 ``(Duplicate 列表, agent 运行结果)``。

    若不存在跨视角的近邻候选组，则不调用模型，直接返回 ``([], None)``；
    若模型调用失败，采取保守策略不丢弃任何问题，并通过 ``AgentResult`` 返回失败原因。
    """
    groups = nearby_groups(findings)
    if not groups:
        return [], None
    by_id: dict[str, Finding] = {}
    group_of: dict[str, int] = {}
    labelled: list[list[tuple[str, Finding]]] = []
    # 为待比较的问题分配临时编号 F1, F2, ...，并记录其所属分组索引
    for n, group in enumerate(groups):
        items = []
        for f in group:
            fid = f"F{len(by_id) + 1}"
            by_id[fid], group_of[fid] = f, n
            items.append((fid, f))
        labelled.append(items)
    spec = AgentSpec(
        system=DEDUPE_SYSTEM,
        user=dedupe_user_message(labelled),
        registry=ToolRegistry([SUBMIT_DUPLICATES_TOOL]),
        submit_tool=SUBMIT_DUPLICATES,
        submit_model=SubmitDuplicates,
        max_turns=DEDUPE_MAX_TURNS,
        effort=DEDUPE_EFFORT,
        max_tokens=DEDUPE_MAX_TOKENS,
        strict_tools=strict_tools,
        nudge=DEDUPE_NUDGE,
    )
    result = run_agent(llm, spec, trace=trace)
    if not isinstance(result.output, SubmitDuplicates):
        return [], result
    return apply_sets(result.output, by_id, group_of), result


def apply_sets(answer: SubmitDuplicates, by_id: dict[str, Finding], group_of: dict[str, int]) -> list[Duplicate]:
    """将模型返回的重复集合转换为最终的丢弃列表。

    规则如下：
    - 忽略未知编号；若有效编号不足 2 个或跨越了不同近邻组，整条集合直接忽略；
    - 已合并的问题会形成一个个缺陷簇，每簇由优先级最高的代表项领衔，且最多包含每个视角各 1 条问题；
    - 合并一条集合会把成员所在簇合并，但如果合并后会出现同一视角的多条问题（即同一 reviewer
      曾分别报告过它们），则判定该合并存在疑点，整条集合保守忽略（宁留勿删）。
    """
    replaced: dict[int, Finding] = {}  # 被丢弃问题的 id() → 替代它保留的代表问题
    lenses: dict[int, set[str]] = {}  # 代表问题的 id() → 其所在缺陷簇已包含的视角集合
    reasons: dict[int, tuple[Finding, str]] = {}  # 被丢弃问题的 id() → (问题对象, 合并理由)

    def resolve(f: Finding) -> Finding:
        """沿替代链找到当前代表整个簇的最终保留问题。"""
        while id(f) in replaced:
            f = replaced[id(f)]
        return f

    for s in answer.duplicates:
        names = [i for i in dict.fromkeys(x.strip() for x in s.ids) if i in by_id]
        # 有效编号少于 2 个，或模型跨组错误归并时，忽略该集合
        if len(names) < 2 or len({group_of[i] for i in names}) > 1:
            continue
        leads = list({id(f): f for f in (resolve(by_id[i]) for i in names)}.values())
        if len(leads) < 2:
            continue
        clusters = [lenses.get(id(f), {f.lens}) for f in leads]
        joined = set().union(*clusters)
        # 并集大小小于各簇视角数之和，说明存在同视角冲突，保守放弃本次合并
        if len(joined) < sum(len(c) for c in clusters):
            continue
        kept = min(leads, key=Finding.sort_key)
        lenses[id(kept)] = joined
        for m in leads:
            if m is not kept:
                replaced[id(m)] = kept
                reasons[id(m)] = (m, s.reason.strip())
    return [Duplicate(f, resolve(f), reason) for f, reason in reasons.values()]
