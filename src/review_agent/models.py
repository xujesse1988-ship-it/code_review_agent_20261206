"""模型工具、主流水线与报告输出共用的数据模型。

``Submit*`` 与 ``*Draft`` 模型同时充当提交工具的 JSON Schema，因此其中所有字段均为必填
（DeepSeek 严格工具模式要求如此）且不可为 null。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# 缺陷严重度等级
Severity = Literal["important", "pre_existing", "nit"]
# 缺陷所属分类
Category = Literal["logic", "security", "concurrency", "resource", "api_contract"]
# verifier 对候选缺陷的验证结论
VerdictKind = Literal["confirmed", "plausible", "refuted"]

# 严重度排序权重（数值越小优先级越高）
SEVERITY_ORDER: dict[str, int] = {"important": 0, "pre_existing": 1, "nit": 2}
# 验证结论排序权重（数值越小优先级越高）
VERDICT_ORDER: dict[str | None, int] = {"confirmed": 0, "plausible": 1, None: 2, "refuted": 3}


class StrictModel(BaseModel):
    """禁止额外未知字段的 Pydantic 基类，用于所有模型提交参数校验。"""

    model_config = ConfigDict(extra="forbid")


# 注意：以下作为工具参数的 StrictModel 子类不要修改或新增类 docstring，否则会改变 strict_schema 生成的 JSON Schema
# reviewer 提交的单条候选缺陷草稿
class FindingDraft(StrictModel):
    """One candidate defect, as the reviewer submits it."""

    file: str = Field(description="仓库相对路径，必须是 diff 中出现的文件")
    line: int = Field(description="问题所在行在新版本文件中的行号，取 diff 每行左侧标注的行号")
    severity: Severity = Field(
        description="important=本次改动引入或加重的 bug；pre_existing=改动前就存在、被本次改动触及的 bug；nit=不影响正确性的小问题"
    )
    category: Category = Field(description="缺陷类别")
    summary: str = Field(description="一句话说明缺陷")
    failure_scenario: str = Field(description="具体输入或状态 → 错误结果或崩溃")
    suggested_fix: str = Field(description="简短的修复建议；没有就填空字符串")


# reviewer 调用 submit_findings 提交的结果载体
class SubmitFindings(StrictModel):
    findings: list[FindingDraft] = Field(description="发现的问题；没有问题就提交空列表")


# verifier 调用 submit_verdict 提交的验证结论载体
class Verdict(StrictModel):
    verdict: VerdictKind = Field(
        description="confirmed=触发路径完整走通，每一步都有代码依据；plausible=路径成立，但失败会不会发生取决于仓库里找不到依据的事实；refuted=不成立"
    )
    evidence: str = Field(description="读过的文件和行号，以及判定理由")


# dedupe 返回的单组重复缺陷描述
class DuplicateSet(StrictModel):
    ids: list[str] = Field(description="说的是同一个缺陷的问题编号，例如 [\"F1\", \"F3\"]；至少两个，必须来自同一组")
    reason: str = Field(description="一句话说明为什么是同一个缺陷")


# dedupe 调用 submit_duplicates 提交的重复集合载体
class SubmitDuplicates(StrictModel):
    duplicates: list[DuplicateSet] = Field(description="重复的问题；没有重复就提交空列表")


class Finding(BaseModel):
    """最终报告及流程后处理中使用的缺陷对象，包含验证与代码校准后的元信息。"""

    file: str  # 仓库相对路径
    line: int  # 问题所在行号（新文件行号）
    severity: Severity  # 严重程度等级
    category: Category  # 缺陷类别
    summary: str  # 一句话缺陷概述
    failure_scenario: str  # 具体触发条件与错误后果
    suggested_fix: str  # 修复建议（可为空字符串）
    lens: str  # 发现该问题的审查视角名称
    verdict: VerdictKind | None = None  # 验证结论；None 表示未验证（如启用 --no-verify 或 verifier 失败）
    evidence: str = ""  # verifier 给出的代码依据与判定理由
    note: str = ""  # 纯代码逻辑附加的调整说明（例如严重度自动降级、验证未完成等）

    @classmethod
    def from_draft(cls, draft: FindingDraft, lens: str) -> "Finding":
        """将 reviewer 提交的草稿 ``FindingDraft`` 转为带视角信息的 ``Finding`` 对象。"""
        return cls(**draft.model_dump(), lens=lens)

    def sort_key(self) -> tuple:
        """返回用于去重保留和报告排序的优先级键：依次按严重度、验证结论、文件、行号升序。"""
        return (SEVERITY_ORDER[self.severity], VERDICT_ORDER[self.verdict], self.file, self.line)
