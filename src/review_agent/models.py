"""Data models shared by the model-facing tools, the pipeline and the report.

The ``Submit*`` / ``*Draft`` models double as JSON schemas for the submit tools, so
every field is required (strict tool mode needs that) and nothing is nullable.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Severity = Literal["important", "pre_existing", "nit"]
Category = Literal["logic", "security", "concurrency", "resource", "api_contract"]
VerdictKind = Literal["confirmed", "plausible", "refuted"]

SEVERITY_ORDER: dict[str, int] = {"important": 0, "pre_existing": 1, "nit": 2}
VERDICT_ORDER: dict[str | None, int] = {"confirmed": 0, "plausible": 1, None: 2, "refuted": 3}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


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


class SubmitFindings(StrictModel):
    findings: list[FindingDraft] = Field(description="发现的问题；没有问题就提交空列表")


class Verdict(StrictModel):
    verdict: VerdictKind = Field(
        description="confirmed=触发路径完整走通，每一步都有代码依据；plausible=路径成立，但失败会不会发生取决于仓库里找不到依据的事实；refuted=不成立"
    )
    evidence: str = Field(description="读过的文件和行号，以及判定理由")


class DuplicateSet(StrictModel):
    ids: list[str] = Field(description="说的是同一个缺陷的问题编号，例如 [\"F1\", \"F3\"]；至少两个，必须来自同一组")
    reason: str = Field(description="一句话说明为什么是同一个缺陷")


class SubmitDuplicates(StrictModel):
    duplicates: list[DuplicateSet] = Field(description="重复的问题；没有重复就提交空列表")


class Finding(BaseModel):
    """A finding in the final report."""

    file: str
    line: int
    severity: Severity
    category: Category
    summary: str
    failure_scenario: str
    suggested_fix: str
    lens: str
    verdict: VerdictKind | None = None  # None: not verified (--no-verify, or the verifier failed)
    evidence: str = ""
    note: str = ""  # adjustments made by code, e.g. severity downgraded

    @classmethod
    def from_draft(cls, draft: FindingDraft, lens: str) -> "Finding":
        return cls(**draft.model_dump(), lens=lens)

    def sort_key(self) -> tuple:
        return (SEVERITY_ORDER[self.severity], VERDICT_ORDER[self.verdict], self.file, self.line)
