"""Schema cho structured output cua cac agent."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class NwdafArguments(BaseModel):
    """Tham so tool NWDAF; giu co dinh de structured output cua OpenAI hop le."""

    model_config = ConfigDict(extra="forbid")

    scenario: str | None = Field(default=None, description="normal_week | ...")
    task: str | None = Field(default=None, description="anomaly | sla | forecast | rootcause")
    threshold: float | None = Field(default=None, description="nguong xac suat tuy chon")
    limit: int | None = Field(default=None, description="so dong, toi da 20")
    cell_id: str | None = Field(default=None, description="loc theo cell")
    slice_id: str | None = Field(default=None, description="loc theo slice")
    only_anomaly: bool | None = Field(default=None, description="chi giu dong anomaly")


class NwdafCall(BaseModel):
    """Mot tool NWDAF MCP can goi."""

    tool: str = Field(description="ten tool, vd nwdaf_anomaly_alerts")
    arguments: NwdafArguments = Field(
        default_factory=NwdafArguments, description="arguments dung schema cua tool",
    )


class Plan(BaseModel):
    """Ket qua phan tich cau hoi cua Supervisor."""

    language: str = Field(default="vi", description="vi | en")
    intent: str = Field(
        default="lookup",
        description="lookup | compare | procedure | definition | other",
    )
    specs: list[str] = Field(default_factory=list, description="vd ['23.501']")
    section: str = Field(default="", description="so dieu khoan neu co, vd '5.7.1'")
    keywords: list[str] = Field(default_factory=list, description="thuat ngu ky thuat")
    sub_queries: list[str] = Field(default_factory=list, description="1-3 truy van doc lap")
    needs_history: bool = Field(default=False, description="cau hoi noi tiep can ngu canh")
    nwdaf_calls: list[NwdafCall] = Field(
        default_factory=list,
        description="0-3 tool NWDAF can goi; de rong cho cau hoi spec thuan tuy",
    )


class Grade(BaseModel):
    """Ket qua cham do lien quan cua evidence."""

    relevant: list[int] = Field(default_factory=list, description="index 1-based cua chunk lien quan")
    sufficient: bool = Field(default=False, description="du thong tin de tra loi chua")
    missing: str = Field(default="", description="thong tin con thieu (neu co)")


class Verdict(BaseModel):
    """Ket qua kiem chung cau tra loi."""

    ok: bool = True
    issues: list[str] = Field(default_factory=list)
    unsupported: list[int] = Field(default_factory=list, description="so hieu citation khong co can cu")


class Citation(BaseModel):
    rank: int
    chunk_id: str
    spec: str
    version: str
    section: str
    section_path: str
    title: str
    score: float
    source: str
    snippet: str
    source_type: str = "local"
    url: str = ""
    retrieved_at: str = ""
