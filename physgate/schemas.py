"""Pydantic v2 schemas for PhysGate contracts, verification, auditing, and telemetry."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

Discipline = Literal["structural", "civil", "electrical", "mechanical", "general"]
UnitSystem = Literal["SI", "Imperial", "mixed", "unknown"]
Severity = Literal["critical", "major", "minor", "info"]
VerdictKind = Literal["PASS", "FAIL", "PARTIAL"]
PhysGateMode = Literal[
    "baseline",
    "spec_state",
    "verifier",
    "full",
    "exp_strict_loop",
    "exp_multi_draft",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class DeliverableSpec(BaseModel):
    """Expected deliverable artifact extracted from a task prompt."""

    path: str
    fmt: str = "text"
    required: bool = True
    description: str = ""
    min_bytes: int = 1


class TaskSpec(BaseModel):
    """Structured task contract persisted to spec.json."""

    task_id: str
    discipline: Discipline = "general"
    deliverables: list[DeliverableSpec] = Field(default_factory=list)
    unit_system: UnitSystem = "unknown"
    standards_cited: list[str] = Field(default_factory=list)
    hard_constraints: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    required_headers: list[str] = Field(default_factory=list)
    expected_numeric_keys: list[str] = Field(default_factory=list)
    summary: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class CheckResult(BaseModel):
    """Single deterministic check outcome."""

    name: str
    passed: bool
    severity: Severity = "major"
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    message: str = ""
    target: str = ""
    failure_tag: str = ""


class VerifyReport(BaseModel):
    """Aggregated zero-LLM deterministic verification report."""

    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    checks: list[CheckResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    numeric_facts: dict[str, float] = Field(default_factory=dict)
    failure_tags: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)


class DefectItem(BaseModel):
    """Specific actionable defect reported by the blind auditor."""

    defect_id: str
    severity: Severity = "major"
    target: str = ""
    description: str
    suggested_fix: str = ""
    is_hard_constraint: bool = False
    failure_tag: str = "auditor_defect"


class HardConstraintCheck(BaseModel):
    """Evidence-backed PASS/FAIL check for a single hard constraint (binary gate G)."""

    constraint: str
    verdict: Literal["PASS", "FAIL"]
    evidence: str = ""


class AuditVerdict(BaseModel):
    """Structured output of the blind auditor."""

    verdict: VerdictKind
    hard_constraint_checks: list[HardConstraintCheck] = Field(default_factory=list)
    defects: list[DefectItem] = Field(default_factory=list)
    rationale: str = ""
    raw_text: str = ""


class StateRecord(BaseModel):
    """Compact on-disk task state stored at /tmp/physgate/<task_id>/state.json."""

    task_id: str
    mode: PhysGateMode = "full"
    step: int = 0
    best_score: float = -1.0
    best_step: int = 0
    repair_count: int = 0
    completed_deliverables: list[str] = Field(default_factory=list)
    active_defects: list[DefectItem] = Field(default_factory=list)
    last_summary: str = ""
    notes: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class TaskTelemetry(BaseModel):
    """Per-task execution telemetry written as JSONL."""

    task_id: str
    mode: PhysGateMode = "full"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    calls: int = 0
    errors_400: int = 0
    retries: int = 0
    final_score: float = 0.0
    best_step: int = 0
    repair_count: int = 0
    elapsed_sec: float = 0.0
    circuit_breaker_reason: str = ""
    failure_tags: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
