"""Typed contracts of the QA pipeline. LLM answers must validate against these models (CR-2)."""

from __future__ import annotations

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.qa.rubric import STAGES

Speaker = Literal["agent", "customer"]
Severity = Literal["low", "medium", "high", "critical"]
Queue = Literal["auto_pass", "human_review", "urgent"]
StageName = Literal["greeting", "understanding", "accuracy", "handoff", "closing"]
FactField = Literal["price", "address", "hours", "slot", "phone", "booking_status", "other"]
Verdict = Literal["match", "mismatch", "unverifiable", "unsourced"]

SEVERITY_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(_Strict):
    index: int
    speaker: Speaker
    text: str


class Fact(_Strict):
    """One value from the client's own data: the only source a claim is checked against."""

    field: FactField
    subject: str | None = None
    value: str


class CallForQA(_Strict):
    """Everything QA needs about a finished call. Provided through ``CallSource``."""

    call_id: UUID
    synthetic: bool = False
    turns: list[Turn] = Field(min_length=1)
    facts: list[Fact] = []
    booking_confirmed: bool = False
    transferred: bool = False


class CallSummary(_Strict):
    intent: Literal["booking", "information", "order", "complaint", "other"]
    resolution: Literal["resolved", "partially_resolved", "unresolved", "transferred"]
    callback_needed: bool
    sentiment: Literal["positive", "neutral", "negative"]


class StageScore(_Strict):
    stage: StageName
    score: int = Field(ge=0)
    max_score: int = Field(gt=0)
    error_codes: list[str] = []
    rationale: str


class Scorecard(_Strict):
    stages: list[StageScore]
    overall_comment: str

    @field_validator("stages")
    @classmethod
    def _all_stages(cls, value: list[StageScore]) -> list[StageScore]:
        names = [stage.stage for stage in value]
        if sorted(names) != sorted(STAGES):
            raise ValueError("every stage must appear exactly once")
        for stage in value:
            if stage.score > stage.max_score:
                raise ValueError(f"{stage.stage}: score above max")
        return sorted(value, key=lambda stage: STAGES.index(stage.stage))


class AgentClaim(_Strict):
    """A factual statement the agent made. The LLM extracts it; code compares it."""

    turn_index: int
    quote: str
    field: FactField
    subject: str | None = None
    value: str


class LLMJudgment(_Strict):
    check_id: str
    passed: bool
    evidence: str = ""


class ClaimsAndJudgments(_Strict):
    claims: list[AgentClaim]
    judgments: list[LLMJudgment]


class CheckedClaim(BaseModel):
    claim: AgentClaim
    source_value: str | None
    verdict: Verdict
    note: str = ""


class FactCheckResult(BaseModel):
    checked: list[CheckedClaim] = []


class Flag(BaseModel):
    source: Literal["rule", "llm_check", "fact_check"]
    id: str
    title: str
    severity: Severity
    error_code: str | None = None
    turn_index: int | None = None
    evidence: str = ""
    disputed: bool = False


class Correction(_Strict):
    stage: StageName
    corrected_score: int = Field(ge=0)
    add_error_codes: list[str] = []
    remove_error_codes: list[str] = []
    reason: str


class CriticReview(_Strict):
    verdict: Literal["agree", "partially_agree", "disagree"]
    corrections: list[Correction] = []
    disputed_flags: list[str] = []
    missed_issues: list[str] = []
    comment: str


class TriageDecision(BaseModel):
    queue: Queue
    reasons: list[str]
    reason_codes: list[str] = []
    policy_version: str = ""


class QAResult(BaseModel):
    call_id: UUID
    synthetic: bool
    provider: str
    summary: CallSummary
    scorecard: Scorecard
    final_stages: list[StageScore]
    score_pct: float
    fact_check: FactCheckResult
    critic: CriticReview
    flags: list[Flag]
    error_codes: list[str]
    triage: TriageDecision
    booked: bool
    transferred: bool
