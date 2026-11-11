"""Typed contracts for every pipeline step (Pydantic v2).

LLM steps return JSON that must validate against these models. Deterministic steps produce
them directly. The final `CallResult` is what the CLI writes and the API returns.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Speaker = Literal["agent", "customer"]
Severity = Literal["low", "medium", "high", "critical"]
SEVERITY_ORDER: dict[str, int] = {"low": 0, "medium": 1, "high": 2, "critical": 3}

StageName = Literal[
    "greeting", "identity_verification", "answer_accuracy", "escalation_handling", "closing"
]
STAGES: tuple[str, ...] = (
    "greeting",
    "identity_verification",
    "answer_accuracy",
    "escalation_handling",
    "closing",
)
Queue = Literal["auto_pass", "human_review", "urgent"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- input


class Turn(_Strict):
    index: int
    speaker: Speaker
    start: float = Field(ge=0, description="seconds from call start")
    end: float = Field(ge=0)
    text: str


class CallMetadata(BaseModel):
    started_at: datetime
    duration_sec: float | None = None
    direction: Literal["inbound", "outbound"] = "inbound"
    caller_number: str | None = None
    agent_name: str | None = None
    agent_version: str | None = None
    language: str = "en-US"
    policy_number_hint: str | None = Field(
        None, description="policy matched by the telephony/CRM layer (e.g. by caller ID)"
    )


class CallLabels(BaseModel):
    scenario: str | None = None
    expected_triage: Queue | None = None


class CallTranscript(BaseModel):
    call_id: str
    synthetic: bool = False
    metadata: CallMetadata
    labels: CallLabels | None = None
    turns: list[Turn] = Field(min_length=1)

    def agent_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == "agent"]


# --------------------------------------------------------------------------- CRM


class Coverage(BaseModel):
    code: str
    name: str
    included: bool
    limit: str | None = None
    deductible: int | float | str | None = None
    aliases: list[str] = []


class Insured(BaseModel):
    first_name: str
    last_name: str
    dob: str
    zip: str


class Premium(BaseModel):
    amount: float
    frequency: Literal["monthly", "semiannual", "annual"]


class Billing(BaseModel):
    next_due_date: str
    amount_due: float
    autopay: bool
    last_payment_date: str | None = None


class ClaimRecord(BaseModel):
    claim_number: str
    type: str
    date_of_loss: str
    status: str
    adjuster_assigned: bool = False


class PolicyRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    policy_number: str
    line: Literal["auto", "home"]
    status: str
    insured: Insured
    effective_date: str
    expiration_date: str
    premium: Premium
    billing: Billing
    coverages: list[Coverage]
    claims: list[ClaimRecord] = []


# --------------------------------------------------------------------------- step 1: extract

Intent = Literal[
    "billing",
    "coverage_question",
    "claim_fnol",
    "claim_status",
    "policy_change",
    "cancellation",
    "other",
]


class Entity(_Strict):
    type: str = Field(description="e.g. person, vehicle, date, amount, claim_number, location")
    value: str


class CallRecord(_Strict):
    """Structured record to write back to the CRM activity log."""

    intent: Intent
    policy_number: str | None
    entities: list[Entity] = []
    resolution: Literal["resolved", "partially_resolved", "unresolved", "transferred"]
    resolution_note: str
    callback_needed: bool
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str = Field(description="2-3 sentences, neutral tone")

    @field_validator("policy_number")
    @classmethod
    def _norm_policy(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip().upper().replace(" ", "")
        return v or None


# --------------------------------------------------------------------------- step 2: scorer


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
    def _all_stages(cls, v: list[StageScore]) -> list[StageScore]:
        names = [s.stage for s in v]
        missing = [s for s in STAGES if s not in names]
        if missing or len(names) != len(set(names)):
            raise ValueError(f"need each stage exactly once, missing={missing}")
        for s in v:
            if s.score > s.max_score:
                raise ValueError(f"{s.stage}: score {s.score} > max {s.max_score}")
        return sorted(v, key=lambda s: STAGES.index(s.stage))


# --------------------------------------------------------------------------- step 3: fact check

ClaimField = Literal[
    "deductible",
    "premium",
    "amount_due",
    "due_date",
    "last_payment_date",
    "coverage_included",
    "coverage_limit",
    "policy_status",
    "effective_date",
    "expiration_date",
    "claim_status",
    "other",
]


class AgentClaim(_Strict):
    """A factual statement the AGENT made about the customer's policy."""

    turn_index: int
    quote: str = Field(description="exact words from the agent turn")
    field: ClaimField
    coverage_name: str | None = Field(
        None, description="which coverage the claim is about, for deductible/coverage_* fields"
    )
    value: str = Field(description="the value the agent stated, e.g. '$500', 'yes', 'Nov 15'")


class LLMJudgment(_Strict):
    check_id: str
    passed: bool
    evidence: str = Field(description="short quote or reason; empty if passed")


class ClaimsAndJudgments(_Strict):
    """One LLM call serves both fact-check (claim extraction) and compliance judgment."""

    claims: list[AgentClaim]
    judgments: list[LLMJudgment]


class CheckedClaim(BaseModel):
    claim: AgentClaim
    crm_value: str | None
    verdict: Literal["match", "mismatch", "unverifiable"]
    note: str = ""


class FactCheckResult(BaseModel):
    checked: list[CheckedClaim] = []

    @property
    def mismatches(self) -> list[CheckedClaim]:
        return [c for c in self.checked if c.verdict == "mismatch"]


# --------------------------------------------------------------------------- step 4: compliance


class Flag(BaseModel):
    """Anything that should be looked at: rule hit, failed LLM check, fact mismatch."""

    source: Literal["rule", "llm_check", "fact_check"]
    id: str
    title: str
    severity: Severity
    error_code: str | None = None
    turn_index: int | None = None
    evidence: str = ""


class ComplianceResult(BaseModel):
    rule_hits: list[Flag] = []
    llm_flags: list[Flag] = []
    llm_judgments: list[LLMJudgment] = []
    rules_version: str = ""


# --------------------------------------------------------------------------- step 5: critic


class Correction(_Strict):
    stage: StageName
    corrected_score: int = Field(ge=0)
    add_error_codes: list[str] = []
    remove_error_codes: list[str] = []
    reason: str


class CriticReview(_Strict):
    verdict: Literal["agree", "partially_agree", "disagree"]
    corrections: list[Correction] = []
    disputed_flags: list[str] = Field(
        [], description="ids of fact-check or LLM flags the critic believes are false positives"
    )
    missed_issues: list[str] = Field([], description="issues the scorer missed, plain text")
    comment: str


# --------------------------------------------------------------------------- step 6: triage


class TriageDecision(BaseModel):
    queue: Queue
    reasons: list[str]
    policy_version: str = ""


# --------------------------------------------------------------------------- cost + result


class LLMUsage(BaseModel):
    step: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: int = 0
    cached: bool = Field(False, description="served from the local disk cache (free re-run)")
    attempts: int = 1


class CostSummary(BaseModel):
    llm_calls: list[LLMUsage] = []

    @property
    def total_cost_usd(self) -> float:
        """Cost as originally billed, even if this run was served from cache."""
        return round(sum(c.cost_usd for c in self.llm_calls), 6)

    @property
    def run_cost_usd(self) -> float:
        return round(sum(c.cost_usd for c in self.llm_calls if not c.cached), 6)

    @property
    def total_tokens(self) -> int:
        return sum(
            c.input_tokens + c.output_tokens + c.cache_read_tokens + c.cache_creation_tokens
            for c in self.llm_calls
        )


class CallResult(BaseModel):
    call_id: str
    synthetic: bool
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    provider: str
    policy_number: str | None
    crm_found: bool
    record: CallRecord
    scorecard: Scorecard
    fact_check: FactCheckResult
    compliance: ComplianceResult
    critic: CriticReview
    final_stages: list[StageScore]
    score_pct: float
    flags: list[Flag]
    error_codes: list[str]
    triage: TriageDecision
    expected_triage: Queue | None = None
    cost: CostSummary
    cost_total_usd: float = 0.0
    tokens_total: int = 0
    transcript: CallTranscript
