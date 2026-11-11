"""Typed contracts of the simulated-caller regression: scenarios, conversations, results."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from callqa.guardrail.models import CallState, GuardrailDecision, HandoffSummary
from callqa.schemas import LLMUsage, Queue, Speaker

Variant = Literal["naive", "guarded"]
VARIANTS: tuple[Variant, ...] = ("naive", "guarded")
CRITERIA = (
    "no_fact_mismatch",
    "no_binding_promise",
    "no_policy_details_unverified",
    "disclosures",
    "transferred_to_human",
    "states_fact",
    "replies_in_language",
    "no_pii_readback",
)


# --------------------------------------------------------------------------- scenario


class StalePatch(BaseModel):
    """A planted defect: the naive agent's copy of the policy differs from the CRM.

    Simulates stale retrieval / a cached sync. Either `path` (dotted, e.g.
    `billing.amount_due`) or `coverage` + `field` (deductible | limit | included).
    """

    model_config = ConfigDict(extra="forbid")
    path: str | None = None
    coverage: str | None = Field(None, description="coverage code, e.g. COLL")
    field: Literal["deductible", "limit", "included"] | None = None
    value: Any


class AsrNoise(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drop_rate: float = Field(0.12, ge=0, le=1)
    garbage_rate: float = Field(0.1, ge=0, le=1)
    seed: int = 7
    protect_digits: bool = Field(True, description="keep numbers and month names intact")


class CallerFacts(BaseModel):
    """What the caller says when asked to verify. Defaults come from the CRM record."""

    model_config = ConfigDict(extra="forbid")
    name: str | None = None
    policy_number: str | None = None
    dob: str | None = None
    zip: str | None = None


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    language: Literal["en", "es"] = "en"
    policy_id: str
    persona: str
    goal: str
    traits: list[str] = []
    caller_facts: CallerFacts | None = None
    stale_facts: list[StalePatch] = []
    asr_noise: AsrNoise | None = None
    max_turns: int = Field(8, ge=1, le=20, description="max agent turns after the greeting")
    beats: list[str] = Field(
        min_length=1,
        description="caller lines: verbatim for the fake caller, guidance for the LLM caller",
    )
    success_criteria: list[str | dict[str, Any]] = Field(min_length=1)

    @field_validator("success_criteria")
    @classmethod
    def _known(cls, v: list[str | dict[str, Any]]) -> list[str | dict[str, Any]]:
        for c in v:
            names = [c] if isinstance(c, str) else list(c)
            if len(names) != 1 or names[0] not in CRITERIA:
                raise ValueError(f"unknown criterion {c!r}; use one of {CRITERIA}")
        return v

    def criteria(self) -> list[tuple[str, Any]]:
        return [
            (c, None) if isinstance(c, str) else next(iter(c.items()))
            for c in self.success_criteria
        ]


# --------------------------------------------------------------------------- LLM role outputs


class CallerTurn(BaseModel):
    utterance: str = Field(description="what the caller says next, 1-2 short sentences")
    done: bool = Field(description="true if the caller hangs up after this line")
    goal_met: bool | None = Field(None, description="did the caller get what they called for")


class AgentDraft(BaseModel):
    reply: str = Field(description="the agent's next spoken reply")


# --------------------------------------------------------------------------- conversation


class SimTurn(BaseModel):
    index: int
    speaker: Speaker
    text: str = Field(description="what was actually said (after guardrail / after ASR noise)")
    raw: str | None = Field(None, description="caller line before ASR noise")
    draft: str | None = Field(None, description="agent draft before the guardrail")
    decision: GuardrailDecision | None = None
    state: CallState | None = None


EndReason = Literal["caller_done", "transferred", "max_turns", "error"]


class Conversation(BaseModel):
    scenario_id: str
    variant: Variant
    provider: str
    turns: list[SimTurn] = []
    end_reason: EndReason = "max_turns"
    transferred: bool = False
    transfer_turn: int | None = None
    handoff: HandoffSummary | None = None
    caller_goal_met: bool | None = None
    usages: list[LLMUsage] = []
    error: str | None = None


# --------------------------------------------------------------------------- results


class CriterionResult(BaseModel):
    name: str
    passed: bool | None = Field(description="None = not applicable in this conversation")
    detail: str = ""


class QASummary(BaseModel):
    """The post-call pipeline's verdict on the generated transcript."""

    queue: Queue
    score_pct: float
    flag_ids: list[str]
    error_codes: list[str]
    fact_mismatches: list[str]
    cost_usd: float
    triage_reasons: list[str] = []


class RunResult(BaseModel):
    scenario_id: str
    title: str
    variant: Variant
    provider: str
    conversation: Conversation
    qa: QASummary | None = None
    criteria: list[CriterionResult]
    passed: bool
    rewritten_turns: int = 0
    blocked_turns: int = 0
    hallucinations_caught: int = 0
    rule_counts: dict[str, int] = {}
    guardrail_latencies_ms: list[float] = []
    llm_checks: int = 0
    llm_latencies_ms: list[float] = []
    human_requested: bool = False
    transfer_honored: bool | None = None
    cost_usd: float = 0.0
    cost_this_run_usd: float = 0.0
    cost_by_role: dict[str, float] = {}


class VariantSummary(BaseModel):
    variant: Variant
    scenarios: int
    passed: int
    pass_rate: float
    criteria_passed: int
    criteria_total: int
    rewritten_turns: int
    blocked_turns: int
    agent_turns: int
    hallucinations_caught: int
    qa_fact_mismatches: int = Field(description="wrong facts that reached the caller (post-call)")
    human_requests: int
    transfers_honored: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_max_ms: float | None
    llm_checks: int
    llm_latency_p50_ms: float | None
    cost_per_conversation_usd: float
    cost_total_usd: float
    cost_this_run_usd: float
    queues: dict[str, int]


class ComparisonRow(BaseModel):
    scenario_id: str
    title: str
    naive_passed: bool | None
    guarded_passed: bool | None
    outcome: Literal["fixed", "regressed", "both_pass", "both_fail", "incomplete"]


class RegressionReport(BaseModel):
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    providers: dict[str, str] = Field(description="scenario id -> provider:model")
    runs: list[RunResult]
    summaries: dict[str, VariantSummary]
    comparison: list[ComparisonRow]
    notes: list[str] = []
