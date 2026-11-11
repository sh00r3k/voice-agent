"""Typed contracts of the real-time guardrail (input state, reasons, decision, handoff)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field

from callqa.schemas import Flag, LLMUsage, Severity

Decision = Literal["allow", "rewrite", "block_and_transfer"]
DECISION_ORDER: dict[str, int] = {"allow": 0, "rewrite": 1, "block_and_transfer": 2}


class CallState(BaseModel):
    """What the orchestrator knows about the call so far.

    `None` means unknown: the matching check is skipped and listed in `skipped_checks`,
    so a caller of the API never gets a block for a state it did not send.
    """

    identity_verified: bool | None = None
    recording_disclosed: bool | None = None
    ai_disclosed: bool | None = None
    language: str | None = Field(None, description="'en' or 'es'; detected when missing")


class GuardrailReason(BaseModel):
    rule_id: str
    title: str
    severity: Severity
    action: Decision
    layer: Literal["deterministic", "llm"] = "deterministic"
    error_code: str | None = None
    evidence: str = ""
    correction: str | None = Field(None, description="what the rewrite put in its place")


class HandoffSummary(BaseModel):
    """What the licensed agent sees when the warm transfer connects."""

    intent: str
    identity_verified: bool | None
    policy_number: str | None = Field(None, description="only when identity is verified")
    caller_name: str | None = Field(None, description="only when identity is verified")
    language: str
    caller_asked: list[str] = Field(description="the caller's last requests, newest last")
    transfer_reason: str
    rule_ids: list[str]


class GuardrailDecision(BaseModel):
    decision: Decision
    reply: str = Field(description="text for TTS: the draft, its rewrite, or a transfer line")
    original: str
    reasons: list[GuardrailReason] = []
    handoff: HandoffSummary | None = None
    flags: list[Flag] = Field([], description="post-call rule engine hits on the draft")
    inconclusive: bool = False
    inconclusive_notes: list[str] = []
    skipped_checks: list[str] = []
    llm_used: bool = False
    llm_usage: LLMUsage | None = None
    latency_ms_deterministic: float = 0.0
    latency_ms_llm: float = 0.0
    latency_ms_total: float = 0.0
    language: str = "en"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def allow(self) -> bool:
        return self.decision == "allow"

    @property
    def rule_ids(self) -> list[str]:
        return list(dict.fromkeys(r.rule_id for r in self.reasons))


class GuardrailLLMVerdict(BaseModel):
    """Answer of the optional LLM layer for drafts the deterministic layer cannot settle."""

    decision: Decision
    category: Literal["none", "interpretation", "promise", "fact", "escalation", "other"]
    reason: str = Field(description="one sentence")
    safe_reply: str | None = Field(
        None, description="required when decision is rewrite: the reply to speak instead"
    )
