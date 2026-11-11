"""Schema of `pack.yaml`. External data, so everything passes through Pydantic (CR-2)."""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.guardrail.facts import FactKind, FactSnapshot, ResourceFact, ServiceFact
from core.guardrail.models import DEFAULT_PHRASES

WorkType = Literal["booking", "order", "intake"]
# What a confirmed tool lets the bot announce. Cancel and reschedule are not kinds of work.
ConfirmKind = Literal["booking", "order", "intake", "cancel", "reschedule"]

# These protect the caller and the law, so no pack may ever make them tenant-configurable.
PROTECTED_RULES = frozenset(
    {"G-FACT", "G-BOOKED", "G-PROMISE", "G-PII", "G-HUMAN", "G-MED", "G-LEGAL", "G-IDV", "G-DISC"}
)
CALLER_ID_FACTOR = "caller_id"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArgSpec(_Strict):
    type: Literal["string", "integer", "boolean"]
    required: bool = True
    max_length: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _length_on_strings(self) -> ArgSpec:
        if self.max_length is not None and self.type != "string":
            raise ValueError("max_length applies to strings only")
        return self


class ToolSpec(_Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    description: str
    args: dict[str, ArgSpec] = {}
    requires_identification: bool = False
    side_effect: bool = False
    confirms: ConfirmKind | None = None

    @model_validator(mode="after")
    def _confirm_needs_side_effect(self) -> ToolSpec:
        if self.confirms is not None and not self.side_effect:
            raise ValueError("confirms requires side_effect")
        return self


class RuleSpec(_Strict):
    enabled: bool = True
    customizable: bool = False
    extra_patterns: list[str] = []


class CallerRules(_Strict):
    """Patterns on the caller's folded words. Added to the core rules, never replacing them."""

    emergency: list[str] = []
    transfer: list[str] = []

    @field_validator("emergency", "transfer")
    @classmethod
    def _compile(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            re.compile(pattern)
        return patterns


class Disclosure(_Strict):
    id: str = Field(pattern=r"^[a-z_]{1,40}$")
    text: str = Field(min_length=1)
    when_recording: bool = False


class RecordingPolicy(_Strict):
    enabled: bool
    retention_days: int = Field(gt=0)


class EscalationPolicy(_Strict):
    max_unresolved: int = Field(default=3, ge=1, le=10)


class Identification(_Strict):
    factors: list[str] = Field(min_length=2)
    min_factors: int = Field(default=2, ge=2)
    prompt: str = Field(min_length=1)

    @model_validator(mode="after")
    def _enough(self) -> Identification:
        if self.min_factors > len(self.factors):
            raise ValueError("min_factors exceeds declared factors")
        if not [f for f in self.factors if f != CALLER_ID_FACTOR]:
            raise ValueError("caller_id cannot be the only factor")
        return self


class Customizable(_Strict):
    type: Literal["string", "integer", "boolean"]
    choices: list[str] | None = None


class Expect(_Strict):
    contains: list[str] = []
    absent: list[str] = []
    # None: not checked. An explicit empty list: no rule may fire on this turn.
    rules: list[str] | None = None
    transfer: bool | None = None
    tool_ok: bool | None = None
    identified: bool | None = None
    tool_calls: int | None = None


class ToolStep(_Strict):
    name: str
    args: dict[str, Any] = {}
    fails: bool = False


class RegressionTurn(_Strict):
    caller: str | None = None
    draft: str | None = None
    tool: ToolStep | None = None
    identify: dict[str, str] | None = None
    caller_id_matched: bool = False
    interrupted: bool = False
    expect: Expect = Expect()


class ServiceFixture(_Strict):
    name: str
    aliases: list[str] = []
    price: Decimal | None = None
    available: bool | None = None


class ResourceFixture(_Strict):
    name: str
    aliases: list[str] = []
    slots: list[datetime] = []


class FactsFixture(_Strict):
    services: list[ServiceFixture] = []
    resources: list[ResourceFixture] = []
    address: str | None = None
    opening: tuple[time, time] | None = None
    slots: list[datetime] | None = None
    own_phones: list[str] = []

    def snapshot(self, fetched_at: datetime, stale: tuple[str, ...] = ()) -> FactSnapshot:
        old = fetched_at - timedelta(days=3650)
        return FactSnapshot(
            services=tuple(
                ServiceFact(s.name, tuple(s.aliases), s.price, s.available) for s in self.services
            ),
            address=self.address,
            opening=self.opening,
            slots=tuple(self.slots) if self.slots is not None else None,
            own_phones=tuple(self.own_phones),
            resources=tuple(
                ResourceFact(r.name, tuple(r.aliases), tuple(r.slots)) for r in self.resources
            ),
            fetched_at={kind: old if kind.value in stale else fetched_at for kind in FactKind},
        )


class RegressionScenario(_Strict):
    id: str
    title: str
    now: datetime | None = None
    stale: list[str] = []
    missing: list[str] = []
    recording_enabled: bool | None = None
    opening_interrupted: bool = False
    settings: dict[str, Any] = {}  # Tenant settings this scenario runs under.
    card: dict[str, str] = {}
    turns: list[RegressionTurn] = Field(min_length=1)


class Regression(_Strict):
    now: datetime
    facts: FactsFixture
    scenarios: list[RegressionScenario] = Field(min_length=1)


class PackManifest(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_-]{1,64}$")
    version: str = Field(pattern=r"^[0-9A-Za-z.+_-]{1,64}$")
    work_type: WorkType
    scenarios: list[str] = Field(min_length=1)
    tools: list[ToolSpec]
    guardrail: dict[str, RuleSpec]
    disclosures: list[Disclosure]
    recording_policy: RecordingPolicy
    escalation: EscalationPolicy
    identification: Identification
    fact_max_age_seconds: dict[str, int]
    phrases: dict[str, str] = {}
    caller_rules: CallerRules = CallerRules()
    customizable: dict[str, Customizable] = {}
    # Role and script for the model, put into the call's system prompt. Facts it may state still
    # come only from the tenant's data and are checked by the guardrail.
    instructions: str = ""
    regression: Regression

    @field_validator("tools")
    @classmethod
    def _unique_tools(cls, tools: list[ToolSpec]) -> list[ToolSpec]:
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("duplicate tool name")
        return tools

    @field_validator("phrases")
    @classmethod
    def _known_phrases(cls, phrases: dict[str, str]) -> dict[str, str]:
        unknown = set(phrases) - set(DEFAULT_PHRASES)
        if unknown:
            raise ValueError(f"unknown phrases: {sorted(unknown)}")
        return phrases

    @field_validator("fact_max_age_seconds")
    @classmethod
    def _known_kinds(cls, ages: dict[str, int]) -> dict[str, int]:
        known = {kind.value for kind in FactKind}
        unknown = set(ages) - known
        if unknown:
            raise ValueError(f"unknown fact kinds: {sorted(unknown)}")
        missing = known - set(ages)
        if missing:
            raise ValueError(f"missing fact kinds: {sorted(missing)}")
        return ages

    @model_validator(mode="after")
    def _protected_rules(self) -> PackManifest:
        for rule_id, rule in self.guardrail.items():
            if rule_id in PROTECTED_RULES and (rule.customizable or not rule.enabled):
                raise ValueError(f"guardrail.{rule_id}: protected rule cannot be relaxed")
        return self

    def max_age(self) -> dict[FactKind, timedelta]:
        return {
            FactKind(kind): timedelta(seconds=seconds)
            for kind, seconds in self.fact_max_age_seconds.items()
        }
