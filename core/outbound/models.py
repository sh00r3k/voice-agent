"""Types of the outbound domain. The campaign kinds are a closed set (ADR-0005)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, time
from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

from core.providers.base import DialOutcome, DialResult

__all__ = ["DialOutcome", "DialResult"]

E164 = re.compile(r"^\+[1-9][0-9]{6,14}$")
WINDOW_EARLIEST = time(9, 0)
WINDOW_LATEST = time(21, 0)


class CampaignKind(StrEnum):
    """Every allowed reason to call. Adding a value needs an ADR, not a setting."""

    CONFIRMATION = "confirmation"
    REMINDER = "reminder"
    ORDER_READY = "order_ready"
    CALLBACK = "callback"


class ConsentForm(StrEnum):
    VERBAL_IN_CALL = "verbal_in_call"
    WRITTEN = "written"
    WEB_FORM = "web_form"


class SuppressionReason(StrEnum):
    OPT_OUT = "opt_out"
    ADMIN = "admin"


class OutboundRejected(ValueError):
    """The request breaks an outbound rule. ``code`` is a machine code without personal data."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _phone(value: str) -> str:
    if not E164.fullmatch(value):
        raise ValueError("phone must be E.164")
    return value


Phone = Annotated[str, AfterValidator(_phone)]
CallerName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class ConsentRecord(BaseModel):
    """One consent: who may call, whom, why, and a pointer to the proof."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phone: Phone
    caller_name: CallerName
    purposes: Annotated[frozenset[CampaignKind], Field(min_length=1)]
    form: ConsentForm
    evidence_ref: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_:.-]{1,200}$")]
    source_call_id: UUID | None = None
    granted_at: datetime
    expires_at: datetime | None = None


class CampaignSpec(BaseModel):
    """A campaign to create. It has no message field, so it cannot carry an advertisement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    location_id: UUID
    kind: CampaignKind
    caller_name: CallerName
    window_start: time = WINDOW_EARLIEST
    window_end: time = time(20, 0)
    max_attempts: Annotated[int, Field(ge=1, le=3)] = 2
    retry_minutes: Annotated[int, Field(ge=30, le=1440)] = 120
    max_concurrent: Annotated[int, Field(ge=1, le=50)] = 5
    daily_phone_limit: Annotated[int, Field(ge=1, le=3)] = 2

    @model_validator(mode="after")
    def _window_in_bounds(self) -> CampaignSpec:
        if not WINDOW_EARLIEST <= self.window_start < self.window_end <= WINDOW_LATEST:
            raise ValueError("window is outside the allowed bounds")
        return self


@dataclass(frozen=True)
class AppointmentSource:
    provider: str
    external_id: str


@dataclass(frozen=True)
class RequestSource:
    request_id: UUID


ContactSource = AppointmentSource | RequestSource
