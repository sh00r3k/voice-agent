"""Domain models shared by adapters, caches and booking operations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, tzinfo
from enum import StrEnum
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

Phone = Annotated[str, StringConstraints(pattern=r"^\+[1-9][0-9]{6,14}$")]
AppointmentStatus = Literal["active", "cancelled", "unknown"]


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Service(_Model):
    service_id: str
    location_id: str
    name: str
    duration_minutes: int = Field(gt=0)
    price_minor: int | None = Field(default=None, ge=0)


class Slot(_Model):
    slot_id: str
    service_id: str
    location_id: str
    resource_id: str
    starts_at: AwareDatetime
    ends_at: AwareDatetime

    @property
    def key(self) -> str:
        """Stable, charset-safe identity of the slot for the idempotency key."""
        return _digest(
            self.service_id, self.location_id, self.resource_id, self.starts_at.isoformat()
        )[:32]


class Contact(_Model):
    name: str
    phone: Phone


class Appointment(_Model):
    external_id: str
    contact_phone: Phone
    service_id: str
    location_id: str
    starts_at: AwareDatetime
    status: AppointmentStatus = "active"
    resource_id: str = ""  # Empty when the client's system does not report the resource.


class Proposal(_Model):
    """Details read back to the caller. Built from cached data, not from model output."""

    service_name: str
    location_name: str
    slot: Slot
    contact: Contact

    @property
    def fingerprint(self) -> str:
        return _digest(
            self.slot.key,
            self.slot.slot_id,
            self.service_name,
            self.location_name,
            self.contact.phone,
            self.contact.name,
        )

    def read_back(self, tz: tzinfo) -> str:
        local = self.slot.starts_at.astimezone(tz)
        return (
            f"Записываю вас: {self.service_name}, {local:%d.%m.%Y}, в {local:%H:%M}, "
            f"филиал {self.location_name}. Всё верно?"
        )


@dataclass(frozen=True)
class Confirmation:
    """The caller's agreement, valid only for the proposal it was given to."""

    fingerprint: str


def confirm(proposal: Proposal) -> Confirmation:
    return Confirmation(proposal.fingerprint)


class Outcome(StrEnum):
    CONFIRMED = "confirmed"
    SLOT_TAKEN = "slot_taken"
    UNKNOWN = "unknown"
    REQUEST_FILED = "request_filed"
    IN_PROGRESS = "in_progress"


@dataclass(frozen=True)
class BookingResult:
    outcome: Outcome
    booking_id: UUID | None = None
    external_id: str | None = None
    request_id: UUID | None = None

    @property
    def may_say_booked(self) -> bool:
        """Constitution VR-3: only an identifier from the client's system allows the phrase."""
        return self.outcome is Outcome.CONFIRMED and self.external_id is not None


class BookingAdapter(Protocol):
    """A client's system. Implementations must respect ``timeout`` and raise only IntegrationError.

    ``supports_idempotency`` promises that a repeated key returns the first result. Without
    it a retry must search first, and a miss is not proof that the first write failed.
    """

    @property
    def provider(self) -> str: ...

    @property
    def supports_idempotency(self) -> bool: ...

    def list_services(self) -> list[Service]: ...

    def list_slots(self, start: datetime, end: datetime) -> list[Slot]: ...

    def list_appointments(self, start: datetime, end: datetime) -> list[Appointment]: ...

    def create_appointment(
        self, slot: Slot, contact: Contact, idempotency_key: str, timeout: float
    ) -> Appointment: ...

    def reschedule_appointment(
        self, external_id: str, slot: Slot, idempotency_key: str, timeout: float
    ) -> Appointment: ...

    def cancel_appointment(
        self, external_id: str, idempotency_key: str, timeout: float
    ) -> None: ...

    def find_appointments(
        self, contact_phone: str, starts_at: datetime, timeout: float
    ) -> list[Appointment]: ...
