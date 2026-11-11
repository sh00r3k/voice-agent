"""Master-aware booking adapter, tested on the fake from the booking integrations.

The booking system differs per tenant, so this wraps any `BookingAdapter`. A master is
`Slot.resource_id`, and every answer comes from the client's system, never from model text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from core.guardrail.normalize import fold
from core.integrations.models import Appointment, BookingAdapter, Contact, Service, Slot

DEFAULT_WINDOW = timedelta(days=14)
DEFAULT_LIMIT = 3


@dataclass(frozen=True)
class Master:
    resource_id: str
    name: str
    service_ids: frozenset[str]


@dataclass(frozen=True)
class Alternatives:
    """What to offer when a master is busy, nearest to the wanted time first."""

    same_master: tuple[Slot, ...]
    other_masters: tuple[Slot, ...]


class BeautyAdapter:
    """Delegates writes unchanged, so idempotency and timeouts stay the backend's contract."""

    def __init__(self, backend: BookingAdapter, masters: Sequence[Master]) -> None:
        self._backend = backend
        self._masters = {master.resource_id: master for master in masters}

    @property
    def provider(self) -> str:
        return self._backend.provider

    @property
    def supports_idempotency(self) -> bool:
        return self._backend.supports_idempotency

    @property
    def lists_all_appointments(self) -> bool:
        return bool(getattr(self._backend, "lists_all_appointments", False))

    def list_services(self) -> list[Service]:
        return self._backend.list_services()

    def list_slots(self, start: datetime, end: datetime) -> list[Slot]:
        return self._backend.list_slots(start, end)

    def list_appointments(self, start: datetime, end: datetime) -> list[Appointment]:
        return self._backend.list_appointments(start, end)

    def create_appointment(
        self, slot: Slot, contact: Contact, idempotency_key: str, timeout: float
    ) -> Appointment:
        return self._backend.create_appointment(slot, contact, idempotency_key, timeout)

    def reschedule_appointment(
        self, external_id: str, slot: Slot, idempotency_key: str, timeout: float
    ) -> Appointment:
        return self._backend.reschedule_appointment(external_id, slot, idempotency_key, timeout)

    def cancel_appointment(self, external_id: str, idempotency_key: str, timeout: float) -> None:
        self._backend.cancel_appointment(external_id, idempotency_key, timeout)

    def find_appointments(
        self, contact_phone: str, starts_at: datetime, timeout: float
    ) -> list[Appointment]:
        return self._backend.find_appointments(contact_phone, starts_at, timeout)

    def find_master(self, name: str, service_id: str) -> Master | None:
        """Resolve a spoken name. An unknown master or one without the service gives None."""
        wanted = fold(name).strip()
        for master in self._masters.values():
            if fold(master.name) == wanted and service_id in master.service_ids:
                return master
        return None

    def masters_for(self, service_id: str) -> tuple[Master, ...]:
        return tuple(m for m in self._masters.values() if service_id in m.service_ids)

    def slots_for(
        self, service_id: str, master: Master, start: datetime, end: datetime
    ) -> tuple[Slot, ...]:
        return tuple(
            sorted(
                (
                    slot
                    for slot in self._backend.list_slots(start, end)
                    if slot.service_id == service_id and slot.resource_id == master.resource_id
                ),
                key=lambda slot: slot.starts_at,
            )
        )

    def alternatives(
        self,
        taken: Slot,
        now: datetime,
        *,
        window: timedelta = DEFAULT_WINDOW,
        limit: int = DEFAULT_LIMIT,
    ) -> Alternatives:
        """Other times of the same master and other masters who provide the service.

        A system that reports `Appointment.resource_id` has its busy slots filtered here; for
        the others the slot list is trusted, and `SlotTaken` remains the final answer.
        """

        def distance(slot: Slot) -> timedelta:
            return abs(slot.starts_at - taken.starts_at)

        busy = {
            (appointment.resource_id, appointment.starts_at)
            for appointment in self._backend.list_appointments(now, taken.starts_at + window)
            if appointment.status == "active" and appointment.resource_id
        }

        candidates = [
            slot
            for slot in self._backend.list_slots(now, taken.starts_at + window)
            if slot.service_id == taken.service_id
            and slot.location_id == taken.location_id
            and self._provides(slot)
            and (slot.resource_id, slot.starts_at) != (taken.resource_id, taken.starts_at)
            and (slot.resource_id, slot.starts_at) not in busy
        ]
        same = [slot for slot in candidates if slot.resource_id == taken.resource_id]
        other = [slot for slot in candidates if slot.resource_id != taken.resource_id]
        return Alternatives(
            same_master=tuple(sorted(same, key=distance)[:limit]),
            other_masters=tuple(sorted(other, key=distance)[:limit]),
        )

    def _provides(self, slot: Slot) -> bool:
        master = self._masters.get(slot.resource_id)
        return master is not None and slot.service_id in master.service_ids
