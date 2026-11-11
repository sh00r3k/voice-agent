"""In-memory client system for tests: races, timeouts and created-but-response-lost."""

from __future__ import annotations

import contextlib
import threading
from collections import deque
from datetime import datetime
from typing import Literal

from core.integrations.errors import IntegrationUnavailable, OutcomeUnknown, SlotTaken
from core.integrations.models import Appointment, Contact, Service, Slot

Fault = Literal["timeout_not_created", "lost_response", "late_create", "unavailable", "hang"]


class FakeAdapter:
    """Holds one appointment per start and resource, as a real schedule does.

    ``faults`` applies to the next writes in order. ``late_create`` models a write that the
    system applies after the caller has given up; call ``apply_late`` to make it land.
    """

    provider = "fake"

    def __init__(self, *, supports_idempotency: bool = True) -> None:
        self.supports_idempotency = supports_idempotency
        self.lists_all_appointments = True  # The fake returns everything it holds.
        self.services: list[Service] = []
        self.slots: list[Slot] = []
        self.appointments: dict[str, Appointment] = {}
        self.faults: deque[Fault] = deque()
        self.search_fails = False
        self.create_calls = 0
        self.search_calls = 0
        self._lock = threading.Lock()
        self._keys: dict[str, str] = {}
        self._occupied: dict[tuple[str, str], str] = {}
        self._late: list[tuple[Slot, Contact, str]] = []
        self._next_id = 1
        self.release_hang = threading.Event()

    def list_services(self) -> list[Service]:
        return list(self.services)

    def list_slots(self, start: datetime, end: datetime) -> list[Slot]:
        return [s for s in self.slots if start <= s.starts_at < end]

    def list_appointments(self, start: datetime, end: datetime) -> list[Appointment]:
        with self._lock:
            return [a for a in self.appointments.values() if start <= a.starts_at < end]

    def _insert(self, slot: Slot, contact: Contact, key: str) -> Appointment:
        if self.supports_idempotency and key in self._keys:
            return self.appointments[self._keys[key]]
        identity = (slot.resource_id, slot.starts_at.isoformat())
        if identity in self._occupied:
            raise SlotTaken("slot_taken")
        external_id = f"ext-{self._next_id}"
        self._next_id += 1
        appointment = Appointment(
            external_id=external_id,
            contact_phone=contact.phone,
            service_id=slot.service_id,
            location_id=slot.location_id,
            starts_at=slot.starts_at,
            resource_id=slot.resource_id,
        )
        self.appointments[external_id] = appointment
        self._occupied[identity] = external_id
        self._keys[key] = external_id
        return appointment

    def create_appointment(
        self, slot: Slot, contact: Contact, idempotency_key: str, timeout: float
    ) -> Appointment:
        with self._lock:
            self.create_calls += 1
            fault = self.faults.popleft() if self.faults else None
            if fault == "unavailable":
                raise IntegrationUnavailable("unavailable")
            if fault == "timeout_not_created":
                raise OutcomeUnknown("timeout")
            if fault == "late_create":
                self._late.append((slot, contact, idempotency_key))
                raise OutcomeUnknown("timeout")
            if fault != "hang":
                appointment = self._insert(slot, contact, idempotency_key)
                if fault == "lost_response":
                    raise OutcomeUnknown("timeout")
                return appointment
        self.release_hang.wait(30)
        raise OutcomeUnknown("timeout")

    def apply_late(self) -> None:
        with self._lock:
            for slot, contact, key in self._late:
                with contextlib.suppress(SlotTaken):
                    self._insert(slot, contact, key)
            self._late.clear()

    def reschedule_appointment(
        self, external_id: str, slot: Slot, idempotency_key: str, timeout: float
    ) -> Appointment:
        with self._lock:
            if self.supports_idempotency and idempotency_key in self._keys:
                return self.appointments[self._keys[idempotency_key]]
            fault = self.faults.popleft() if self.faults else None
            if fault == "unavailable":
                raise IntegrationUnavailable("unavailable")
            if fault == "timeout_not_created":
                raise OutcomeUnknown("timeout")
            identity = (slot.resource_id, slot.starts_at.isoformat())
            if self._occupied.get(identity, external_id) != external_id:
                raise SlotTaken("slot_taken")
            old = self.appointments[external_id]
            self._occupied = {k: v for k, v in self._occupied.items() if v != external_id}
            moved = old.model_copy(update={"starts_at": slot.starts_at})
            self.appointments[external_id] = moved
            self._occupied[identity] = external_id
            self._keys[idempotency_key] = external_id
            if fault == "lost_response":
                raise OutcomeUnknown("timeout")
            return moved

    def cancel_appointment(
        self, external_id: str, idempotency_key: str, timeout: float
    ) -> None:
        with self._lock:
            fault = self.faults.popleft() if self.faults else None
            if fault == "unavailable":
                raise IntegrationUnavailable("unavailable")
            if fault == "timeout_not_created":
                raise OutcomeUnknown("timeout")
            existing = self.appointments[external_id]
            self.appointments[external_id] = existing.model_copy(update={"status": "cancelled"})
            self._occupied = {k: v for k, v in self._occupied.items() if v != external_id}
            if fault == "lost_response":
                raise OutcomeUnknown("timeout")

    def find_appointments(
        self, contact_phone: str, starts_at: datetime, timeout: float
    ) -> list[Appointment]:
        with self._lock:
            self.search_calls += 1
            if self.search_fails:
                raise IntegrationUnavailable("unavailable")
            return [
                a
                for a in self.appointments.values()
                if a.contact_phone == contact_phone and a.starts_at == starts_at
            ]
