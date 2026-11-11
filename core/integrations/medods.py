"""Medods adapter written to the spec's contract.

UNVERIFIED ASSUMPTIONS. There is no access to a Medods stand or documentation yet, so paths,
field names, status codes and search support below are guesses, recorded as launch-exit
tasks 5.1-5.3. Idempotency defaults to off because support is unconfirmed. The wire field
for a site is assumed to be named ``location_id``; the real name goes in when it is known.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from core.integrations.errors import IntegrationUnavailable, OutcomeUnknown, SlotTaken
from core.integrations.models import (
    Appointment,
    AppointmentStatus,
    Contact,
    Phone,
    Service,
    Slot,
)
from core.integrations.ratelimit import RateLimiter

_SYNC_TIMEOUT_SECONDS = 15.0


class _Wire(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _WireService(_Wire):
    id: str
    location_id: str
    title: str
    duration: int
    price: int | None = None


class _WireSlot(_Wire):
    id: str
    service_id: str
    location_id: str
    doctor_id: str
    start: AwareDatetime
    end: AwareDatetime


class _WireAppointment(_Wire):
    id: str
    phone: Phone
    service_id: str
    location_id: str
    start: AwareDatetime
    status: str | None = None  # No status is not a confirmation.


_CONFIRMED_STATUSES = frozenset({"active", "confirmed"})
_CANCELLED_STATUSES = frozenset({"cancelled", "canceled"})


def _status(raw: str | None) -> AppointmentStatus:
    """Only an explicit confirmed status is active. Anything else is not known to be."""
    value = (raw or "").strip().lower()
    if value in _CONFIRMED_STATUSES:
        return "active"
    return "cancelled" if value in _CANCELLED_STATUSES else "unknown"


def _appointment(wire: _WireAppointment) -> Appointment:
    return Appointment(
        external_id=wire.id,
        contact_phone=wire.phone,
        service_id=wire.service_id,
        location_id=wire.location_id,
        starts_at=wire.start,
        status=_status(wire.status),
    )


class MedodsAdapter:
    provider = "medods"

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        limiter: RateLimiter,
        supports_idempotency: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.supports_idempotency = supports_idempotency
        self._limiter = limiter
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            transport=transport,
        )

    def _send(
        self,
        method: str,
        path: str,
        timeout: float,
        *,
        write: bool,
        params: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        key: str | None = None,
    ) -> Any:
        if not self._limiter.try_acquire():
            raise IntegrationUnavailable("rate_limited")
        headers = {"Idempotency-Key": key} if key and self.supports_idempotency else None
        try:
            response = self._client.request(
                method, path, params=params, json=body, headers=headers, timeout=timeout
            )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            raise IntegrationUnavailable("connect_failed") from None
        except httpx.HTTPError:
            raise OutcomeUnknown("transport_error") from None
        if response.status_code == 409:
            raise SlotTaken("slot_taken")
        if response.status_code >= 500:
            raise (OutcomeUnknown if write else IntegrationUnavailable)("server_error")
        if response.status_code >= 400:
            raise IntegrationUnavailable("rejected")
        if not 200 <= response.status_code < 300:  # A redirect is not an answer about the write.
            raise (OutcomeUnknown if write else IntegrationUnavailable)("unexpected_status")
        return response.json() if response.content else None

    def _parse_write(self, payload: Any) -> Appointment:
        try:
            appointment = _appointment(_WireAppointment.model_validate(payload))
        except ValidationError:
            # The system answered 2xx, so the write happened but cannot be identified.
            raise OutcomeUnknown("bad_response") from None
        if appointment.status != "active":
            raise OutcomeUnknown("unconfirmed_status")  # VR-3: no explicit confirmation.
        return appointment

    def _read_list(self, path: str, params: dict[str, str] | None = None) -> list[Any]:
        data = self._send("GET", path, _SYNC_TIMEOUT_SECONDS, write=False, params=params)
        if not isinstance(data, list):
            raise IntegrationUnavailable("bad_response")
        return data

    def list_services(self) -> list[Service]:
        try:
            wires = [_WireService.model_validate(i) for i in self._read_list("/services")]
        except ValidationError:
            raise IntegrationUnavailable("bad_response") from None
        return [
            Service(
                service_id=w.id,
                location_id=w.location_id,
                name=w.title,
                duration_minutes=w.duration,
                price_minor=w.price,
            )
            for w in wires
        ]

    def list_slots(self, start: datetime, end: datetime) -> list[Slot]:
        params = {"from": start.isoformat(), "to": end.isoformat()}
        try:
            wires = [_WireSlot.model_validate(i) for i in self._read_list("/slots", params)]
        except ValidationError:
            raise IntegrationUnavailable("bad_response") from None
        return [
            Slot(
                slot_id=w.id,
                service_id=w.service_id,
                location_id=w.location_id,
                resource_id=w.doctor_id,
                starts_at=w.start,
                ends_at=w.end,
            )
            for w in wires
        ]

    def _appointments(self, params: dict[str, str]) -> list[Appointment]:
        try:
            wires = [
                _WireAppointment.model_validate(i)
                for i in self._read_list("/appointments", params)
            ]
        except ValidationError:
            raise IntegrationUnavailable("bad_response") from None
        return [_appointment(w) for w in wires]

    def list_appointments(self, start: datetime, end: datetime) -> list[Appointment]:
        return self._appointments({"from": start.isoformat(), "to": end.isoformat()})

    def create_appointment(
        self, slot: Slot, contact: Contact, idempotency_key: str, timeout: float
    ) -> Appointment:
        body = {"slot_id": slot.slot_id, "patient_name": contact.name, "phone": contact.phone}
        payload = self._send(
            "POST", "/appointments", timeout, write=True, body=body, key=idempotency_key
        )
        return self._parse_write(payload)

    def reschedule_appointment(
        self, external_id: str, slot: Slot, idempotency_key: str, timeout: float
    ) -> Appointment:
        payload = self._send(
            "PATCH",
            f"/appointments/{external_id}",
            timeout,
            write=True,
            body={"slot_id": slot.slot_id},
            key=idempotency_key,
        )
        return self._parse_write(payload)

    def cancel_appointment(self, external_id: str, idempotency_key: str, timeout: float) -> None:
        self._send(
            "DELETE", f"/appointments/{external_id}", timeout, write=True, key=idempotency_key
        )

    def find_appointments(
        self, contact_phone: str, starts_at: datetime, timeout: float
    ) -> list[Appointment]:
        data = self._send(
            "GET",
            "/appointments",
            timeout,
            write=False,
            params={"phone": contact_phone, "start": starts_at.isoformat()},
        )
        if not isinstance(data, list):
            raise IntegrationUnavailable("bad_response")
        try:
            return [_appointment(_WireAppointment.model_validate(i)) for i in data]
        except ValidationError:
            raise IntegrationUnavailable("bad_response") from None
