"""The standard booking tools behind the gateway: a read-back, a yes, then the operation.

A first call with new details only returns the read-back (`pending`); the booking runs on the
call made after the caller heard it in full and agreed (booking spec: «Подтверждение деталей»).
A slot and a service are resolved from the caches, never taken from model text.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
from psycopg_pool import ConnectionPool

from core.db.tenant import tenant_transaction
from core.dialog.gateway import ToolHandler, ToolResult, ToolUnavailable
from core.guardrail.normalize import fold
from core.integrations import booking as operations
from core.integrations.models import (
    Appointment,
    BookingAdapter,
    BookingResult,
    Confirmation,
    Contact,
    Outcome,
    Proposal,
    Slot,
    confirm,
)

_YES = re.compile(r"\b(?:да|верно|все\s+верно|подтверждаю|правильно|все\s+так|записывайте)\b")
_NO = re.compile(r"\b(?:нет|не\s+верно|неверно|неправильно|подождите|стойте|измените)\b")


class BookingRejected(Exception):
    """A refusal with a stable code. The gateway turns it into a failed, retriable call."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class BookingCall:
    pool: ConnectionPool
    tenant_id: UUID
    location_id: UUID
    call_id: UUID
    provider: str | None
    adapter: BookingAdapter | None
    timezone: ZoneInfo
    caller_phone: str | None
    caller_name: str
    now: Callable[[], datetime]


@dataclass
class _Pending:
    """What was read back and is waiting for the caller's yes."""

    readback: str
    run: Callable[[Confirmation | None], BookingResult]
    confirmation: Confirmation | None = None
    heard: bool = False
    agreed: bool = False


class BookingDesk:
    """One call's booking operations. Holds what was read back between the model's calls."""

    def __init__(self, call: BookingCall) -> None:
        self._call = call
        self._pending: dict[str, _Pending] = {}
        self._last: _Pending | None = None

    def handlers(self) -> Mapping[str, ToolHandler]:
        return {
            "create_booking": self._create,
            "reschedule_booking": self._reschedule,
            "cancel_booking": self._cancel,
            "read_bookings": self._read,
            "list_services": self._list_services,
            "find_slots": self._find_slots,
        }

    # ------------------------------------------------------------------ what was said
    def note_bot(self, text: str, *, interrupted: bool) -> None:
        pending = self._last
        if pending is not None and not interrupted and fold(pending.readback) in fold(text):
            pending.heard = True

    def note_caller(self, text: str) -> None:
        pending = self._last
        if pending is None or not pending.heard:
            return
        folded = fold(text)
        pending.agreed = _YES.search(folded) is not None and _NO.search(folded) is None

    # ------------------------------------------------------------------ tools
    async def _stage(
        self,
        key: str,
        make: Callable[[psycopg.Connection], _Pending],
    ) -> ToolResult:
        pending = self._pending.get(key)
        if pending is None:
            pending = await asyncio.to_thread(self._with_conn, make)
            self._pending[key] = pending
            self._last = pending
            return ToolResult(
                data={"needs_confirmation": True, "readback": pending.readback}, pending=True
            )
        if not (pending.heard and pending.agreed):
            self._last = pending
            return ToolResult(
                data={"needs_confirmation": True, "readback": pending.readback}, pending=True
            )
        result = await asyncio.to_thread(pending.run, pending.confirmation)
        if result.outcome is Outcome.SLOT_TAKEN:
            del self._pending[key]  # Another slot may be offered and read back afresh.
            return ToolResult(data={"slot_taken": True}, pending=True)
        if result.may_say_booked:
            return ToolResult(data={"confirmed": True}, operation_id=result.external_id)
        return ToolResult(data={"request_filed": True})

    def _with_conn[T](self, use: Callable[[psycopg.Connection], T]) -> T:
        try:
            with self._call.pool.connection() as conn:
                return use(conn)
        except psycopg.OperationalError as error:
            raise ToolUnavailable from error

    def _contact(self) -> Contact:
        if self._call.caller_phone is None:
            raise BookingRejected("booking.no_contact")
        return Contact(name=self._call.caller_name, phone=self._call.caller_phone)

    def _branch(self, conn: psycopg.Connection) -> str | None:
        """The provider's id of the call's branch. Runs inside the tenant transaction.

        None means no filter is needed: the tenant has one branch and no mapping for it. With
        several branches an unmapped one is refused rather than offered another branch's slots.
        """
        row = conn.execute(
            "SELECT booking_location_id, (SELECT count(*) FROM locations) "
            "FROM locations WHERE id = %s",
            (self._call.location_id,),
        ).fetchone()
        if row is None:
            raise BookingRejected("booking.no_location")
        if row[0] is None and row[1] > 1:
            raise BookingRejected("booking.location_not_mapped")
        return None if row[0] is None else str(row[0])

    def _slot(self, conn: psycopg.Connection, slot_id: str) -> tuple[Slot, str]:
        if self._call.provider is None:
            raise BookingRejected("booking.no_integration")
        with tenant_transaction(conn, self._call.tenant_id):
            branch = self._branch(conn)
            row = conn.execute(
                """
                SELECT s.slot_id, s.service_id, s.location_id, s.resource_id, s.starts_at,
                       s.ends_at, c.name
                FROM slots_cache s
                JOIN catalog_cache c ON c.tenant_id = s.tenant_id AND c.provider = s.provider
                                    AND c.service_id = s.service_id
                                    AND c.location_id = s.location_id
                WHERE s.tenant_id = %s AND s.provider = %s AND s.slot_id = %s AND s.starts_at > %s
                  AND (%s::text IS NULL OR s.location_id = %s)
                """,
                (
                    self._call.tenant_id, self._call.provider, slot_id, self._call.now(),
                    branch, branch,
                ),
            ).fetchone()
        if row is None:
            raise BookingRejected("booking.unknown_slot")
        slot = Slot(
            slot_id=row[0], service_id=row[1], location_id=row[2], resource_id=row[3],
            starts_at=row[4], ends_at=row[5],
        )  # fmt: skip
        return slot, str(row[6])

    def _location_name(self, conn: psycopg.Connection) -> str:
        with tenant_transaction(conn, self._call.tenant_id):
            row = conn.execute(
                "SELECT name FROM locations WHERE id = %s", (self._call.location_id,)
            ).fetchone()
        if row is None:
            raise BookingRejected("booking.no_location")
        return str(row[0])

    def _proposal(self, conn: psycopg.Connection, slot_id: str) -> Proposal:
        slot, service_name = self._slot(conn, slot_id)
        return Proposal(
            service_name=service_name,
            location_name=self._location_name(conn),
            slot=slot,
            contact=self._contact(),
        )

    async def _create(self, args: Mapping[str, Any], key: str) -> ToolResult:
        slot_id = str(args["slot"])

        def make(conn: psycopg.Connection) -> _Pending:
            proposal = self._proposal(conn, slot_id)

            def run(confirmation: Confirmation | None) -> BookingResult:
                assert confirmation is not None
                return self._with_conn(
                    lambda own: operations.book(
                        own, self._call.tenant_id, self._call.call_id, proposal, confirmation,
                        self._call.adapter, now=self._call.now(),
                    )
                )  # fmt: skip

            return _Pending(
                proposal.read_back(self._call.timezone), run, confirmation=confirm(proposal)
            )

        return await self._stage(f"create:{slot_id}", make)

    def _appointment(self, conn: psycopg.Connection, external_id: str) -> Appointment:
        if self._call.provider is None:
            raise BookingRejected("booking.no_integration")
        with tenant_transaction(conn, self._call.tenant_id):
            row = conn.execute(
                "SELECT external_id, contact_phone, service_id, location_id, starts_at "
                "FROM appointments_cache WHERE tenant_id = %s AND provider = %s "
                "AND external_id = %s AND status = 'active'",
                (self._call.tenant_id, self._call.provider, external_id),
            ).fetchone()
        if row is None:
            raise BookingRejected("booking.unknown_appointment")
        appointment = Appointment(
            external_id=row[0], contact_phone=row[1], service_id=row[2], location_id=row[3],
            starts_at=row[4],
        )  # fmt: skip
        if appointment.contact_phone != self._call.caller_phone:
            raise BookingRejected("booking.not_owner")
        return appointment

    async def _reschedule(self, args: Mapping[str, Any], key: str) -> ToolResult:
        target_id = str(args.get("appointment_id") or args.get("booking_id"))
        slot_id = str(args["slot"])

        def make(conn: psycopg.Connection) -> _Pending:
            target = self._appointment(conn, target_id)
            proposal = self._proposal(conn, slot_id)

            def run(confirmation: Confirmation | None) -> BookingResult:
                assert confirmation is not None
                return self._with_conn(
                    lambda own: operations.reschedule(
                        own, self._call.tenant_id, self._call.call_id, target, proposal,
                        confirmation, self._call.adapter, now=self._call.now(),
                    )
                )  # fmt: skip

            return _Pending(
                proposal.read_back(self._call.timezone), run, confirmation=confirm(proposal)
            )

        return await self._stage(f"reschedule:{target_id}:{slot_id}", make)

    async def _cancel(self, args: Mapping[str, Any], key: str) -> ToolResult:
        target_id = str(args.get("appointment_id") or args.get("booking_id"))

        def make(conn: psycopg.Connection) -> _Pending:
            target = self._appointment(conn, target_id)
            contact = self._contact()
            local = target.starts_at.astimezone(self._call.timezone)

            def run(_confirmation: Confirmation | None) -> BookingResult:
                return self._with_conn(
                    lambda own: operations.cancel(
                        own, self._call.tenant_id, self._call.call_id, target, contact,
                        self._call.adapter, now=self._call.now(),
                    )
                )  # fmt: skip

            return _Pending(f"Отменяю вашу запись на {local:%d.%m.%Y в %H:%M}. Всё верно?", run)

        return await self._stage(f"cancel:{target_id}", make)

    async def _read(self, args: Mapping[str, Any], key: str) -> ToolResult:
        def read(conn: psycopg.Connection) -> list[dict[str, str]]:
            if self._call.provider is None or self._call.caller_phone is None:
                return []
            with tenant_transaction(conn, self._call.tenant_id):
                rows = conn.execute(
                    "SELECT external_id, starts_at FROM appointments_cache "
                    "WHERE tenant_id = %s AND provider = %s AND contact_phone = %s "
                    "AND status = 'active' AND starts_at > %s ORDER BY starts_at LIMIT 10",
                    (
                        self._call.tenant_id, self._call.provider, self._call.caller_phone,
                        self._call.now(),
                    ),
                ).fetchall()
            return [{"id": str(r[0]), "starts_at": r[1].isoformat()} for r in rows]

        return ToolResult(data={"bookings": await asyncio.to_thread(self._with_conn, read)})

    async def _list_services(self, args: Mapping[str, Any], key: str) -> ToolResult:
        def read(conn: psycopg.Connection) -> list[dict[str, Any]]:
            if self._call.provider is None:
                return []
            with tenant_transaction(conn, self._call.tenant_id):
                rows = conn.execute(
                    "SELECT service_id, name, price_minor FROM catalog_cache "
                    "WHERE tenant_id = %s AND provider = %s ORDER BY name",
                    (self._call.tenant_id, self._call.provider),
                ).fetchall()
            return [{"id": r[0], "name": r[1], "price_minor": r[2]} for r in rows]

        return ToolResult(data={"services": await asyncio.to_thread(self._with_conn, read)})

    async def _find_slots(self, args: Mapping[str, Any], key: str) -> ToolResult:
        wanted = fold(str(args["service"])).strip()

        def read(conn: psycopg.Connection) -> list[dict[str, str]]:
            if self._call.provider is None:
                return []
            with tenant_transaction(conn, self._call.tenant_id):
                branch = self._branch(conn)
                rows = conn.execute(
                    """
                    SELECT s.slot_id, c.name, s.starts_at
                    FROM slots_cache s
                    JOIN catalog_cache c ON c.tenant_id = s.tenant_id
                         AND c.provider = s.provider AND c.service_id = s.service_id
                         AND c.location_id = s.location_id
                    WHERE s.tenant_id = %s AND s.provider = %s AND s.starts_at > %s
                      AND (%s::text IS NULL OR s.location_id = %s)
                    ORDER BY s.starts_at LIMIT 50
                    """,
                    (self._call.tenant_id, self._call.provider, self._call.now(), branch, branch),
                ).fetchall()
            return [
                {"slot": str(r[0]), "starts_at": r[2].isoformat()}
                for r in rows
                if wanted in fold(str(r[1]))
            ][:5]

        return ToolResult(data={"slots": await asyncio.to_thread(self._with_conn, read)})
