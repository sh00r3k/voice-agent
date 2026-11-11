"""Idempotent booking operations (AR-5) and the unknown-outcome contract.

A live write commits a ``pending`` row with a reconcile job first, calls the client's system
outside any transaction under a hard deadline, then records the result. A crash at any point
leaves work the reconcile job can finish. A timeout is never treated as a refusal: the row
becomes ``unknown`` and only a search of the client's system can resolve it.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

import psycopg
from psycopg.pq import TransactionStatus

from core.db.tenant import tenant_transaction
from core.integrations.errors import (
    ConfirmationRequired,
    IntegrationUnavailable,
    SlotTaken,
)
from core.integrations.models import (
    Appointment,
    BookingAdapter,
    BookingResult,
    Confirmation,
    Contact,
    Outcome,
    Proposal,
    Slot,
)
from core.jobs import queue

RECONCILE_KIND = "booking.reconcile"
CREATE_KIND = "booking.create"
REQUEST_AWAITING = "awaiting_reconcile"
REQUEST_OPEN = "open"
Operation = Literal["create", "reschedule", "cancel"]

# Abandoned calls keep their thread until they return; the pool bounds how many can pile up.
_EXECUTOR = ThreadPoolExecutor(max_workers=32, thread_name_prefix="booking-write")


@dataclass(frozen=True)
class BookingSettings:
    write_timeout: float = 3.0
    background_timeout: float = 10.0
    # Longer than any live write, so reconcile does not race one that is still in flight.
    reconcile_delay: timedelta = timedelta(seconds=30)
    reconcile_interval: timedelta = timedelta(seconds=60)
    reconcile_rounds: int = 10


DEFAULT_SETTINGS = BookingSettings()


@dataclass(frozen=True)
class BookingRow:
    id: UUID
    tenant_id: UUID
    call_id: UUID
    operation: Operation
    idempotency_key: str
    provider: str
    slot_id: str
    service_id: str
    location_id: str
    resource_id: str
    starts_at: datetime
    ends_at: datetime
    target_external_id: str | None
    contact_name: str
    contact_phone: str
    status: str
    external_id: str | None

    @property
    def slot(self) -> Slot:
        return Slot(
            slot_id=self.slot_id,
            service_id=self.service_id,
            location_id=self.location_id,
            resource_id=self.resource_id,
            starts_at=self.starts_at,
            ends_at=self.ends_at,
        )

    @property
    def contact(self) -> Contact:
        return Contact(name=self.contact_name, phone=self.contact_phone)


_COLUMNS = (
    "id, tenant_id, call_id, operation, idempotency_key, provider, slot_id, service_id, "
    "location_id, resource_id, starts_at, ends_at, target_external_id, contact_name, "
    "contact_phone, status, external_id"
)


@dataclass(frozen=True)
class Attempt:
    status: Literal["confirmed", "rejected", "failed", "unknown"]
    external_id: str | None = None


def load_booking(
    conn: psycopg.Connection, booking_id: UUID, *, lock: bool = False
) -> BookingRow | None:
    query = f"SELECT {_COLUMNS} FROM bookings WHERE id = %s"
    row = conn.execute((query + (" FOR UPDATE" if lock else "")).encode(), (booking_id,)).fetchone()
    return None if row is None else BookingRow(*row)


def file_request(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    contact: Contact,
    topic: str,
    *,
    dedupe_key: str | None = None,
    status: str = REQUEST_OPEN,
    booking_id: UUID | None = None,
) -> UUID:
    """Save an administrator request. A repeated key returns the existing one."""
    key = dedupe_key or f"{call_id}:{topic}"
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            """
            INSERT INTO booking_requests (tenant_id, call_id, dedupe_key, booking_id,
                                          contact_name, contact_phone, topic, status)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, dedupe_key) DO NOTHING
            RETURNING id
            """,
            (tenant_id, call_id, key, booking_id, contact.name, contact.phone, topic, status),
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT id FROM booking_requests WHERE tenant_id = %s AND dedupe_key = %s",
                (tenant_id, key),
            ).fetchone()
    assert row is not None
    return UUID(str(row[0]))


def may_book_manually(conn: psycopg.Connection, tenant_id: UUID, request_id: UUID) -> bool:
    """False while reconciliation runs: a manual booking now could be the second one."""
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            "SELECT status FROM booking_requests WHERE id = %s", (request_id,)
        ).fetchone()
    return row is not None and row[0] == REQUEST_OPEN


def enqueue_reconcile(
    conn: psycopg.Connection,
    tenant_id: UUID,
    booking_id: UUID,
    round_number: int,
    delay: timedelta,
    now: datetime,
) -> None:
    # The round is in the key: the running job holds its own key until it commits.
    queue.enqueue(
        conn,
        tenant_id,
        RECONCILE_KIND,
        {"booking_id": str(booking_id), "round": round_number},
        run_at=now + delay,
        dedupe_key=f"{booking_id}:{round_number}",
    )


def call_with_deadline[T](func: Callable[[], T], seconds: float) -> T:
    """Enforce a total deadline, because HTTP client timeouts apply per phase."""
    future = _EXECUTOR.submit(func)
    try:
        return future.result(timeout=seconds)
    finally:
        future.cancel()


def attempt_write(adapter: BookingAdapter, row: BookingRow, timeout: float) -> Attempt:
    """Run the external write. Anything but a definite answer is an unknown outcome."""

    def run() -> str:
        if row.operation == "create":
            return adapter.create_appointment(
                row.slot, row.contact, row.idempotency_key, timeout
            ).external_id
        assert row.target_external_id is not None
        if row.operation == "reschedule":
            return adapter.reschedule_appointment(
                row.target_external_id, row.slot, row.idempotency_key, timeout
            ).external_id
        adapter.cancel_appointment(row.target_external_id, row.idempotency_key, timeout)
        return row.target_external_id

    try:
        return Attempt("confirmed", call_with_deadline(run, timeout))
    except SlotTaken:
        return Attempt("rejected")
    except IntegrationUnavailable:
        return Attempt("failed")
    except Exception:
        return Attempt("unknown")


def _result_for(row: BookingRow, request_id: UUID | None = None) -> BookingResult:
    outcomes = {
        "confirmed": Outcome.CONFIRMED,
        "rejected": Outcome.SLOT_TAKEN,
        "unknown": Outcome.UNKNOWN,
        "pending": Outcome.IN_PROGRESS,
    }
    return BookingResult(
        outcomes.get(row.status, Outcome.REQUEST_FILED), row.id, row.external_id, request_id
    )


def close_request(
    conn: psycopg.Connection, booking_id: UUID, external_id: str, outcome: str
) -> None:
    conn.execute(
        """
        UPDATE booking_requests
        SET status = 'closed', outcome = %s, external_id = %s, closed_at = now()
        WHERE booking_id = %s AND status <> 'closed'
        """,
        (outcome, external_id, booking_id),
    )


def settle(
    conn: psycopg.Connection,
    row: BookingRow,
    attempt: Attempt,
    settings: BookingSettings,
    now: datetime,
) -> BookingResult:
    """Record an attempt, moving only from an open status so a later result cannot undo it."""
    with tenant_transaction(conn, row.tenant_id):
        changed = conn.execute(
            """
            UPDATE bookings SET status = %s, external_id = %s, updated_at = now()
            WHERE id = %s AND status IN ('pending', 'unknown')
            """,
            (attempt.status, attempt.external_id, row.id),
        ).rowcount
        if not changed:
            current = load_booking(conn, row.id)
            assert current is not None
            return _result_for(current)

        request_id: UUID | None = None
        if attempt.status == "confirmed":
            assert attempt.external_id is not None
            close_request(conn, row.id, attempt.external_id, "confirmed")
        elif attempt.status == "rejected":
            conn.execute(
                "DELETE FROM slots_cache WHERE tenant_id = %s AND provider = %s AND slot_id = %s",
                (row.tenant_id, row.provider, row.slot_id),
            )
        else:
            awaiting = attempt.status == "unknown"
            request_id = file_request(
                conn,
                row.tenant_id,
                row.call_id,
                row.contact,
                f"booking.{row.operation}",
                dedupe_key=row.idempotency_key,
                status=REQUEST_AWAITING if awaiting else REQUEST_OPEN,
                booking_id=row.id,
            )
            if awaiting:
                enqueue_reconcile(conn, row.tenant_id, row.id, 0, settings.reconcile_delay, now)
        current = load_booking(conn, row.id)
    assert current is not None
    return _result_for(current, request_id)


def _open(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    operation: Operation,
    key: str,
    provider: str,
    slot: Slot,
    target: str | None,
    contact: Contact,
) -> tuple[UUID | None, BookingRow]:
    """Insert the operation. Return (new id or None if it already existed, its row)."""
    inserted = conn.execute(
        """
        INSERT INTO bookings (tenant_id, call_id, operation, idempotency_key, provider, slot_id,
                              service_id, location_id, resource_id, starts_at, ends_at,
                              target_external_id, contact_name, contact_phone)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
        RETURNING id
        """,
        (
            tenant_id, call_id, operation, key, provider, slot.slot_id, slot.service_id,
            slot.location_id, slot.resource_id, slot.starts_at, slot.ends_at, target,
            contact.name, contact.phone,
        ),
    ).fetchone()
    if inserted is not None:
        row = load_booking(conn, UUID(str(inserted[0])))
        assert row is not None
        return row.id, row
    existing = conn.execute(
        "SELECT id FROM bookings WHERE tenant_id = %s AND idempotency_key = %s", (tenant_id, key)
    ).fetchone()
    assert existing is not None
    row = load_booking(conn, UUID(str(existing[0])))
    assert row is not None
    return None, row


def _run_live(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    operation: Operation,
    key: str,
    adapter: BookingAdapter | None,
    slot: Slot,
    target: str | None,
    contact: Contact,
    settings: BookingSettings,
    now: datetime,
) -> BookingResult:
    if conn.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError("external write must run outside a transaction")
    if adapter is None:
        request_id = file_request(
            conn, tenant_id, call_id, contact, f"booking.{operation}", dedupe_key=key
        )
        return BookingResult(Outcome.REQUEST_FILED, request_id=request_id)
    with tenant_transaction(conn, tenant_id):
        new_id, row = _open(
            conn, tenant_id, call_id, operation, key, adapter.provider, slot, target, contact
        )
        if new_id is not None:
            # Committed with the row: if this process dies, the operation is still resolved.
            enqueue_reconcile(conn, tenant_id, new_id, 0, settings.reconcile_delay, now)
    if new_id is None:
        return _result_for(row)
    return settle(conn, row, attempt_write(adapter, row, settings.write_timeout), settings, now)


def book(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    proposal: Proposal,
    confirmation: Confirmation,
    adapter: BookingAdapter | None,
    *,
    now: datetime,
    settings: BookingSettings = DEFAULT_SETTINGS,
) -> BookingResult:
    """Create an appointment for details the caller confirmed. Safe to repeat."""
    if confirmation.fingerprint != proposal.fingerprint:
        raise ConfirmationRequired
    key = f"{call_id}:{proposal.slot.key}"
    return _run_live(
        conn, tenant_id, call_id, "create", key, adapter, proposal.slot, None,
        proposal.contact, settings, now,
    )


def reschedule(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    target: Appointment,
    proposal: Proposal,
    confirmation: Confirmation,
    adapter: BookingAdapter | None,
    *,
    now: datetime,
    settings: BookingSettings = DEFAULT_SETTINGS,
) -> BookingResult:
    if confirmation.fingerprint != proposal.fingerprint:
        raise ConfirmationRequired
    key = f"{call_id}:reschedule:{target.external_id}:{proposal.slot.key}"
    return _run_live(
        conn, tenant_id, call_id, "reschedule", key, adapter, proposal.slot, target.external_id,
        proposal.contact, settings, now,
    )


def cancel(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    target: Appointment,
    contact: Contact,
    adapter: BookingAdapter | None,
    *,
    now: datetime,
    settings: BookingSettings = DEFAULT_SETTINGS,
) -> BookingResult:
    key = f"{call_id}:cancel:{target.external_id}"
    # A cancel has no new slot; the row keeps the appointment's own time for the search.
    slot = Slot(
        slot_id="",
        service_id=target.service_id,
        location_id=target.location_id,
        resource_id="",
        starts_at=target.starts_at,
        ends_at=target.starts_at + timedelta(minutes=1),
    )
    # The search runs on the appointment's own phone, whoever is calling about it.
    owner = Contact(name=contact.name, phone=target.contact_phone)
    return _run_live(
        conn, tenant_id, call_id, "cancel", key, adapter, slot, target.external_id, owner,
        settings, now,
    )


def enqueue_booking(
    conn: psycopg.Connection,
    tenant_id: UUID,
    call_id: UUID,
    proposal: Proposal,
    confirmation: Confirmation,
    provider: str,
) -> UUID:
    """Queue a create for the worker, for callers that do not wait on the line."""
    if confirmation.fingerprint != proposal.fingerprint:
        raise ConfirmationRequired
    key = f"{call_id}:{proposal.slot.key}"
    with tenant_transaction(conn, tenant_id):
        new_id, row = _open(
            conn, tenant_id, call_id, "create", key, provider, proposal.slot, None,
            proposal.contact,
        )
        if new_id is not None:
            queue.enqueue(
                conn, tenant_id, CREATE_KIND, {"booking_id": str(new_id)}, dedupe_key=str(new_id)
            )
    return row.id
