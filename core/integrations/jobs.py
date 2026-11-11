"""Queue handlers. Delivery is at least once, so each one is safe to run again (AR-5)."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Literal, cast
from uuid import UUID

import psycopg

from core.integrations import cache
from core.integrations.booking import (
    CREATE_KIND,
    DEFAULT_SETTINGS,
    RECONCILE_KIND,
    REQUEST_AWAITING,
    REQUEST_OPEN,
    Attempt,
    BookingRow,
    BookingSettings,
    attempt_write,
    call_with_deadline,
    close_request,
    enqueue_reconcile,
    file_request,
    load_booking,
    settle,
)
from core.integrations.models import Appointment, BookingAdapter
from core.jobs import queue
from core.jobs.queue import Job
from core.jobs.worker import Handler, PermanentJobError

AdapterFactory = Callable[[psycopg.Connection, UUID, str], BookingAdapter | None]
logger = logging.getLogger(__name__)
Clock = Callable[[], datetime]


def load_adapter_factory(env: Mapping[str, str]) -> AdapterFactory | None:
    """BOOKING_ADAPTER_FACTORY names a ``module:callable`` that returns an AdapterFactory."""
    spec = env.get("BOOKING_ADAPTER_FACTORY")
    if not spec:
        logger.warning(
            "worker.integrations_disabled", extra={"error_code": "integrations.no_adapters"}
        )
        return None
    module_name, _, attribute = spec.partition(":")
    make = getattr(importlib.import_module(module_name), attribute)
    return cast(AdapterFactory, make(env))


SyncKind = Literal[
    "integration.sync_catalog", "integration.sync_slots", "integration.sync_appointments"
]
SYNC_CATALOG_KIND: SyncKind = "integration.sync_catalog"
SYNC_SLOTS_KIND: SyncKind = "integration.sync_slots"
SYNC_APPOINTMENTS_KIND: SyncKind = "integration.sync_appointments"


@dataclass(frozen=True)
class SyncSettings:
    catalog_interval: timedelta = timedelta(hours=6)
    slots_interval: timedelta = timedelta(minutes=2)
    appointments_interval: timedelta = timedelta(minutes=15)
    horizon: timedelta = timedelta(days=14)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _booking_id(job: Job) -> UUID:
    try:
        return UUID(str(job.payload["booking_id"]))
    except (KeyError, ValueError):
        raise PermanentJobError("booking.bad_payload") from None


def _tenant(job: Job) -> UUID:
    if job.tenant_id is None:
        raise PermanentJobError("booking.no_tenant")
    return job.tenant_id


def schedule_sync(
    conn: psycopg.Connection,
    tenant_id: UUID,
    kind: SyncKind,
    provider: str,
    interval: timedelta,
    now: datetime,
) -> None:
    """Enqueue the next run. The time bucket in the key lets a running job add its successor."""
    seconds = int(interval.total_seconds())
    bucket = int(now.timestamp()) // seconds + 1
    queue.enqueue(
        conn,
        tenant_id,
        kind,
        {"provider": provider},
        run_at=datetime.fromtimestamp(bucket * seconds, UTC),
        dedupe_key=f"{provider}:{bucket}",
    )


def _reconcile_hit(row: BookingRow, found: list[Appointment]) -> str | None:
    """Return the external id proving the operation took effect, if the search shows one."""
    if row.operation == "cancel":
        # Only the target reported as cancelled proves it: an empty or partial search does not.
        cancelled = any(
            a.external_id == row.target_external_id and a.status == "cancelled" for a in found
        )
        return row.target_external_id if cancelled else None
    active = [a for a in found if a.status == "active"]
    matching = [
        a
        for a in active
        if a.contact_phone == row.contact_phone
        and a.starts_at == row.starts_at
        and a.location_id == row.location_id
    ]
    return matching[0].external_id if matching else None


def _search(
    adapter: BookingAdapter | None, row: BookingRow, timeout: float
) -> list[Appointment] | None:
    """Return the search result, or None when the search itself could not be completed."""
    if adapter is None:
        return None
    try:
        return call_with_deadline(
            lambda: adapter.find_appointments(row.contact_phone, row.starts_at, timeout), timeout
        )
    except Exception:
        return None


@dataclass(frozen=True)
class _Deps:
    """What the handlers share: the adapter lookup, their settings and the clock."""

    adapters: AdapterFactory
    booking: BookingSettings
    sync: SyncSettings
    clock: Clock


def _create(deps: _Deps, conn: psycopg.Connection, job: Job) -> None:
    row = load_booking(conn, _booking_id(job), lock=True)
    if row is None:
        raise PermanentJobError("booking.not_found")
    if row.status != "pending":
        return
    adapter = deps.adapters(conn, _tenant(job), row.provider)
    if adapter is None:
        settle(conn, row, Attempt("failed"), deps.booking, deps.clock())
        return
    timeout = deps.booking.background_timeout
    # A redelivery may follow a write that took effect. Without provider idempotency a
    # miss proves nothing, so this resolves by search and never writes a second time.
    if job.attempts > 1 and not adapter.supports_idempotency:
        found = _search(adapter, row, timeout)
        hit = _reconcile_hit(row, found) if found is not None else None
        attempt = Attempt("confirmed", hit) if hit is not None else Attempt("unknown")
    else:
        attempt = attempt_write(adapter, row, timeout)
    settle(conn, row, attempt, deps.booking, deps.clock())


def _confirm_reconciled(conn: psycopg.Connection, row: BookingRow, hit: str) -> None:
    conn.execute(
        "UPDATE bookings SET status = 'confirmed', external_id = %s, updated_at = now() "
        "WHERE id = %s",
        (hit, row.id),
    )
    close_request(conn, row.id, hit, "reconciled")


def _mark_unknown(conn: psycopg.Connection, tenant_id: UUID, row: BookingRow) -> None:
    """The writer died before recording a result, which is an unknown outcome."""
    conn.execute(
        "UPDATE bookings SET status = 'unknown', updated_at = now() WHERE id = %s",
        (row.id,),
    )
    file_request(
        conn,
        tenant_id,
        row.call_id,
        row.contact,
        f"booking.{row.operation}",
        dedupe_key=row.idempotency_key,
        status=REQUEST_AWAITING,
        booking_id=row.id,
    )


def _hand_to_administrator(conn: psycopg.Connection, row: BookingRow, *, searched: bool) -> None:
    """End reconciliation: the request reopens for the administrator with the final outcome."""
    final = "not_found" if searched else "unresolved"
    conn.execute(
        "UPDATE bookings SET status = %s, updated_at = now() WHERE id = %s", (final, row.id)
    )
    conn.execute(
        "UPDATE booking_requests SET status = %s, outcome = %s "
        "WHERE booking_id = %s AND status = %s",
        (REQUEST_OPEN, final, row.id, REQUEST_AWAITING),
    )


def _reconcile(deps: _Deps, conn: psycopg.Connection, job: Job) -> None:
    tenant_id = _tenant(job)
    row = load_booking(conn, _booking_id(job), lock=True)
    if row is None:
        raise PermanentJobError("booking.not_found")
    if row.status not in ("pending", "unknown"):
        return
    round_number = int(job.payload.get("round", 0))
    adapter = deps.adapters(conn, tenant_id, row.provider)
    found = _search(adapter, row, deps.booking.background_timeout)
    hit = _reconcile_hit(row, found) if found is not None else None
    if hit is not None:
        _confirm_reconciled(conn, row, hit)
        return
    if row.status == "pending":
        _mark_unknown(conn, tenant_id, row)
    if round_number + 1 < deps.booking.reconcile_rounds:
        interval = deps.booking.reconcile_interval
        enqueue_reconcile(conn, tenant_id, row.id, round_number + 1, interval, deps.clock())
        return
    # Only here does the administrator get the case: a miss needs time to be meaningful.
    _hand_to_administrator(conn, row, searched=found is not None)


def _provider_of(job: Job) -> str:
    try:
        return str(job.payload["provider"])
    except KeyError:
        raise PermanentJobError("sync.bad_payload") from None


# One pull from the provider into the cache: (conn, tenant, provider, adapter, now, settings).
SyncStep = Callable[[psycopg.Connection, UUID, str, BookingAdapter, datetime, SyncSettings], None]


def _sync_catalog(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    adapter: BookingAdapter,
    now: datetime,
    _settings: SyncSettings,
) -> None:
    cache.replace_catalog(conn, tenant_id, provider, adapter.list_services(), now)


def _sync_slots(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    adapter: BookingAdapter,
    now: datetime,
    settings: SyncSettings,
) -> None:
    slots = adapter.list_slots(now, now + settings.horizon)
    cache.replace_slots(conn, tenant_id, provider, slots, now)


def _sync_appointments(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    adapter: BookingAdapter,
    now: datetime,
    settings: SyncSettings,
) -> None:
    end = now + settings.horizon
    appointments = adapter.list_appointments(now, end)
    complete = bool(getattr(adapter, "lists_all_appointments", False))
    cache.sync_appointments(
        conn, tenant_id, provider, appointments, now, end, now, complete=complete
    )


def _sync_handler(deps: _Deps, kind: SyncKind, interval: timedelta, step: SyncStep) -> Handler:
    """Run one sync step, then schedule the next run of the same kind."""

    def handle(conn: psycopg.Connection, job: Job) -> None:
        tenant_id, provider = _tenant(job), _provider_of(job)
        adapter = deps.adapters(conn, tenant_id, provider)
        if adapter is None:
            return
        now = deps.clock()
        step(conn, tenant_id, provider, adapter, now, deps.sync)
        schedule_sync(conn, tenant_id, kind, provider, interval, now)

    return handle


def build_handlers(
    adapters: AdapterFactory,
    *,
    booking: BookingSettings = DEFAULT_SETTINGS,
    sync: SyncSettings | None = None,
    clock: Clock = _utcnow,
) -> dict[str, Handler]:
    deps = _Deps(adapters, booking, sync or SyncSettings(), clock)
    intervals = deps.sync
    return {
        CREATE_KIND: partial(_create, deps),
        RECONCILE_KIND: partial(_reconcile, deps),
        SYNC_CATALOG_KIND: _sync_handler(
            deps, SYNC_CATALOG_KIND, intervals.catalog_interval, _sync_catalog
        ),
        SYNC_SLOTS_KIND: _sync_handler(
            deps, SYNC_SLOTS_KIND, intervals.slots_interval, _sync_slots
        ),
        SYNC_APPOINTMENTS_KIND: _sync_handler(
            deps, SYNC_APPOINTMENTS_KIND, intervals.appointments_interval, _sync_appointments
        ),
    }
