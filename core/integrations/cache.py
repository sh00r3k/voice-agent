"""Read caches for catalog, slots and upcoming appointments, each with a freshness date."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

import psycopg

from core.db.tenant import tenant_transaction
from core.integrations.models import Appointment, Service, Slot

Scope = Literal["catalog", "slots", "appointments"]


@dataclass(frozen=True)
class SlotOffer:
    """Slots may be named to the caller only when ``fresh`` is true."""

    slots: tuple[Slot, ...]
    fresh: bool
    synced_at: datetime | None


@dataclass(frozen=True)
class CatalogView:
    services: tuple[Service, ...]
    fresh: bool
    synced_at: datetime | None


def mark_synced(
    conn: psycopg.Connection, tenant_id: UUID, provider: str, scope: Scope, now: datetime
) -> None:
    conn.execute(
        """
        INSERT INTO integration_sync_state (tenant_id, provider, scope, synced_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (tenant_id, provider, scope) DO UPDATE SET synced_at = EXCLUDED.synced_at
        """,
        (tenant_id, provider, scope, now),
    )


def _synced_at(
    conn: psycopg.Connection, tenant_id: UUID, provider: str, scope: Scope
) -> datetime | None:
    row = conn.execute(
        "SELECT synced_at FROM integration_sync_state "
        "WHERE tenant_id = %s AND provider = %s AND scope = %s",
        (tenant_id, provider, scope),
    ).fetchone()
    return None if row is None else row[0]


def replace_catalog(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    services: Sequence[Service],
    now: datetime,
) -> None:
    """Swap the whole catalog. Call inside the tenant's transaction."""
    conn.execute(
        "DELETE FROM catalog_cache WHERE tenant_id = %s AND provider = %s", (tenant_id, provider)
    )
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO catalog_cache (tenant_id, provider, service_id, location_id, name,
                                       duration_minutes, price_minor, synced_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    tenant_id, provider, s.service_id, s.location_id, s.name,
                    s.duration_minutes, s.price_minor, now,
                )
                for s in services
            ],
        )
    mark_synced(conn, tenant_id, provider, "catalog", now)


def replace_slots(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    slots: Sequence[Slot],
    now: datetime,
) -> None:
    """Swap the whole schedule. Call inside the tenant's transaction."""
    conn.execute(
        "DELETE FROM slots_cache WHERE tenant_id = %s AND provider = %s", (tenant_id, provider)
    )
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO slots_cache (tenant_id, provider, slot_id, service_id, location_id,
                                     resource_id, starts_at, ends_at, synced_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (
                    tenant_id, provider, s.slot_id, s.service_id, s.location_id,
                    s.resource_id, s.starts_at, s.ends_at, now,
                )
                for s in slots
            ],
        )
    mark_synced(conn, tenant_id, provider, "slots", now)


def sync_appointments(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    appointments: Sequence[Appointment],
    start: datetime,
    end: datetime,
    now: datetime,
    *,
    complete: bool = False,
) -> None:
    """Upsert the window. Absence cancels an active row only with a proven complete answer.

    Only the synced window is touched: a row outside it was simply not asked about. An empty
    or truncated answer proves nothing, so without ``complete`` rows stay as they are. A row
    in an unknown status is not stored: its previous state is kept until a real answer comes.
    """
    known = [a for a in appointments if a.status != "unknown"]
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO appointments_cache (tenant_id, provider, external_id, source,
                                            contact_phone, service_id, location_id, starts_at,
                                            status, last_seen_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, provider, external_id) DO UPDATE
              SET contact_phone = EXCLUDED.contact_phone, service_id = EXCLUDED.service_id,
                  location_id = EXCLUDED.location_id, starts_at = EXCLUDED.starts_at,
                  status = EXCLUDED.status, last_seen_at = EXCLUDED.last_seen_at
            """,
            [
                (
                    tenant_id, provider, a.external_id, provider, a.contact_phone,
                    a.service_id, a.location_id, a.starts_at, a.status, now,
                )
                for a in known
            ],
        )
    if complete and appointments:
        conn.execute(
            """
            UPDATE appointments_cache SET status = 'cancelled'
            WHERE tenant_id = %s AND provider = %s AND status = 'active'
              AND starts_at >= %s AND starts_at < %s AND external_id <> ALL(%s)
            """,
            (tenant_id, provider, start, end, [a.external_id for a in appointments]),
        )
    mark_synced(conn, tenant_id, provider, "appointments", now)


def offer_slots(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    service_id: str,
    location_id: str,
    *,
    max_age: timedelta,
    now: datetime,
    limit: int = 5,
) -> SlotOffer:
    """Return slots to offer. A stale or never-synced schedule yields no slots at all."""
    with tenant_transaction(conn, tenant_id):
        synced_at = _synced_at(conn, tenant_id, provider, "slots")
        if synced_at is None or now - synced_at > max_age:
            return SlotOffer((), False, synced_at)
        rows = conn.execute(
            """
            SELECT slot_id, service_id, location_id, resource_id, starts_at, ends_at
            FROM slots_cache
            WHERE tenant_id = %s AND provider = %s AND service_id = %s AND location_id = %s
              AND starts_at > %s
            ORDER BY starts_at, slot_id
            LIMIT %s
            """,
            (tenant_id, provider, service_id, location_id, now, limit),
        ).fetchall()
    slots = tuple(
        Slot(
            slot_id=r[0], service_id=r[1], location_id=r[2], resource_id=r[3],
            starts_at=r[4], ends_at=r[5],
        )
        for r in rows
    )
    return SlotOffer(slots, True, synced_at)


def read_catalog(
    conn: psycopg.Connection,
    tenant_id: UUID,
    provider: str,
    *,
    max_age: timedelta,
    now: datetime,
) -> CatalogView:
    """Return services for naming prices and names. Stale data yields nothing."""
    with tenant_transaction(conn, tenant_id):
        synced_at = _synced_at(conn, tenant_id, provider, "catalog")
        if synced_at is None or now - synced_at > max_age:
            return CatalogView((), False, synced_at)
        rows = conn.execute(
            """
            SELECT service_id, location_id, name, duration_minutes, price_minor
            FROM catalog_cache WHERE tenant_id = %s AND provider = %s
            ORDER BY name, service_id, location_id
            """,
            (tenant_id, provider),
        ).fetchall()
    services = tuple(
        Service(
            service_id=r[0], location_id=r[1], name=r[2], duration_minutes=r[3], price_minor=r[4]
        )
        for r in rows
    )
    return CatalogView(services, True, synced_at)
