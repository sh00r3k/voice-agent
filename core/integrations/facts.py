"""Guardrail fact source backed by the integration caches (VR-2).

Stale data is left out entirely, so the guardrail has nothing to confirm a stale claim with.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import psycopg

from core.db.tenant import tenant_transaction
from core.guardrail.facts import FactKind, FactSnapshot, ServiceFact
from core.integrations import cache

_MINOR_UNITS = Decimal(100)
_MAX_SLOTS = 200


class CacheFactSource:
    """Implements ``core.guardrail.facts.FactSource`` for one tenant and provider."""

    def __init__(
        self,
        conn: psycopg.Connection,
        tenant_id: UUID,
        provider: str,
        *,
        catalog_max_age: timedelta,
        slots_max_age: timedelta,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._conn = conn
        self._tenant_id = tenant_id
        self._provider = provider
        self._catalog_max_age = catalog_max_age
        self._slots_max_age = slots_max_age
        self._clock = clock

    def _slot_starts(self, now: datetime) -> tuple[tuple[datetime, ...] | None, datetime | None]:
        with tenant_transaction(self._conn, self._tenant_id):
            synced = self._conn.execute(
                "SELECT synced_at FROM integration_sync_state "
                "WHERE tenant_id = %s AND provider = %s AND scope = 'slots'",
                (self._tenant_id, self._provider),
            ).fetchone()
            if synced is None or now - synced[0] > self._slots_max_age:
                return None, None
            rows = self._conn.execute(
                """
                SELECT DISTINCT starts_at FROM slots_cache
                WHERE tenant_id = %s AND provider = %s AND starts_at > %s
                ORDER BY starts_at LIMIT %s
                """,
                (self._tenant_id, self._provider, now, _MAX_SLOTS),
            ).fetchall()
        return tuple(row[0] for row in rows), synced[0]

    def snapshot(self) -> FactSnapshot:
        now = self._clock()
        catalog = cache.read_catalog(
            self._conn, self._tenant_id, self._provider, max_age=self._catalog_max_age, now=now
        )
        slots, slots_synced = self._slot_starts(now)
        fetched: dict[FactKind, datetime] = {}
        if catalog.fresh and catalog.synced_at is not None:
            fetched[FactKind.PRICE] = catalog.synced_at
        if slots_synced is not None:
            fetched[FactKind.AVAILABILITY] = slots_synced
        return FactSnapshot(
            services=tuple(
                ServiceFact(
                    name=service.name,
                    price=None
                    if service.price_minor is None
                    else Decimal(service.price_minor) / _MINOR_UNITS,
                )
                for service in catalog.services
            ),
            slots=slots,
            fetched_at=fetched,
        )
