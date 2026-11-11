"""Per-tenant deletion of recordings and transcripts past the retention period.

Stores of call data register a target; the call tables themselves arrive with later changes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from uuid import UUID

import psycopg

from core.db.tenant import tenant_transaction

RETENTION_KIND = "retention.sweep"
AUDIT_ACTION = "system.retention_delete"

# Deletes data older than the cutoff in the current transaction; returns affected call ids.
RetentionTarget = Callable[[psycopg.Connection, datetime], Sequence[UUID]]


def sweep_tenant(
    conn: psycopg.Connection,
    tenant_id: UUID,
    targets: Sequence[RetentionTarget],
    now: datetime,
) -> int:
    """Delete expired data and journal each call atomically. Return the number of calls."""
    with tenant_transaction(conn, tenant_id):
        row = conn.execute("SELECT retention_days FROM tenants WHERE id = %s", (tenant_id,))
        result = row.fetchone()
        if result is None:
            raise LookupError("tenant is not visible in its own context")
        cutoff = now - timedelta(days=int(result[0]))

        deleted = {call_id for target in targets for call_id in target(conn, cutoff)}
        for call_id in sorted(deleted):
            conn.execute(
                "INSERT INTO audit_log (tenant_id, action, call_id, reason) "
                "VALUES (%s, %s, %s, 'retention_expired')",
                (tenant_id, AUDIT_ACTION, call_id),
            )
    return len(deleted)
