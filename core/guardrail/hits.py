"""Journal of guardrail firings (guardrail_hits). Stores rule ids and hashes, never text."""

from __future__ import annotations

from collections.abc import Iterable
from uuid import UUID

import psycopg

from core.guardrail.models import Hit


def record_hits(
    conn: psycopg.Connection, *, tenant_id: UUID, call_id: UUID, hits: Iterable[Hit]
) -> int:
    """Write the hits in the caller's tenant transaction. Returns how many were written."""
    written = 0
    for hit in hits:
        conn.execute(
            "INSERT INTO guardrail_hits (tenant_id, call_id, rule_id, action, fail_closed) "
            "VALUES (%s, %s, %s, %s, %s)",
            (tenant_id, call_id, hit.rule_id, hit.action.value, hit.fail_closed),
        )
        written += 1
    return written
