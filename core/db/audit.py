"""Journal of access to recordings and transcripts (SR-5)."""

from __future__ import annotations

from uuid import UUID

import psycopg


class ReasonRequired(ValueError):
    """Access that requires a reason was requested without one."""


def record_access(
    conn: psycopg.Connection,
    *,
    tenant_id: UUID,
    user_id: UUID,
    action: str,
    call_id: UUID,
    reason: str | None,
    reason_required: bool = True,
) -> None:
    """Journal an access in the caller's transaction, before the content is returned."""
    cleaned = (reason or "").strip() or None
    if reason_required and cleaned is None:
        raise ReasonRequired(action)
    conn.execute(
        "INSERT INTO audit_log (tenant_id, user_id, action, call_id, reason) "
        "VALUES (%s, %s, %s, %s, %s)",
        (tenant_id, user_id, action, call_id, cleaned),
    )
