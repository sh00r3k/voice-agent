"""Job queue operations. Delivery is at least once, so handlers must be idempotent (AR-5)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from core.security.logs import is_error_code

logger = logging.getLogger(__name__)
DEFAULT_LEASE_SECONDS = 60
DEFAULT_TENANT_LIMIT = 10


class LeaseLost(RuntimeError):
    """The lease expired or moved on. Roll back the handler's transaction."""


@dataclass(frozen=True)
class Job:
    id: int
    tenant_id: UUID | None
    kind: str
    payload: dict[str, Any]
    lease_token: UUID
    attempts: int


def enqueue(
    conn: psycopg.Connection,
    tenant_id: UUID,
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    run_at: datetime | None = None,
    priority: int = 100,
    dedupe_key: str | None = None,
) -> int | None:
    """Insert a job in the caller's transaction. Return its id, or None if deduplicated."""
    row = conn.execute(
        """
        INSERT INTO jobs (tenant_id, kind, payload, run_at, priority, dedupe_key)
        VALUES (%s, %s, %s, COALESCE(%s, now()), %s, %s)
        ON CONFLICT (tenant_id, kind, dedupe_key)
          WHERE dedupe_key IS NOT NULL AND status IN ('ready', 'running')
          DO NOTHING
        RETURNING id
        """,
        (tenant_id, kind, Jsonb(payload or {}), run_at, priority, dedupe_key),
    ).fetchone()
    return None if row is None else int(row[0])


def claim(
    conn: psycopg.Connection,
    worker: str,
    batch: int = 1,
    *,
    lease_seconds: int = DEFAULT_LEASE_SECONDS,
    tenant_limit: int = DEFAULT_TENANT_LIMIT,
) -> list[Job]:
    rows = conn.execute(
        "SELECT * FROM claim_jobs(%s, %s, %s, %s)", (worker, batch, lease_seconds, tenant_limit)
    ).fetchall()
    return [Job(*row) for row in rows]


def extend(conn: psycopg.Connection, job: Job, lease_seconds: int = DEFAULT_LEASE_SECONDS) -> None:
    row = conn.execute(
        "SELECT extend_lease(%s, %s, %s)", (job.id, job.lease_token, lease_seconds)
    ).fetchone()
    if row is None or not row[0]:
        raise LeaseLost(str(job.id))


def complete(conn: psycopg.Connection, job: Job) -> None:
    """Mark done in the caller's transaction, alongside the handler's result."""
    row = conn.execute("SELECT complete_job(%s, %s)", (job.id, job.lease_token)).fetchone()
    if row is None or not row[0]:
        raise LeaseLost(str(job.id))


def fail(
    conn: psycopg.Connection, job: Job, error_code: str, *, permanent: bool = False
) -> str:
    """Record a failure and return the new status, ``ready`` or ``dead``.

    Accepts only a machine error code, because free text could carry personal data.
    """
    if not is_error_code(error_code):
        raise ValueError("error_code must be a machine code")
    row = conn.execute(
        "SELECT fail_job(%s, %s, %s, %s)", (job.id, job.lease_token, error_code, permanent)
    ).fetchone()
    if row is None or row[0] is None:
        raise LeaseLost(str(job.id))
    status = str(row[0])
    if status == "dead":
        logger.error("job.dead", extra={"job_id": job.id, "error_code": error_code})
    return status


def reap(conn: psycopg.Connection, batch: int = 500) -> tuple[int, int]:
    """Return expired leases to the queue. Return counts of (requeued, dead)."""
    row = conn.execute("SELECT * FROM reap_expired(%s)", (batch,)).fetchone()
    assert row is not None
    requeued, dead = int(row[0]), int(row[1])
    if dead:
        logger.error("job.dead", extra={"count": dead, "error_code": "lease_expired"})
    return requeued, dead
