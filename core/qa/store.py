"""Persistence of QA results. Delivery is at least once, so saving is an idempotent upsert."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from core.jobs import queue
from core.qa.schemas import QAResult

QA_KIND = "qa.score"
DOWNGRADE_REFUSED = "downgrade_refused"


def enqueue_qa(conn: psycopg.Connection, tenant_id: UUID, call_id: UUID) -> int | None:
    """Schedule QA for a finished call. Call in the transaction that finishes the call."""
    return queue.enqueue(
        conn,
        tenant_id,
        QA_KIND,
        {"call_id": str(call_id)},
        dedupe_key=f"qa:{call_id}",
    )


def save_result(
    conn: psycopg.Connection, tenant_id: UUID, result: QAResult, started_at: datetime
) -> None:
    """Upsert a result. A re-run cannot lower a queue: the earlier alarm and reasons stay."""
    conn.execute(
        """
        INSERT INTO qa_results (
          tenant_id, call_id, status, queue, score_pct, flags, reasons, reason_codes,
          error_codes, intent, resolution, booked, transferred, synthetic, provider,
          policy_version, started_at
        ) VALUES (
          %(tenant)s, %(call)s, 'scored', %(queue)s, %(score)s, %(flags)s, %(reasons)s,
          %(codes)s, %(errors)s, %(intent)s, %(resolution)s, %(booked)s, %(transferred)s,
          %(synthetic)s, %(provider)s, %(version)s, %(started)s
        )
        ON CONFLICT (tenant_id, call_id) DO UPDATE SET
          queue = CASE WHEN qa_queue_rank(qa_results.queue) > qa_queue_rank(EXCLUDED.queue)
                       THEN qa_results.queue ELSE EXCLUDED.queue END,
          flags = CASE WHEN qa_queue_rank(qa_results.queue) > qa_queue_rank(EXCLUDED.queue)
                       THEN qa_results.flags ELSE EXCLUDED.flags END,
          reasons = CASE WHEN qa_queue_rank(qa_results.queue) > qa_queue_rank(EXCLUDED.queue)
                         THEN qa_results.reasons ELSE EXCLUDED.reasons END,
          reason_codes = CASE
            WHEN qa_queue_rank(qa_results.queue) > qa_queue_rank(EXCLUDED.queue)
            THEN array_append(array_remove(qa_results.reason_codes, %(refused)s), %(refused)s)
            ELSE EXCLUDED.reason_codes END,
          status = 'scored',
          score_pct = EXCLUDED.score_pct,
          error_codes = EXCLUDED.error_codes,
          intent = EXCLUDED.intent,
          resolution = EXCLUDED.resolution,
          booked = EXCLUDED.booked,
          transferred = EXCLUDED.transferred,
          provider = EXCLUDED.provider,
          policy_version = EXCLUDED.policy_version,
          updated_at = now()
        """,
        {
            "tenant": tenant_id,
            "call": result.call_id,
            "queue": result.triage.queue,
            "score": result.score_pct,
            "flags": Jsonb([flag.model_dump() for flag in result.flags]),
            "reasons": result.triage.reasons,
            "codes": result.triage.reason_codes,
            "errors": result.error_codes,
            "intent": result.summary.intent,
            "resolution": result.summary.resolution,
            "booked": result.booked,
            "transferred": result.transferred,
            "synthetic": result.synthetic,
            "provider": result.provider,
            "version": result.triage.policy_version,
            "started": started_at,
            "refused": DOWNGRADE_REFUSED,
        },
    )


def delete_expired_results(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """Retention target: QA evidence quotes the call, so it expires with the call."""
    rows = conn.execute(
        "DELETE FROM qa_results WHERE started_at < %s RETURNING call_id", (cutoff,)
    ).fetchall()
    return [row[0] for row in rows]
