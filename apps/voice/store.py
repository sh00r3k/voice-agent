"""Postgres operations of a call. Sync psycopg: the voice loop runs them through a thread."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg
from psycopg.types.json import Jsonb

from core.db.tenant import tenant_transaction
from core.guardrail.hits import record_hits
from core.guardrail.models import Hit
from core.jobs.queue import enqueue
from core.packs.extension import WorkRequest
from core.qa.store import enqueue_qa
from core.transfer import ForwardingMode

CALL_ENDED_KIND = "call.ended"


@dataclass(frozen=True)
class CallRef:
    call_id: UUID
    tenant_id: UUID
    location_id: UUID
    started_at: datetime
    attempt_id: UUID | None = None  # Set on a service call: the dial attempt it belongs to.


@dataclass(frozen=True)
class VoiceSettings:
    transfer_target: str
    forwarded_number: str
    mode: ForwardingMode
    greeting: str
    disclosure: str
    timezone: str
    work_start: time
    work_end: time
    whisper_supported: bool

    def working_hours(self, now: datetime | None = None) -> bool:
        local = (now or datetime.now(UTC)).astimezone(ZoneInfo(self.timezone)).time()
        return self.work_start <= local < self.work_end


class SettingsMissing(LookupError):
    """The location has no call settings."""


def load_settings(conn: psycopg.Connection, tenant_id: UUID, location_id: UUID) -> VoiceSettings:
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            "SELECT transfer_target, forwarded_number, forwarding_mode, greeting, disclosure, "
            "timezone, work_start, work_end, whisper_supported "
            "FROM voice_settings WHERE location_id = %s",
            (location_id,),
        ).fetchone()
    if row is None:
        raise SettingsMissing
    return VoiceSettings(row[0], row[1], ForwardingMode(row[2]), *row[3:])


def finish_call(
    conn: psycopg.Connection,
    ref: CallRef,
    *,
    status: str,
    end_reason: str,
    transcript: list[dict[str, str]],
    buffer_degraded: bool,
    transfer_reason: str | None = None,
    ended_at: datetime | None = None,
    transferred_at: datetime | None = None,
    transfer_summary: str | None = None,
    facts: list[dict[str, Any]] | None = None,
    hits: Sequence[Hit] = (),
) -> bool:
    """Close the call and enqueue its follow-up job in one transaction.

    Return False when the call was already closed, for example by the reaper: exactly one
    closer wins, so the follow-up job is created once.
    """
    with tenant_transaction(conn, ref.tenant_id):
        row = conn.execute(
            "UPDATE calls SET status = %s, ended_at = %s, end_reason = %s, transcript = %s, "
            "buffer_degraded = %s, transfer_reason = %s, transferred_at = %s, "
            "transfer_summary = %s, facts = %s "
            "WHERE id = %s AND started_at = %s AND status = 'active' RETURNING 1",
            (
                status,
                ended_at or datetime.now(UTC),
                end_reason,
                Jsonb(transcript),
                buffer_degraded,
                transfer_reason,
                transferred_at,
                transfer_summary,
                None if facts is None else Jsonb(facts),
                ref.call_id,
                ref.started_at,
            ),
        ).fetchone()
        if row is None:
            return False
        payload: dict[str, Any] = {
            "call_id": str(ref.call_id),
            "started_at": ref.started_at.isoformat(),
            "status": status,
        }
        enqueue(conn, ref.tenant_id, CALL_ENDED_KIND, payload, dedupe_key=str(ref.call_id))
        if transcript:  # A call nobody spoke on has nothing to score.
            enqueue_qa(conn, ref.tenant_id, ref.call_id)
        record_hits(conn, tenant_id=ref.tenant_id, call_id=ref.call_id, hits=hits)
    return True


def create_work_request(conn: psycopg.Connection, ref: CallRef, request: WorkRequest) -> str:
    """Store an intake or an order for the console. A repeated key returns the first row."""
    with tenant_transaction(conn, ref.tenant_id):
        row = conn.execute(
            """
            INSERT INTO requests (tenant_id, location_id, call_id, call_started_at, kind, reason,
                                  contact_phone, contact_name, topic, callback_promised, urgent,
                                  dedupe_key)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, dedupe_key) WHERE dedupe_key IS NOT NULL
            DO UPDATE SET dedupe_key = EXCLUDED.dedupe_key
            RETURNING id
            """,
            (
                ref.tenant_id, ref.location_id, ref.call_id, ref.started_at, request.kind,
                request.reason, request.contact_phone, request.contact_name, request.topic,
                request.callback_promised, request.urgent, request.dedupe_key,
            ),
        ).fetchone()
    assert row is not None
    return str(row[0])


def create_callback_request(conn: psycopg.Connection, ref: CallRef, reason: str) -> None:
    with tenant_transaction(conn, ref.tenant_id):
        conn.execute(
            "INSERT INTO requests (tenant_id, location_id, call_id, call_started_at, kind, reason)"
            " VALUES (%s, %s, %s, %s, 'callback', %s) "
            "ON CONFLICT (tenant_id, call_id) WHERE kind = 'callback' AND call_id IS NOT NULL "
            "DO NOTHING",
            (ref.tenant_id, ref.location_id, ref.call_id, ref.started_at, reason),
        )
