"""Console ports over the tables of M2 (calls, requests), M3 (packs) and M4 (bookings)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import datetime
from typing import Any, LiteralString, cast
from uuid import UUID

import psycopg

from apps.console.ports import (
    CallRecord,
    CallStats,
    ManualBooking,
    PackField,
    Recording,
    RequestRecord,
    TranscriptTurn,
    TransferTargetUpdate,
)
from core.packs.loader import parse_manifest
from core.packs.repository import update_settings

_CALL_COLUMNS: LiteralString = (
    "c.id, c.location_id, c.started_at, c.ended_at, COALESCE(cu.phone, ''), c.status, "
    "c.transfer_reason"
)
# A list row shows only the reason. The summary quotes the caller, so it stays on the detail view.
_CALL_DETAIL_COLUMNS: LiteralString = (
    "c.id, c.location_id, c.started_at, c.ended_at, COALESCE(cu.phone, ''), c.status, "
    "COALESCE(c.transfer_summary, c.transfer_reason)"
)
_CALL_FROM: LiteralString = (
    "FROM calls c LEFT JOIN customers cu ON cu.tenant_id = c.tenant_id AND cu.id = c.customer_id"
)
_OUTCOMES = {"completed": "completed", "transferred": "transferred", "dropped": "abandoned"}

# A booking that may exist in the client's system maps to "unknown", so every status not
# listed here keeps manual booking closed. Shared by the read and the atomic update.
_RECONCILIATION: LiteralString = """
  CASE
    WHEN br.status = 'awaiting_reconcile' THEN 'unknown'
    WHEN br.booking_id IS NULL THEN 'none'
    ELSE COALESCE((
      SELECT CASE b.status
               WHEN 'confirmed' THEN 'confirmed'
               WHEN 'not_found' THEN 'not_found'
               WHEN 'unresolved' THEN 'unresolved'
               WHEN 'failed' THEN 'none'
               WHEN 'rejected' THEN 'none'
               ELSE 'unknown'
             END
      FROM bookings b WHERE b.tenant_id = br.tenant_id AND b.id = br.booking_id
    ), 'unknown')
  END
"""

_REQUESTS: LiteralString = (
    """
  SELECT br.id, c.location_id, br.call_id, br.created_at, br.contact_phone AS contact,
         br.topic, 'booking_' || br.status AS reason,
         CASE br.status WHEN 'closed' THEN 'done' ELSE 'open' END AS status,
         """
    + _RECONCILIATION
    + """ AS reconciliation
  FROM booking_requests br
  JOIN calls c ON c.tenant_id = br.tenant_id AND c.id = br.call_id
  UNION ALL
  SELECT r.id, r.location_id, r.call_id, r.created_at,
         COALESCE(r.contact_phone, cu.phone, ''),
         COALESCE(r.topic, r.kind), r.reason, r.status, 'none'
  FROM requests r
  LEFT JOIN calls c ON c.tenant_id = r.tenant_id AND c.id = r.call_id
       AND c.started_at = r.call_started_at
  LEFT JOIN customers cu ON cu.tenant_id = c.tenant_id AND cu.id = c.customer_id
"""
)


def _ids(location_ids: Collection[UUID] | None) -> list[UUID] | None:
    return None if location_ids is None else list(location_ids)


def _call(row: tuple[Any, ...]) -> CallRecord:
    return CallRecord(
        id=row[0],
        location_id=row[1],
        started_at=row[2],
        ended_at=row[3],
        caller=row[4],
        outcome=_OUTCOMES.get(row[5], row[5]),
        transfer_summary=row[6],
        # No milestone stores recordings yet, so the console offers none.
        has_recording=False,
    )


def _request(row: tuple[Any, ...]) -> RequestRecord:
    return RequestRecord(
        id=row[0],
        location_id=row[1],
        call_id=row[2],
        created_at=row[3],
        contact=row[4],
        topic=row[5],
        reason=row[6],
        status=row[7],
        reconciliation=row[8],
    )


class PgPorts:
    def list_calls(
        self,
        conn: psycopg.Connection,
        *,
        location_ids: Collection[UUID] | None,
        limit: int,
        before: datetime | None,
    ) -> Sequence[CallRecord]:
        ids = _ids(location_ids)
        query: LiteralString = (
            "SELECT " + _CALL_COLUMNS + " " + _CALL_FROM + " "
            "WHERE (%s::uuid[] IS NULL OR c.location_id = ANY(%s::uuid[])) "
            "AND (%s::timestamptz IS NULL OR c.started_at < %s) "
            "ORDER BY c.started_at DESC LIMIT %s"
        )
        rows = conn.execute(query, (ids, ids, before, before, limit)).fetchall()
        return [_call(row) for row in rows]

    def get_call(self, conn: psycopg.Connection, call_id: UUID) -> CallRecord | None:
        query: LiteralString = (
            "SELECT " + _CALL_DETAIL_COLUMNS + " " + _CALL_FROM + " WHERE c.id = %s LIMIT 1"
        )
        row = conn.execute(query, (call_id,)).fetchone()
        return None if row is None else _call(row)

    def get_transcript(
        self, conn: psycopg.Connection, call_id: UUID
    ) -> Sequence[TranscriptTurn] | None:
        row = conn.execute(
            "SELECT transcript FROM calls WHERE id = %s LIMIT 1", (call_id,)
        ).fetchone()
        if row is None or row[0] is None:
            return None
        return [TranscriptTurn(str(t["role"]), str(t["text"])) for t in row[0]]

    def get_recording(self, conn: psycopg.Connection, call_id: UUID) -> Recording | None:
        return None

    def call_stats(
        self,
        conn: psycopg.Connection,
        *,
        start: datetime,
        end: datetime,
        location_ids: Collection[UUID] | None,
    ) -> CallStats:
        ids = _ids(location_ids)
        calls = conn.execute(
            "SELECT count(*), count(*) FILTER (WHERE status = 'transferred') FROM calls "
            "WHERE started_at >= %s AND started_at < %s "
            "AND (%s::uuid[] IS NULL OR location_id = ANY(%s::uuid[]))",
            (start, end, ids, ids),
        ).fetchone()
        query: LiteralString = (
            "SELECT count(*) FROM (" + _REQUESTS + ") q "
            "WHERE created_at >= %s AND created_at < %s "
            "AND (%s::uuid[] IS NULL OR location_id = ANY(%s::uuid[]))"
        )
        requests = conn.execute(query, (start, end, ids, ids)).fetchone()
        assert calls is not None and requests is not None
        return CallStats(calls[0], calls[1], requests[0])

    def last_call_at(self, conn: psycopg.Connection, location_id: UUID) -> datetime | None:
        row = conn.execute(
            "SELECT max(started_at) FROM calls WHERE location_id = %s", (location_id,)
        ).fetchone()
        return None if row is None else cast("datetime | None", row[0])

    def list_requests(
        self,
        conn: psycopg.Connection,
        *,
        location_ids: Collection[UUID] | None,
        status: str | None,
        limit: int,
    ) -> Sequence[RequestRecord]:
        ids = _ids(location_ids)
        query: LiteralString = (
            "SELECT * FROM (" + _REQUESTS + ") q "
            "WHERE (%s::uuid[] IS NULL OR location_id = ANY(%s::uuid[])) "
            "AND (%s::text IS NULL OR status = %s) "
            "ORDER BY created_at DESC LIMIT %s"
        )
        rows = conn.execute(query, (ids, ids, status, status, limit)).fetchall()
        return [_request(row) for row in rows]

    def get_request(self, conn: psycopg.Connection, request_id: UUID) -> RequestRecord | None:
        query: LiteralString = "SELECT * FROM (" + _REQUESTS + ") q WHERE id = %s LIMIT 1"
        row = conn.execute(query, (request_id,)).fetchone()
        return None if row is None else _request(row)

    def book_manually(
        self,
        conn: psycopg.Connection,
        *,
        request_id: UUID,
        allowed_reconciliation: Collection[str],
    ) -> ManualBooking:
        allowed = list(allowed_reconciliation)
        update: LiteralString = (
            "UPDATE booking_requests br SET status = 'closed', outcome = 'booked_manually', "
            "closed_at = now() WHERE br.id = %s AND br.status = 'open' AND ("
            + _RECONCILIATION
            + ") = ANY(%s)"
        )
        if conn.execute(update, (request_id, allowed)).rowcount == 1:
            return ManualBooking.DONE
        found = conn.execute(
            "SELECT 1 FROM booking_requests WHERE id = %s", (request_id,)
        ).fetchone()
        if found is not None:
            return ManualBooking.BLOCKED
        if "none" in allowed:
            done = conn.execute(
                "UPDATE requests SET status = 'done' WHERE id = %s AND status = 'open'",
                (request_id,),
            )
            if done.rowcount == 1:
                return ManualBooking.DONE
        found = conn.execute("SELECT 1 FROM requests WHERE id = %s", (request_id,)).fetchone()
        return ManualBooking.NOT_FOUND if found is None else ManualBooking.BLOCKED

    def get_transfer_target(self, conn: psycopg.Connection, location_id: UUID) -> str | None:
        row = conn.execute(
            "SELECT transfer_target FROM voice_settings WHERE location_id = %s", (location_id,)
        ).fetchone()
        return None if row is None else str(row[0])

    def set_transfer_target(
        self, conn: psycopg.Connection, location_id: UUID, e164: str
    ) -> TransferTargetUpdate:
        row = conn.execute(
            "SELECT forwarded_number FROM voice_settings WHERE location_id = %s FOR UPDATE",
            (location_id,),
        ).fetchone()
        if row is None:
            return TransferTargetUpdate.NOT_PROVISIONED
        if row[0] == e164:
            return TransferTargetUpdate.SAME_AS_FORWARDED
        conn.execute(
            "UPDATE voice_settings SET transfer_target = %s, updated_at = now() "
            "WHERE location_id = %s",
            (e164, location_id),
        )
        return TransferTargetUpdate.SAVED

    def _active_pack(
        self, conn: psycopg.Connection
    ) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
        row = conn.execute(
            "SELECT c.pack_id, c.settings, v.manifest FROM tenant_pack_config c "
            "JOIN pack_versions v ON v.pack_id = c.pack_id AND v.version = c.active_version "
            "ORDER BY c.pack_id LIMIT 1"
        ).fetchone()
        return None if row is None else (row[0], row[1], row[2])

    def pack_fields(self, conn: psycopg.Connection, location_id: UUID) -> Sequence[PackField]:
        """Text fields only: the settings form has no typed inputs for the other kinds."""
        pack = self._active_pack(conn)
        if pack is None:
            return []
        _, settings, manifest = pack
        return [
            PackField(key, key, str(settings.get(key, "")))
            for key, spec in parse_manifest(manifest).customizable.items()
            if spec.type == "string"
        ]

    def set_pack_fields(
        self, conn: psycopg.Connection, location_id: UUID, values: Mapping[str, str]
    ) -> None:
        pack = self._active_pack(conn)
        if pack is None:
            return
        pack_id, settings, _ = pack
        row = conn.execute("SELECT current_tenant()").fetchone()
        assert row is not None
        update_settings(conn, row[0], pack_id, {**settings, **values})
