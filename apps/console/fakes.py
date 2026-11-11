"""In-memory ports for tests and the local demo. Synthetic data only.

Reads the tenant from the transaction setting, so it enforces the same tenant boundary that
row level security enforces on the real tables.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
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


def _tenant(conn: psycopg.Connection) -> UUID:
    row = conn.execute("SELECT current_tenant()").fetchone()
    assert row is not None and row[0] is not None
    tenant: UUID = row[0]
    return tenant


def _in(location_id: UUID, allowed: Collection[UUID] | None) -> bool:
    return allowed is None or location_id in allowed


@dataclass
class FakePorts:
    calls: dict[UUID, tuple[UUID, CallRecord]] = field(default_factory=dict)
    transcripts: dict[UUID, list[TranscriptTurn]] = field(default_factory=dict)
    recordings: dict[UUID, Recording] = field(default_factory=dict)
    requests: dict[UUID, tuple[UUID, RequestRecord]] = field(default_factory=dict)
    transfer_targets: dict[UUID, str] = field(default_factory=dict)
    packs: dict[UUID, list[PackField]] = field(default_factory=dict)

    def add_call(self, tenant_id: UUID, call: CallRecord) -> None:
        self.calls[call.id] = (tenant_id, call)

    def add_request(self, tenant_id: UUID, record: RequestRecord) -> None:
        self.requests[record.id] = (tenant_id, record)

    def _calls(self, conn: psycopg.Connection) -> list[CallRecord]:
        tenant = _tenant(conn)
        return [call for owner, call in self.calls.values() if owner == tenant]

    def _requests(self, conn: psycopg.Connection) -> list[RequestRecord]:
        tenant = _tenant(conn)
        return [record for owner, record in self.requests.values() if owner == tenant]

    def list_calls(
        self,
        conn: psycopg.Connection,
        *,
        location_ids: Collection[UUID] | None,
        limit: int,
        before: datetime | None,
    ) -> Sequence[CallRecord]:
        found = [
            call
            for call in self._calls(conn)
            if _in(call.location_id, location_ids) and (before is None or call.started_at < before)
        ]
        return sorted(found, key=lambda call: call.started_at, reverse=True)[:limit]

    def get_call(self, conn: psycopg.Connection, call_id: UUID) -> CallRecord | None:
        return next((call for call in self._calls(conn) if call.id == call_id), None)

    def get_transcript(
        self, conn: psycopg.Connection, call_id: UUID
    ) -> Sequence[TranscriptTurn] | None:
        return self.transcripts.get(call_id) if self.get_call(conn, call_id) else None

    def get_recording(self, conn: psycopg.Connection, call_id: UUID) -> Recording | None:
        return self.recordings.get(call_id) if self.get_call(conn, call_id) else None

    def call_stats(
        self,
        conn: psycopg.Connection,
        *,
        start: datetime,
        end: datetime,
        location_ids: Collection[UUID] | None,
    ) -> CallStats:
        calls = [
            call
            for call in self._calls(conn)
            if _in(call.location_id, location_ids) and start <= call.started_at < end
        ]
        requests = [
            record
            for record in self._requests(conn)
            if _in(record.location_id, location_ids) and start <= record.created_at < end
        ]
        return CallStats(
            len(calls), sum(c.outcome == "transferred" for c in calls), len(requests)
        )

    def last_call_at(self, conn: psycopg.Connection, location_id: UUID) -> datetime | None:
        times = [c.started_at for c in self._calls(conn) if c.location_id == location_id]
        return max(times, default=None)

    def list_requests(
        self,
        conn: psycopg.Connection,
        *,
        location_ids: Collection[UUID] | None,
        status: str | None,
        limit: int,
    ) -> Sequence[RequestRecord]:
        found = [
            record
            for record in self._requests(conn)
            if _in(record.location_id, location_ids) and status in (None, record.status)
        ]
        return sorted(found, key=lambda record: record.created_at, reverse=True)[:limit]

    def get_request(self, conn: psycopg.Connection, request_id: UUID) -> RequestRecord | None:
        return next((r for r in self._requests(conn) if r.id == request_id), None)

    def book_manually(
        self,
        conn: psycopg.Connection,
        *,
        request_id: UUID,
        allowed_reconciliation: Collection[str],
    ) -> ManualBooking:
        record = self.get_request(conn, request_id)
        if record is None:
            return ManualBooking.NOT_FOUND
        if record.status != "open" or record.reconciliation not in allowed_reconciliation:
            return ManualBooking.BLOCKED
        self.requests[request_id] = (_tenant(conn), replace(record, status="done"))
        return ManualBooking.DONE

    def get_transfer_target(self, conn: psycopg.Connection, location_id: UUID) -> str | None:
        return self.transfer_targets.get(location_id)

    def set_transfer_target(
        self, conn: psycopg.Connection, location_id: UUID, e164: str
    ) -> TransferTargetUpdate:
        self.transfer_targets[location_id] = e164
        return TransferTargetUpdate.SAVED

    def pack_fields(self, conn: psycopg.Connection, location_id: UUID) -> Sequence[PackField]:
        return self.packs.get(location_id, [])

    def set_pack_fields(
        self, conn: psycopg.Connection, location_id: UUID, values: Mapping[str, str]
    ) -> None:
        self.packs[location_id] = [
            replace(item, value=values.get(item.key, item.value))
            for item in self.packs.get(location_id, [])
        ]
