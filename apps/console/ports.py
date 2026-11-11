"""Narrow interface to data owned by other milestones.

``calls`` and ``requests`` belong to M2, pack configuration to M3, the reconciliation status
to M4. The console depends only on this module. Every method runs on a connection already
inside ``tenant_transaction``, so row level security applies to it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol
from uuid import UUID

import psycopg


@dataclass(frozen=True)
class CallRecord:
    id: UUID
    location_id: UUID
    started_at: datetime
    ended_at: datetime | None
    caller: str
    outcome: str
    transfer_summary: str | None
    has_recording: bool


@dataclass(frozen=True)
class TranscriptTurn:
    speaker: str
    text: str


@dataclass(frozen=True)
class Recording:
    content: bytes
    media_type: str


@dataclass(frozen=True)
class RequestRecord:
    id: UUID
    location_id: UUID
    call_id: UUID | None
    created_at: datetime
    contact: str
    topic: str
    reason: str
    status: str
    reconciliation: str


@dataclass(frozen=True)
class PackField:
    key: str
    label: str
    value: str


@dataclass(frozen=True)
class CallStats:
    total: int
    transferred: int
    requests_created: int


class ManualBooking(StrEnum):
    DONE = "done"
    NOT_FOUND = "not_found"
    BLOCKED = "blocked"


class TransferTargetUpdate(StrEnum):
    SAVED = "saved"
    SAME_AS_FORWARDED = "same_as_forwarded"
    NOT_PROVISIONED = "not_provisioned"


class ConsolePorts(Protocol):
    def list_calls(
        self,
        conn: psycopg.Connection,
        *,
        location_ids: Collection[UUID] | None,
        limit: int,
        before: datetime | None,
    ) -> Sequence[CallRecord]: ...

    def get_call(self, conn: psycopg.Connection, call_id: UUID) -> CallRecord | None: ...

    def get_transcript(
        self, conn: psycopg.Connection, call_id: UUID
    ) -> Sequence[TranscriptTurn] | None: ...

    def get_recording(self, conn: psycopg.Connection, call_id: UUID) -> Recording | None: ...

    def call_stats(
        self,
        conn: psycopg.Connection,
        *,
        start: datetime,
        end: datetime,
        location_ids: Collection[UUID] | None,
    ) -> CallStats: ...

    def last_call_at(self, conn: psycopg.Connection, location_id: UUID) -> datetime | None: ...

    def list_requests(
        self,
        conn: psycopg.Connection,
        *,
        location_ids: Collection[UUID] | None,
        status: str | None,
        limit: int,
    ) -> Sequence[RequestRecord]: ...

    def get_request(self, conn: psycopg.Connection, request_id: UUID) -> RequestRecord | None: ...

    def book_manually(
        self,
        conn: psycopg.Connection,
        *,
        request_id: UUID,
        allowed_reconciliation: Collection[str],
    ) -> ManualBooking:
        """Close an open request as booked by hand.

        Checking that it is open with an allowed reconciliation status and updating it MUST
        be one atomic statement, because reconciliation can change between a read and a write.
        """
        ...

    def get_transfer_target(self, conn: psycopg.Connection, location_id: UUID) -> str | None: ...

    def set_transfer_target(
        self, conn: psycopg.Connection, location_id: UUID, e164: str
    ) -> TransferTargetUpdate: ...

    def pack_fields(self, conn: psycopg.Connection, location_id: UUID) -> Sequence[PackField]: ...

    def set_pack_fields(
        self, conn: psycopg.Connection, location_id: UUID, values: Mapping[str, str]
    ) -> None: ...
