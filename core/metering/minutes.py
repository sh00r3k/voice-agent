"""Billable bot time: only the part of a call the bot handled counts (strategy, pricing)."""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg

BILLING_TZ = ZoneInfo("Europe/Moscow")
_PERIOD = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")


class InvalidPeriod(ValueError):
    """A billing period is not in the YYYY-MM format."""


@dataclass(frozen=True)
class LocationUsage:
    location_id: UUID
    calls: int
    bot_seconds: int

    @property
    def billed_minutes(self) -> int:
        return billed_minutes(self.bot_seconds)


def billable_seconds(
    started_at: datetime, ended_at: datetime, transferred_at: datetime | None
) -> int:
    """Whole seconds the bot handled: up to the transfer if there was one, else to the end."""
    for moment in (started_at, ended_at, transferred_at):
        if moment is not None and moment.tzinfo is None:
            raise ValueError("naive datetime")
    bot_end = ended_at if transferred_at is None else min(ended_at, transferred_at)
    return max(0, int((bot_end - started_at).total_seconds()))


def billed_minutes(seconds: int) -> int:
    """Round the monthly sum, not each call, so short calls are not billed a minute each."""
    return math.ceil(seconds / 60)


def period_bounds(period: str) -> tuple[datetime, datetime]:
    """Return the half-open [start, end) of a YYYY-MM month in the billing time zone."""
    match = _PERIOD.fullmatch(period)
    if match is None:
        raise InvalidPeriod(period)
    year, month = int(match[1]), int(match[2])
    next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
    return (
        datetime(year, month, 1, tzinfo=BILLING_TZ),
        datetime(next_year, next_month, 1, tzinfo=BILLING_TZ),
    )


def record_call_usage(
    conn: psycopg.Connection,
    *,
    tenant_id: UUID,
    location_id: UUID,
    call_id: UUID,
    started_at: datetime,
    ended_at: datetime,
    transferred_at: datetime | None,
) -> bool:
    """Store a finished call's bot time in the caller's tenant transaction.

    Redelivery of the same call keeps the first figure and returns False (AR-5).
    """
    seconds = billable_seconds(started_at, ended_at, transferred_at)
    cursor = conn.execute(
        "INSERT INTO usage_minutes (tenant_id, location_id, call_id, started_at, bot_seconds) "
        "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (tenant_id, call_id) DO NOTHING",
        (tenant_id, location_id, call_id, started_at, seconds),
    )
    return cursor.rowcount == 1


def usage_by_location(
    conn: psycopg.Connection,
    *,
    start: datetime,
    end: datetime,
    location_ids: Collection[UUID] | None,
) -> list[LocationUsage]:
    """Sum bot time per branch for [start, end). ``None`` means every branch of the tenant."""
    query = (
        "SELECT location_id, count(*), sum(bot_seconds) FROM usage_minutes "
        "WHERE started_at >= %s AND started_at < %s "
        "AND (%s::uuid[] IS NULL OR location_id = ANY(%s::uuid[])) "
        "GROUP BY location_id ORDER BY location_id"
    )
    ids = None if location_ids is None else list(location_ids)
    rows = conn.execute(query, (start, end, ids, ids)).fetchall()
    return [LocationUsage(row[0], int(row[1]), int(row[2])) for row in rows]
