"""The caller's local calling window. Pure, so boundaries and offset changes are testable."""

from __future__ import annotations

from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo


def is_open(now: datetime, timezone: str, start: time, end: time) -> bool:
    """True if ``now`` is in [start, end) on the wall clock of ``timezone``."""
    local = now.astimezone(ZoneInfo(timezone)).time()
    return start <= local < end


def next_open(now: datetime, timezone: str, start: time, end: time) -> datetime:
    """The next window opening strictly after a closed ``now``, in UTC."""
    zone = ZoneInfo(timezone)
    local = now.astimezone(zone)
    day = local.date() if local.time() < start else local.date() + timedelta(days=1)
    return datetime.combine(day, start, tzinfo=zone).astimezone(UTC)
