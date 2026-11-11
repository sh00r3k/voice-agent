"""The call store behind QA. Reads run in the tenant context of the job."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg

from core.guardrail.facts import FactSnapshot
from core.qa.schemas import CallForQA, Fact, Turn

_SPEAKERS = {"user": "customer", "assistant": "agent"}


def facts_from_snapshot(snapshot: FactSnapshot, timezone: ZoneInfo) -> list[Fact]:
    """The facts the guardrail held during the call, in the form QA compares claims against."""
    facts: list[Fact] = []
    for service in snapshot.services:
        if service.price is not None:
            facts.append(Fact(field="price", subject=service.name, value=f"{service.price} ₽"))
    if snapshot.address is not None:
        facts.append(Fact(field="address", value=snapshot.address))
    if snapshot.opening is not None:
        start, end = snapshot.opening
        facts.append(Fact(field="hours", value=f"с {start:%H:%M} до {end:%H:%M}"))
    # Times of day only: a claim names the time, and "slot" comparison goes number by number.
    times = {slot.astimezone(timezone).strftime("%H:%M") for slot in snapshot.slots or ()}
    facts.extend(Fact(field="slot", value=value) for value in sorted(times))
    return facts


def _turns(transcript: list[dict[str, Any]]) -> list[Turn]:
    known = [item for item in transcript if item.get("role") in _SPEAKERS and item.get("text")]
    return [
        Turn(index=index, speaker=_SPEAKERS[item["role"]], text=str(item["text"]))  # type: ignore[arg-type]
        for index, item in enumerate(known)
    ]


class PgCallSource:
    """Implements ``core.qa.job.CallSource`` over ``calls`` and ``bookings``."""

    def load(self, conn: psycopg.Connection, call_id: UUID) -> tuple[CallForQA, datetime] | None:
        row = conn.execute(
            "SELECT transcript, started_at, status, facts FROM calls WHERE id = %s "
            "ORDER BY started_at DESC LIMIT 1",
            (call_id,),
        ).fetchone()
        if row is None or not row[0]:
            return None
        turns = _turns(row[0])
        if not turns:
            return None
        confirmed = conn.execute(
            "SELECT EXISTS (SELECT 1 FROM bookings WHERE call_id = %s AND status = 'confirmed' "
            "AND operation IN ('create', 'reschedule'))",
            (call_id,),
        ).fetchone()
        return (
            CallForQA(
                call_id=call_id,
                turns=turns,
                facts=[Fact.model_validate(item) for item in row[3] or []],
                booking_confirmed=bool(confirmed and confirmed[0]),
                transferred=row[2] == "transferred",
            ),
            row[1],
        )
