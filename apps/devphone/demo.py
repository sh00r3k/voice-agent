"""The demo clinic's client system: services and a deterministic schedule. Synthetic only.

Every process (voice worker, jobs worker) builds the same data from the same day, so the cache
the jobs worker syncs and the writes the voice worker makes agree without a shared store.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from functools import cache
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

import psycopg

from core.integrations.fake import FakeAdapter
from core.integrations.jobs import AdapterFactory
from core.integrations.models import BookingAdapter, Service, Slot

PROVIDER = "fake"
LOCATION = "loc-1"
TIMEZONE = ZoneInfo("Europe/Moscow")
DAYS = 7
SERVICES = (
    Service(
        service_id="s-therapist",
        location_id=LOCATION,
        name="Приём терапевта",
        duration_minutes=30,
        price_minor=250000,
    ),
    Service(
        service_id="s-cardio",
        location_id=LOCATION,
        name="Приём кардиолога",
        duration_minutes=30,
        price_minor=350000,
    ),
    Service(
        service_id="s-us",
        location_id=LOCATION,
        name="УЗИ брюшной полости",
        duration_minutes=30,
        price_minor=280000,
    ),
)
# One resource per service, open 10:00-18:00, every other half hour taken.
_HOURS = (time(10, 0), time(18, 0))


def demo_slots(today: date) -> list[Slot]:
    slots: list[Slot] = []
    for offset in range(DAYS):
        day = today + timedelta(days=offset)
        if day.weekday() == 6:
            continue
        for service in SERVICES:
            moment = datetime.combine(day, _HOURS[0], tzinfo=TIMEZONE)
            end = datetime.combine(day, _HOURS[1], tzinfo=TIMEZONE)
            index = 0
            while moment < end:
                if (index + offset) % 2 == 0:
                    starts = moment.astimezone(UTC)
                    slots.append(
                        Slot(
                            slot_id=f"{service.service_id}-{starts:%Y%m%d%H%M}",
                            service_id=service.service_id,
                            location_id=LOCATION,
                            resource_id=f"r-{service.service_id}",
                            starts_at=starts,
                            ends_at=starts + timedelta(minutes=service.duration_minutes),
                        )
                    )
                moment += timedelta(minutes=30)
                index += 1
    return slots


@cache
def _adapter(today: date) -> FakeAdapter:
    fake = FakeAdapter()
    fake.services = list(SERVICES)
    fake.slots = demo_slots(today)
    return fake


def adapters(_env: Mapping[str, Any]) -> AdapterFactory:
    """BOOKING_ADAPTER_FACTORY=apps.devphone.demo:adapters on the local stand."""

    def factory(_conn: psycopg.Connection, _tenant: UUID, provider: str) -> BookingAdapter | None:
        if provider != PROVIDER:
            return None
        return _adapter(datetime.now(TIMEZONE).date())

    return factory
