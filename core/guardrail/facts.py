"""Source of client facts for the guardrail (VR-2). The engine only reads a snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from enum import Enum
from typing import Protocol


class FactKind(Enum):
    PRICE = "price"
    ADDRESS = "address"
    SCHEDULE = "schedule"
    AVAILABILITY = "availability"


@dataclass(frozen=True)
class ServiceFact:
    name: str
    aliases: tuple[str, ...] = ()
    price: Decimal | None = None
    available: bool | None = None


@dataclass(frozen=True)
class ResourceFact:
    """A bookable person or room. A slot named with a resource must be that resource's slot."""

    name: str
    aliases: tuple[str, ...] = ()
    slots: tuple[datetime, ...] = ()


@dataclass(frozen=True)
class FactSnapshot:
    services: tuple[ServiceFact, ...] = ()
    address: str | None = None
    opening: tuple[time, time] | None = None
    slots: tuple[datetime, ...] | None = None
    own_phones: tuple[str, ...] = ()
    resources: tuple[ResourceFact, ...] = ()
    fetched_at: Mapping[FactKind, datetime] = field(default_factory=dict)


class FactSource(Protocol):
    def snapshot(self) -> FactSnapshot: ...


@dataclass(frozen=True)
class StaticFacts:
    """A fixed snapshot: for synthetic scenarios and tests."""

    value: FactSnapshot

    def snapshot(self) -> FactSnapshot:
        return self.value


def is_fresh(
    snapshot: FactSnapshot,
    kind: FactKind,
    max_age: Mapping[FactKind, timedelta],
    now: datetime | None = None,
) -> bool:
    """A kind with no timestamp or no declared threshold counts as stale."""
    fetched = snapshot.fetched_at.get(kind)
    limit = max_age.get(kind)
    if fetched is None or limit is None:
        return False
    return (now or datetime.now(UTC)) - fetched <= limit
