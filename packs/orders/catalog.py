"""Client catalog and stock from a manual table upload: the only source of items and prices."""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, time
from decimal import Decimal
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.guardrail.facts import FactKind, FactSnapshot, ServiceFact
from core.guardrail.normalize import fold

_MINOR_UNITS = Decimal(100)


class CatalogRejected(ValueError):
    """The upload is refused as a whole. The message holds a row number, never row content."""


class CatalogRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    sku: str = Field(pattern=r"^[a-z0-9-]{1,40}$")
    name: str = Field(min_length=1)
    aliases: str | None = None
    price_minor: int | None = Field(default=None, ge=0)
    stock: int = Field(ge=0)
    stock_known: bool = True  # False: `stock` only allows ordering, it is not a fact to state.
    kind: Literal["item", "fee"] = "item"

    @property
    def price(self) -> Decimal | None:
        return None if self.price_minor is None else Decimal(self.price_minor) / _MINOR_UNITS

    @property
    def alias_list(self) -> tuple[str, ...]:
        if self.aliases is None:
            return ()
        return tuple(part.strip() for part in self.aliases.split("|") if part.strip())


def parse_catalog_csv(text: str) -> list[CatalogRow]:
    """Validate a whole upload, so a bad row rejects the file rather than half of it."""
    rows: list[CatalogRow] = []
    seen: set[str] = set()
    for number, record in enumerate(csv.DictReader(io.StringIO(text)), start=1):
        cleaned = {key: (value if value != "" else None) for key, value in record.items()}
        try:
            row = CatalogRow.model_validate(cleaned)
        except ValidationError as error:
            raise CatalogRejected(f"row {number}: invalid") from error
        if row.sku in seen:
            raise CatalogRejected(f"row {number}: duplicate sku")
        seen.add(row.sku)
        rows.append(row)
    if not rows:
        raise CatalogRejected("empty catalog")
    return rows


def _availability(row: CatalogRow, levels: Mapping[str, int]) -> bool | None:
    if row.kind == "fee":
        return True
    return None if not row.stock_known else levels.get(row.sku, 0) > 0


@dataclass(frozen=True)
class Catalog:
    rows: tuple[CatalogRow, ...]
    fetched_at: datetime
    address: str
    opening: tuple[time, time]
    own_phones: tuple[str, ...] = ()

    def by_sku(self, sku: str) -> CatalogRow | None:
        return next((row for row in self.rows if row.sku == sku), None)

    def fees(self) -> tuple[CatalogRow, ...]:
        return tuple(row for row in self.rows if row.kind == "fee")

    def find(self, query: str) -> CatalogRow | None:
        """Match a caller's words to a sellable row. No match means the item is absent."""
        wanted = fold(query).strip()
        if not wanted:
            return None
        for row in self.rows:
            names = (row.name, *row.alias_list)
            if row.kind == "item" and any(fold(name) in wanted for name in names):
                return row
        return None

    def stock_levels(self) -> dict[str, int]:
        return {row.sku: row.stock for row in self.rows if row.kind == "item"}

    def snapshot(
        self, remaining: Mapping[str, int] | None = None, extra: tuple[ServiceFact, ...] = ()
    ) -> FactSnapshot:
        """Facts for the guardrail. `remaining` overrides upload stock with what is left now."""
        levels = remaining if remaining is not None else self.stock_levels()
        services = tuple(
            ServiceFact(
                name=row.name,
                aliases=row.alias_list,
                price=row.price,
                available=_availability(row, levels),
            )
            for row in self.rows
        )
        return FactSnapshot(
            services=services + extra,
            address=self.address,
            opening=self.opening,
            own_phones=self.own_phones,
            fetched_at=dict.fromkeys(FactKind, self.fetched_at),
        )


class StockLedger(Protocol):
    """Reserves stock atomically and idempotently. Production needs a shared implementation."""

    def ensure(self, resource: str, capacity: int) -> None: ...

    def reserve(self, demand: Mapping[str, int], key: str) -> str | None: ...

    def release(self, key: str) -> None: ...

    def remaining(self) -> Mapping[str, int]: ...


class InMemoryStockLedger:
    """One process only: a fake for synthetic runs and the peak test."""

    def __init__(self, levels: Mapping[str, int]) -> None:
        self._levels = dict(levels)
        self._reservations: dict[str, dict[str, int]] = {}

    def ensure(self, resource: str, capacity: int) -> None:
        self._levels.setdefault(resource, capacity)

    def reserve(self, demand: Mapping[str, int], key: str) -> str | None:
        """All or nothing. Returns the first resource that is short, or None on success."""
        if key in self._reservations:
            return None
        for resource, quantity in demand.items():
            if self._levels.get(resource, 0) < quantity:
                return resource
        for resource, quantity in demand.items():
            self._levels[resource] -= quantity
        self._reservations[key] = dict(demand)
        return None

    def release(self, key: str) -> None:
        for resource, quantity in self._reservations.pop(key, {}).items():
            self._levels[resource] += quantity

    def remaining(self) -> Mapping[str, int]:
        return self._levels
