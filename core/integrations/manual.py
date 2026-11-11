"""Manual data source for businesses without an API: a table upload fills the same caches."""

from __future__ import annotations

import csv
import hashlib
import io
from datetime import datetime
from uuid import UUID

import psycopg
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from core.db.tenant import tenant_transaction
from core.integrations.cache import replace_catalog, replace_slots
from core.integrations.models import Service, Slot

MANUAL_PROVIDER = "manual"


class ManualRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service_id: str = Field(min_length=1)
    service_name: str = Field(min_length=1)
    location_id: str = Field(min_length=1)
    resource_id: str = Field(min_length=1)
    starts_at: AwareDatetime
    ends_at: AwareDatetime
    price_minor: int | None = Field(default=None, ge=0)


def parse_manual_csv(text: str) -> list[ManualRow]:
    """Validate a whole upload, so a bad row rejects the file rather than half of it."""
    rows: list[ManualRow] = []
    for record in csv.DictReader(io.StringIO(text)):
        cleaned = {key: (value if value != "" else None) for key, value in record.items()}
        rows.append(ManualRow.model_validate(cleaned))
    return rows


def _slot(row: ManualRow) -> Slot:
    identity = f"{row.service_id}|{row.location_id}|{row.resource_id}|{row.starts_at.isoformat()}"
    return Slot(
        slot_id=hashlib.sha256(identity.encode()).hexdigest()[:32],
        service_id=row.service_id,
        location_id=row.location_id,
        resource_id=row.resource_id,
        starts_at=row.starts_at,
        ends_at=row.ends_at,
    )


def apply_manual_schedule(
    conn: psycopg.Connection, tenant_id: UUID, rows: list[ManualRow], now: datetime
) -> None:
    services = {
        (r.service_id, r.location_id): Service(
            service_id=r.service_id,
            location_id=r.location_id,
            name=r.service_name,
            duration_minutes=max(1, int((r.ends_at - r.starts_at).total_seconds() // 60)),
            price_minor=r.price_minor,
        )
        for r in rows
    }
    with tenant_transaction(conn, tenant_id):
        replace_catalog(conn, tenant_id, MANUAL_PROVIDER, list(services.values()), now)
        replace_slots(conn, tenant_id, MANUAL_PROVIDER, [_slot(r) for r in rows], now)
