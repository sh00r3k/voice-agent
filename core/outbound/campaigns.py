"""Creating campaigns of the closed set of kinds and loading contacts from source records."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psycopg
from pydantic import ValidationError

from core.db.tenant import tenant_transaction
from core.jobs import queue
from core.ops.legal_gates import REGISTRY_PATH, Action, load_registry
from core.outbound.models import (
    AppointmentSource,
    CampaignSpec,
    ContactSource,
    OutboundRejected,
    RequestSource,
)

TICK_KIND = "outbound.tick"

# Raises if outbound calling is not allowed for the tenant. Called inside its transaction.
LaunchGate = Callable[[psycopg.Connection, UUID], None]


class LaunchBlocked(RuntimeError):
    """The tenant has no pack, so no registry entry can allow its launch."""


def registry_launch_gate(path: Path = REGISTRY_PATH) -> LaunchGate:
    """The production gate: every open blocker of the tenant's packs refuses the launch."""

    def gate(conn: psycopg.Connection, tenant_id: UUID) -> None:
        packs = conn.execute(
            "SELECT pack_id FROM tenant_pack_config WHERE tenant_id = %s", (tenant_id,)
        ).fetchall()
        if not packs:
            raise LaunchBlocked("outbound.no_pack")
        registry = load_registry(path)
        for row in packs:
            registry.require_allowed(Action.OUTBOUND_LAUNCH, str(row[0]))

    return gate


def parse_campaign(raw: Mapping[str, object]) -> CampaignSpec:
    """Validate a request. Any kind outside the closed set is refused here."""
    try:
        return CampaignSpec.model_validate(dict(raw))
    except ValidationError:
        raise OutboundRejected("outbound.bad_campaign") from None


def create_campaign(conn: psycopg.Connection, tenant_id: UUID, spec: CampaignSpec) -> UUID:
    """Create a draft in the location's time zone, which a contact's number cannot override."""
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            "SELECT timezone FROM voice_settings WHERE location_id = %s AND tenant_id = %s",
            (spec.location_id, tenant_id),
        ).fetchone()
        if row is None:
            raise OutboundRejected("outbound.no_location_settings")
        timezone = str(row[0])
        try:
            ZoneInfo(timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise OutboundRejected("outbound.bad_timezone") from None
        created = conn.execute(
            """
            INSERT INTO campaigns (tenant_id, location_id, kind, caller_name, timezone,
                                   window_start, window_end, max_attempts, retry_minutes,
                                   max_concurrent, daily_phone_limit)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                tenant_id, spec.location_id, spec.kind.value, spec.caller_name, timezone,
                spec.window_start, spec.window_end, spec.max_attempts, spec.retry_minutes,
                spec.max_concurrent, spec.daily_phone_limit,
            ),
        ).fetchone()
    assert created is not None
    return UUID(str(created[0]))


def load_contacts(
    conn: psycopg.Connection,
    tenant_id: UUID,
    campaign_id: UUID,
    sources: Sequence[ContactSource],
) -> int:
    """Add contacts by reference to their source. One invalid source rejects the whole load.

    The signature takes no phone numbers: the number comes from the source, in the database.
    """
    added = 0
    try:
        with tenant_transaction(conn, tenant_id):
            for source in sources:
                provider, external_id, request_id = (
                    (source.provider, source.external_id, None)
                    if isinstance(source, AppointmentSource)
                    else (None, None, _request_id(source))
                )
                cursor = conn.execute(
                    """
                    INSERT INTO campaign_contacts (tenant_id, campaign_id, appointment_provider,
                                                   appointment_external_id, request_id)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    (tenant_id, campaign_id, provider, external_id, request_id),
                )
                added += cursor.rowcount
    except psycopg.errors.CheckViolation:
        raise OutboundRejected("outbound.source_invalid") from None
    except psycopg.errors.NotNullViolation:
        raise OutboundRejected("outbound.source_invalid") from None
    return added


def _request_id(source: RequestSource) -> UUID:
    return source.request_id


def start_campaign(
    conn: psycopg.Connection,
    tenant_id: UUID,
    campaign_id: UUID,
    gate: LaunchGate,
    *,
    now: datetime | None = None,
) -> None:
    """Activate a campaign, or raise while legal blockers stay open. Starts its tick chain."""
    moment = now or datetime.now(UTC)
    with tenant_transaction(conn, tenant_id):
        gate(conn, tenant_id)
        cursor = conn.execute(
            "UPDATE campaigns SET status = 'active' WHERE id = %s AND status <> 'active'",
            (campaign_id,),
        )
        if cursor.rowcount:
            queue.enqueue(
                conn, tenant_id, TICK_KIND, {"campaign_id": str(campaign_id)},
                run_at=moment, dedupe_key=f"tick:{campaign_id}:start",
            )


def stop_campaign(conn: psycopg.Connection, tenant_id: UUID, campaign_id: UUID) -> None:
    """One action stops the campaign: the dial gate re-reads the status under a row lock."""
    with tenant_transaction(conn, tenant_id):
        conn.execute("UPDATE campaigns SET status = 'stopped' WHERE id = %s", (campaign_id,))
