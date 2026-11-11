"""Consent journal and suppression list. Every write serializes with the dial gate."""

from __future__ import annotations

from uuid import UUID

import psycopg
from pydantic import ValidationError

from core.db.tenant import tenant_transaction
from core.outbound.models import ConsentRecord, OutboundRejected, SuppressionReason
from core.outbound.telephony import OutboundTelephony
from core.providers.base import ProviderError

_LOCK_NAMESPACE = 7204


def lock_phone(conn: psycopg.Connection, tenant_id: UUID, phone: str) -> None:
    """Held to commit: a revocation either precedes the dial gate or follows the dial."""
    conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended(%s, %s))",
        (f"{tenant_id}:{phone}", _LOCK_NAMESPACE),
    )


def parse_consent(raw: dict[str, object]) -> ConsentRecord:
    """Validate an external consent payload. The error is free of the payload's values."""
    try:
        return ConsentRecord.model_validate(raw)
    except ValidationError:
        raise OutboundRejected("outbound.bad_consent") from None


def record_consent(conn: psycopg.Connection, tenant_id: UUID, record: ConsentRecord) -> UUID:
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            """
            INSERT INTO consents (tenant_id, phone, caller_name, purposes, form, evidence_ref,
                                  source_call_id, granted_at, expires_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                tenant_id, record.phone, record.caller_name,
                sorted(kind.value for kind in record.purposes), record.form.value,
                record.evidence_ref, record.source_call_id, record.granted_at, record.expires_at,
            ),
        ).fetchone()
    assert row is not None
    return UUID(str(row[0]))


def revoke_consent(conn: psycopg.Connection, tenant_id: UUID, consent_id: UUID) -> None:
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            "SELECT phone FROM consents WHERE id = %s AND tenant_id = %s", (consent_id, tenant_id)
        ).fetchone()
        if row is None:
            raise OutboundRejected("outbound.consent_not_found")
        lock_phone(conn, tenant_id, str(row[0]))
        conn.execute(
            "UPDATE consents SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL",
            (consent_id,),
        )


def record_opt_out(
    conn: psycopg.Connection,
    tenant_id: UUID,
    phone: str,
    reason: SuppressionReason = SuppressionReason.OPT_OUT,
) -> None:
    """Suppress the number, revoke its consents and cancel its pending contacts, atomically."""
    with tenant_transaction(conn, tenant_id):
        lock_phone(conn, tenant_id, phone)
        conn.execute(
            "INSERT INTO suppression (tenant_id, phone, reason) VALUES (%s, %s, %s) "
            "ON CONFLICT (tenant_id, phone) DO NOTHING",
            (tenant_id, phone, reason.value),
        )
        conn.execute(
            "UPDATE consents SET revoked_at = now() "
            "WHERE tenant_id = %s AND phone = %s AND revoked_at IS NULL",
            (tenant_id, phone),
        )
        conn.execute(
            "UPDATE campaign_contacts SET status = 'cancelled', closed_reason = %s "
            "WHERE tenant_id = %s AND phone = %s AND status = 'pending'",
            ("suppressed", tenant_id, phone),
        )


async def opt_out_during_call(
    conn: psycopg.Connection,
    telephony: OutboundTelephony,
    tenant_id: UUID,
    attempt_id: UUID,
    call_id: str,
) -> None:
    """The subscriber said stop: write the refusal first, then end the call.

    The call ends even if the write fails, and the failure still propagates: a person who
    refused must not stay on the line, and nobody may believe the refusal was stored. A failed
    hangup does not undo a stored refusal: the attempt is closed, then the failure propagates.
    """
    hangup_failure: ProviderError | None = None
    try:
        with tenant_transaction(conn, tenant_id):
            row = conn.execute(
                "SELECT phone FROM dial_attempts WHERE id = %s AND tenant_id = %s",
                (attempt_id, tenant_id),
            ).fetchone()
        if row is None:
            raise OutboundRejected("outbound.attempt_not_found")
        record_opt_out(conn, tenant_id, str(row[0]))
    finally:
        try:
            await telephony.hangup(call_id)
        except ProviderError as error:
            hangup_failure = error
    with tenant_transaction(conn, tenant_id):
        conn.execute(
            "UPDATE dial_attempts SET ended_at = now() WHERE id = %s AND ended_at IS NULL",
            (attempt_id,),
        )
    if hangup_failure is not None:
        raise hangup_failure
