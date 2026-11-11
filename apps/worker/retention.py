"""Deletion targets of the daily retention sweep, in dependency order.

``guardrail_hits`` holds rule ids and call ids only (migration 0011), and ``usage_minutes``
holds billing figures: neither is personal data, so neither is a target. ``consents`` is the
proof of the right to call and is kept on purpose.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

import psycopg

from core.jobs.retention import RetentionTarget
from core.qa.store import delete_expired_results


def erase_call_personal_data(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """Blank transcripts, summaries and the customer link. The call row stays for billing."""
    rows = conn.execute(
        "UPDATE calls SET transcript = NULL, transfer_summary = NULL, customer_id = NULL "
        "WHERE started_at < %s AND (transcript IS NOT NULL OR transfer_summary IS NOT NULL "
        "OR customer_id IS NOT NULL) RETURNING id",
        (cutoff,),
    ).fetchall()
    return [row[0] for row in rows]


def delete_inactive_customers(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """A customer stays while any call within retention still refers to them."""
    conn.execute(
        "DELETE FROM customers cu WHERE cu.created_at < %s AND NOT EXISTS "
        "(SELECT 1 FROM calls c WHERE c.tenant_id = cu.tenant_id AND c.customer_id = cu.id)",
        (cutoff,),
    )
    return []


def delete_booking_requests(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    rows = conn.execute(
        "DELETE FROM booking_requests WHERE created_at < %s RETURNING call_id", (cutoff,)
    ).fetchall()
    return [row[0] for row in rows]


def delete_bookings(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """Runs after the requests: one still open within retention keeps its booking."""
    rows = conn.execute(
        "DELETE FROM bookings b WHERE b.created_at < %s AND NOT EXISTS "
        "(SELECT 1 FROM booking_requests r "
        "WHERE r.tenant_id = b.tenant_id AND r.booking_id = b.id) RETURNING b.call_id",
        (cutoff,),
    ).fetchall()
    return [row[0] for row in rows]


def delete_work_requests(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """Intakes and orders carry a contact and a topic, unlike a callback marker."""
    rows = conn.execute(
        "DELETE FROM requests WHERE created_at < %s AND kind <> 'callback' RETURNING call_id",
        (cutoff,),
    ).fetchall()
    return [row[0] for row in rows if row[0] is not None]


def delete_old_appointments(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """A mirror of the client's system, so it has no call to journal against."""
    conn.execute("DELETE FROM appointments_cache WHERE starts_at < %s", (cutoff,))
    return []


def erase_webhook_payloads(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """The event row stays so a late redelivery is still deduplicated; its body goes."""
    conn.execute(
        "UPDATE webhook_inbox SET payload = '{}'::jsonb "
        "WHERE received_at < %s AND payload <> '{}'::jsonb",
        (cutoff,),
    )
    return []


def delete_dial_attempts(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """An attempt holds the dialed number, and the phone column cannot be blanked."""
    conn.execute("DELETE FROM dial_attempts WHERE started_at < %s", (cutoff,))
    return []


def delete_campaign_contacts(conn: psycopg.Connection, cutoff: datetime) -> list[UUID]:
    """Runs after the attempts: a contact with an attempt within retention stays."""
    conn.execute(
        "DELETE FROM campaign_contacts cc WHERE cc.created_at < %s AND NOT EXISTS "
        "(SELECT 1 FROM dial_attempts d "
        "WHERE d.tenant_id = cc.tenant_id AND d.campaign_contact_id = cc.id)",
        (cutoff,),
    )
    return []


TARGETS: Sequence[RetentionTarget] = (
    erase_call_personal_data,
    delete_inactive_customers,
    delete_booking_requests,
    delete_bookings,
    delete_work_requests,
    delete_old_appointments,
    delete_expired_results,
    erase_webhook_payloads,
    delete_dial_attempts,
    delete_campaign_contacts,
)
