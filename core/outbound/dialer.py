"""The dialer. Every check runs in the transaction that opens the attempt (VR-5).

A dial is an external effect, so the attempt row is committed before the call and the outcome
after it, each on its own connection. The queue's transaction only marks the job done, and a
job delivered again finds the row and asks telephony instead of dialing (AR-5).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfoNotFoundError

import psycopg

from core.db.tenant import tenant_transaction
from core.jobs import queue
from core.jobs.queue import Job
from core.jobs.worker import Handler, PermanentJobError
from core.ops.legal_gates import ActionBlocked, LegalGatesUnavailable
from core.outbound import window
from core.outbound.campaigns import TICK_KIND, LaunchBlocked, LaunchGate, registry_launch_gate
from core.outbound.consent import lock_phone
from core.outbound.models import DialOutcome, DialResult
from core.outbound.telephony import OutboundTelephony
from core.providers.base import ProviderError
from core.providers.media import AttemptClaims, issue_attempt_token

logger = logging.getLogger(__name__)

DIAL_KIND = "outbound.dial"
# Covers ringing and a slow answer. The clock is real time: the API checks it in real time.
ATTEMPT_TOKEN_TTL_SECONDS = 300
Clock = Callable[[], datetime]
Decision = Literal[
    "dial", "stale", "campaign_inactive", "cancelled", "outside_window", "limited", "no_caller_id"
]


@dataclass(frozen=True)
class DialerSettings:
    dial_timeout: float = 30.0
    tick_interval: timedelta = timedelta(minutes=1)
    # Below this age, a missing provider record may still be an in-flight first dial.
    reconcile_grace: timedelta = timedelta(minutes=2)
    # A call whose end was never reported stops holding its number after this.
    max_call_length: timedelta = timedelta(hours=1)


DEFAULT_SETTINGS = DialerSettings()


class AttemptUnresolved(RuntimeError):
    """The attempt's outcome is not known yet. The job retries and reconciles, never redials."""


class LaunchGateUnavailable(RuntimeError):
    """The legal registry could not be read. Nothing dials; the job retries when it can."""


@dataclass(frozen=True)
class _Started:
    attempt_id: UUID
    phone: str
    caller_id: str
    key: str
    location_id: UUID


def attempt_key(contact_id: UUID, attempt: int) -> str:
    return f"{contact_id}:{attempt}"


# Runs under the campaign and phone locks, so it sees every revocation committed before them.
_GATE = """
SELECT cc.status, cc.attempts, cc.phone, c.status, c.timezone, c.window_start, c.window_end,
       c.location_id, c.max_concurrent, c.daily_phone_limit, c.id,
       EXISTS (SELECT FROM suppression s
               WHERE s.tenant_id = cc.tenant_id AND s.phone = cc.phone) AS suppressed,
       EXISTS (SELECT FROM consents x
               WHERE x.tenant_id = cc.tenant_id AND x.phone = cc.phone
                 AND x.revoked_at IS NULL AND x.granted_at <= %(now)s
                 AND (x.expires_at IS NULL OR x.expires_at > %(now)s)
                 AND c.kind = ANY (x.purposes)
                 AND lower(btrim(x.caller_name)) = lower(btrim(c.caller_name))) AS consented,
       CASE WHEN cc.request_id IS NOT NULL
         THEN EXISTS (SELECT FROM requests r
                      WHERE r.tenant_id = cc.tenant_id AND r.id = cc.request_id
                        AND r.status = 'open')
         ELSE EXISTS (SELECT FROM appointments_cache a
                      WHERE a.tenant_id = cc.tenant_id AND a.provider = cc.appointment_provider
                        AND a.external_id = cc.appointment_external_id
                        AND a.status = 'active' AND a.starts_at > %(now)s)
       END AS source_valid,
       EXISTS (SELECT FROM dial_attempts d
               WHERE d.tenant_id = cc.tenant_id AND d.phone = cc.phone
                 AND d.ended_at IS NULL) AS phone_busy,
       (SELECT count(*) FROM dial_attempts d
        WHERE d.tenant_id = cc.tenant_id AND d.campaign_id = c.id
          AND d.ended_at IS NULL) AS live_in_campaign,
       (SELECT count(*) FROM dial_attempts d
        WHERE d.tenant_id = cc.tenant_id AND d.phone = cc.phone
          AND d.status <> 'not_placed'
          AND d.started_at > %(now)s - interval '24 hours') AS dials_today
FROM campaign_contacts cc
JOIN campaigns c ON c.tenant_id = cc.tenant_id AND c.id = cc.campaign_id
WHERE cc.id = %(contact)s AND cc.tenant_id = %(tenant)s
FOR UPDATE OF cc
"""


def _close(conn: psycopg.Connection, contact_id: UUID, reason: str) -> None:
    conn.execute(
        "UPDATE campaign_contacts SET status = 'cancelled', closed_reason = %s WHERE id = %s",
        (reason, contact_id),
    )


def begin_attempt(
    conn: psycopg.Connection,
    tenant_id: UUID,
    contact_id: UUID,
    attempt: int,
    now: datetime,
    gate: LaunchGate,
) -> tuple[Decision, _Started | None]:
    """Decide on one contact and, if allowed, commit the attempt that permits the dial."""
    with tenant_transaction(conn, tenant_id):
        head = conn.execute(
            "SELECT phone, campaign_id FROM campaign_contacts WHERE id = %s AND tenant_id = %s",
            (contact_id, tenant_id),
        ).fetchone()
        if head is None:
            return "stale", None
        # Lock order everywhere: campaign, then phone, then contact rows.
        conn.execute("SELECT 1 FROM campaigns WHERE id = %s FOR UPDATE", (head[1],))
        lock_phone(conn, tenant_id, str(head[0]))
        row = conn.execute(
            _GATE, {"now": now, "contact": contact_id, "tenant": tenant_id}
        ).fetchone()
        assert row is not None
        (
            contact_status, attempts, phone, campaign_status, timezone, start, end, location_id,
            max_concurrent, daily_limit, campaign_id, suppressed, consented, source_valid,
            phone_busy, live_in_campaign, dials_today,
        ) = row

        if contact_status != "pending" or attempts + 1 != attempt:
            return "stale", None
        if campaign_status != "active":
            return "campaign_inactive", None
        gate(conn, tenant_id)
        if suppressed:
            _close(conn, contact_id, "suppressed")
            return "cancelled", None
        if not consented:
            _close(conn, contact_id, "no_consent")
            return "cancelled", None
        if not source_valid:
            _close(conn, contact_id, "source_gone")
            return "cancelled", None
        if not window.is_open(now, timezone, start, end):
            conn.execute(
                "UPDATE campaign_contacts SET next_attempt_at = %s WHERE id = %s",
                (window.next_open(now, timezone, start, end), contact_id),
            )
            return "outside_window", None
        if phone_busy or live_in_campaign >= max_concurrent or dials_today >= daily_limit:
            return "limited", None

        own = conn.execute(
            "SELECT e164 FROM phone_numbers WHERE tenant_id = %s AND location_id = %s AND active "
            "ORDER BY e164 LIMIT 1",
            (tenant_id, location_id),
        ).fetchone()
        if own is None:
            return "no_caller_id", None

        created = conn.execute(
            """
            INSERT INTO dial_attempts (tenant_id, campaign_id, campaign_contact_id, attempt,
                                       phone, started_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (tenant_id, campaign_id, contact_id, attempt, phone, now),
        ).fetchone()
        assert created is not None
        conn.execute(
            "UPDATE campaign_contacts SET status = 'in_progress', attempts = %s WHERE id = %s",
            (attempt, contact_id),
        )
    return "dial", _Started(
        UUID(str(created[0])), str(phone), str(own[0]), attempt_key(contact_id, attempt),
        UUID(str(location_id)),
    )


def _settle(
    conn: psycopg.Connection,
    tenant_id: UUID,
    contact_id: UUID,
    attempt_id: UUID,
    status: str,
    provider_call_id: str | None,
    now: datetime,
) -> None:
    """Store an attempt's outcome. An answered call keeps its number until the call ends."""
    live = status == DialOutcome.ANSWERED.value
    with tenant_transaction(conn, tenant_id):
        conn.execute(
            "UPDATE dial_attempts SET status = %s, provider_call_id = %s, ended_at = %s "
            "WHERE id = %s AND status = 'started'",
            (status, provider_call_id, None if live else now, attempt_id),
        )
        if live:
            conn.execute(
                "UPDATE campaign_contacts SET status = 'done', closed_reason = 'answered' "
                "WHERE id = %s AND status = 'in_progress'",
                (contact_id,),
            )
            return
        conn.execute(
            """
            UPDATE campaign_contacts cc
            SET status = CASE WHEN cc.attempts >= c.max_attempts THEN 'exhausted'
                              ELSE 'pending' END,
                next_attempt_at = %s::timestamptz + make_interval(mins => c.retry_minutes)
            FROM campaigns c
            WHERE cc.id = %s AND cc.status = 'in_progress'
              AND c.tenant_id = cc.tenant_id AND c.id = cc.campaign_id
            """,
            (now, contact_id),
        )


async def _end_voicemail(telephony: OutboundTelephony, result: DialResult) -> None:
    """Hang up without playing anything: a message would be content with no dialogue."""
    if result.outcome is DialOutcome.VOICEMAIL:
        try:
            await telephony.hangup(result.provider_call_id)
        except ProviderError:
            logger.warning("outbound.hangup_failed", extra={"error_code": "outbound.hangup"})


def _reconcile(
    conn: psycopg.Connection,
    telephony: OutboundTelephony,
    tenant_id: UUID,
    contact_id: UUID,
    attempt: int,
    attempt_id: UUID,
    started_at: datetime,
    now: datetime,
    settings: DialerSettings,
) -> None:
    """Settle a begun attempt from the provider's record. This path cannot place a call."""
    try:
        result = asyncio.run(telephony.lookup(attempt_key(contact_id, attempt)))
    except ProviderError:
        raise AttemptUnresolved("outbound.lookup_failed") from None
    if result is None:
        if now - started_at < settings.reconcile_grace:
            raise AttemptUnresolved("outbound.reconcile_too_early")
        _settle(conn, tenant_id, contact_id, attempt_id, "not_placed", None, now)
        return
    asyncio.run(_end_voicemail(telephony, result))
    _settle(
        conn, tenant_id, contact_id, attempt_id, result.outcome.value, result.provider_call_id,
        now,
    )


def run_dial(
    conn: psycopg.Connection,
    telephony: OutboundTelephony,
    tenant_id: UUID,
    contact_id: UUID,
    attempt: int,
    now: datetime,
    gate: LaunchGate,
    settings: DialerSettings = DEFAULT_SETTINGS,
    *,
    token_secret: bytes,
) -> Decision | Literal["reconciled"]:
    """Run one attempt on ``conn``, an autocommit connection of its own."""
    with tenant_transaction(conn, tenant_id):
        existing = conn.execute(
            "SELECT id, status, started_at FROM dial_attempts "
            "WHERE campaign_contact_id = %s AND attempt = %s",
            (contact_id, attempt),
        ).fetchone()
    if existing is not None:
        if existing[1] == "started":
            _reconcile(
                conn, telephony, tenant_id, contact_id, attempt, UUID(str(existing[0])),
                existing[2], now, settings,
            )
        return "reconciled"

    decision, started = begin_attempt(conn, tenant_id, contact_id, attempt, now, gate)
    if started is None:
        return decision
    # The call's own proof of being this attempt: without it the call is not a service call.
    call_token = issue_attempt_token(
        token_secret,
        AttemptClaims(
            attempt_id=started.attempt_id,
            tenant_id=tenant_id,
            location_id=started.location_id,
            expires_at=time.time() + ATTEMPT_TOKEN_TTL_SECONDS,
        ),
    )
    try:
        result = asyncio.run(
            asyncio.wait_for(
                telephony.dial(
                    started.phone, started.caller_id, started.key, call_token=call_token
                ),
                settings.dial_timeout,
            )
        )
    except (ProviderError, TimeoutError):
        # The call may exist. Only the provider can say, so the row stays 'started'.
        raise AttemptUnresolved("outbound.dial_unknown") from None
    asyncio.run(_end_voicemail(telephony, result))
    _settle(
        conn, tenant_id, contact_id, started.attempt_id, result.outcome.value,
        result.provider_call_id, now,
    )
    return "dial"


def finish_call(
    conn: psycopg.Connection, tenant_id: UUID, attempt_id: UUID, now: datetime
) -> None:
    """The conversation ended: release the number for later calls."""
    with tenant_transaction(conn, tenant_id):
        conn.execute(
            "UPDATE dial_attempts SET ended_at = %s WHERE id = %s AND ended_at IS NULL",
            (now, attempt_id),
        )


def enqueue_due(
    conn: psycopg.Connection, tenant_id: UUID, campaign_id: UUID, now: datetime, limit: int
) -> int:
    """Queue due contacts and stuck attempts. Runs in the caller's tenant transaction."""
    rows = conn.execute(
        """
        SELECT cc.id, cc.attempts + 1 FROM campaign_contacts cc
        WHERE cc.tenant_id = %(tenant)s AND cc.campaign_id = %(campaign)s
          AND cc.status = 'pending' AND cc.next_attempt_at <= %(now)s
        ORDER BY cc.next_attempt_at
        LIMIT %(limit)s
        """,
        {"tenant": tenant_id, "campaign": campaign_id, "now": now, "limit": limit},
    ).fetchall()
    # A dead job can leave an attempt open; its number stays held until this resolves it.
    stuck = conn.execute(
        """
        SELECT d.campaign_contact_id, d.attempt FROM dial_attempts d
        WHERE d.tenant_id = %s AND d.campaign_id = %s AND d.status = 'started'
          AND d.started_at <= %s
        """,
        (tenant_id, campaign_id, now - DEFAULT_SETTINGS.reconcile_grace),
    ).fetchall()
    enqueued = 0
    for contact_id, attempt in [*rows, *stuck]:
        job = queue.enqueue(
            conn, tenant_id, DIAL_KIND,
            {"contact_id": str(contact_id), "attempt": int(attempt)},
            dedupe_key=f"dial:{contact_id}:{attempt}",
        )
        enqueued += job is not None
    return enqueued


def _tenant(job: Job) -> UUID:
    if job.tenant_id is None:
        raise PermanentJobError("outbound.no_tenant")
    return job.tenant_id


def _uuid_field(job: Job, name: str) -> UUID:
    try:
        return UUID(str(job.payload[name]))
    except (KeyError, ValueError):
        raise PermanentJobError("outbound.bad_payload") from None


def build_handlers(
    conninfo: str,
    telephony: OutboundTelephony,
    *,
    settings: DialerSettings = DEFAULT_SETTINGS,
    clock: Clock = lambda: datetime.now(UTC),
    gate: LaunchGate | None = None,
    token_secret: bytes,
) -> dict[str, Handler]:
    """Queue handlers. ``conninfo`` must log in as ``app_jobs``."""
    launch_gate = gate or registry_launch_gate()

    def dial(_conn: psycopg.Connection, job: Job) -> None:
        tenant_id = _tenant(job)
        contact_id = _uuid_field(job, "contact_id")
        try:
            attempt = int(job.payload["attempt"])
        except (KeyError, ValueError, TypeError):
            raise PermanentJobError("outbound.bad_payload") from None
        try:
            with psycopg.connect(conninfo, autocommit=True) as own:
                run_dial(own, telephony, tenant_id, contact_id, attempt, clock(), launch_gate,
                         settings, token_secret=token_secret)
        except (ActionBlocked, LaunchBlocked):
            raise PermanentJobError("outbound.launch_blocked") from None
        except LegalGatesUnavailable:
            # Fail closed, but the registry may come back: the queue retries this job.
            raise LaunchGateUnavailable("outbound.legal_gates_unavailable") from None
        except ZoneInfoNotFoundError:
            raise PermanentJobError("outbound.bad_timezone") from None

    def tick(conn: psycopg.Connection, job: Job) -> None:
        tenant_id = _tenant(job)
        campaign_id = _uuid_field(job, "campaign_id")
        row = conn.execute(
            "SELECT status, max_concurrent FROM campaigns WHERE id = %s", (campaign_id,)
        ).fetchone()
        if row is None or row[0] != "active":
            return
        now = clock()
        interval = settings.tick_interval.total_seconds()
        bucket = int(now.timestamp() // interval)

        def next_tick() -> None:
            queue.enqueue(
                conn, tenant_id, TICK_KIND, {"campaign_id": str(campaign_id)},
                run_at=now + settings.tick_interval, dedupe_key=f"tick:{campaign_id}:{bucket}",
            )

        try:
            launch_gate(conn, tenant_id)
        except (ActionBlocked, LaunchBlocked):
            raise PermanentJobError("outbound.launch_blocked") from None
        except LegalGatesUnavailable:
            # Nothing dials this tick, but the chain goes on so the campaign resumes by itself.
            logger.warning("outbound.tick_gate_unavailable", extra={"job_id": job.id})
            next_tick()
            return
        conn.execute(
            "UPDATE dial_attempts SET ended_at = %s "
            "WHERE tenant_id = %s AND campaign_id = %s AND status = 'answered' "
            "AND ended_at IS NULL AND started_at <= %s",
            (now, tenant_id, campaign_id, now - settings.max_call_length),
        )
        enqueue_due(conn, tenant_id, campaign_id, now, int(row[1]))
        next_tick()

    return {DIAL_KIND: dial, TICK_KIND: tick}
