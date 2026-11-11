"""The consent gate and the dialer against a real Postgres, on the fake telephony only.

All data is synthetic. ``allow_launch`` stands in for closed legal blockers so the dialer can
be exercised; the real registry stays authoritative and is tested to refuse.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from apps.api.app import call_uuid
from apps.voice.app import _claims_ref
from apps.voice.dialog import load_call_dialog
from apps.worker import retention
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.jobs import queue, worker
from core.jobs.retention import sweep_tenant
from core.ops.legal_gates import ActionBlocked, LegalGatesUnavailable
from core.outbound.campaigns import (
    TICK_KIND,
    LaunchBlocked,
    create_campaign,
    load_contacts,
    registry_launch_gate,
    start_campaign,
    stop_campaign,
)
from core.outbound.consent import (
    lock_phone,
    opt_out_during_call,
    record_consent,
    record_opt_out,
    revoke_consent,
)
from core.outbound.dialer import (
    DIAL_KIND,
    AttemptUnresolved,
    begin_attempt,
    build_handlers,
    finish_call,
    run_dial,
)
from core.outbound.models import (
    AppointmentSource,
    CampaignKind,
    CampaignSpec,
    ConsentForm,
    ConsentRecord,
    DialOutcome,
    DialResult,
    OutboundRejected,
    RequestSource,
)
from core.outbound.telephony import FakeOutboundTelephony
from core.packs.loader import load_pack, manifest_digest
from core.providers.base import ProviderError, ProviderTimeout
from core.providers.media import verify_attempt_token, verify_media_token
from integration.test_voice_lifecycle import ApiClient

pytestmark = pytest.mark.integration

Connect = Callable[[str], psycopg.Connection]
PHONE = "+70000000001"
OTHER_PHONE = "+70000000002"
OWN_NUMBER = "+70000000900"
TOKEN_SECRET = b"synthetic-media-secret"
CALLER = "Тестовая организация"
MSK = ZoneInfo("Europe/Moscow")
# A daytime instant after the real now(), which the source trigger compares against.
NOON = (datetime.now(MSK) + timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
FUTURE = NOON + timedelta(days=30)
TABLES = ("consents", "suppression", "campaigns", "campaign_contacts", "dial_attempts")


def allow_launch(_conn: psycopg.Connection, _tenant: UUID) -> None:
    """Synthetic stand-in for closed LG-3 and LG-4."""


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def connect(db: str) -> Iterator[Connect]:
    opened: list[psycopg.Connection] = []

    def open_as(role: str) -> psycopg.Connection:
        conn = psycopg.connect(make_conninfo(db, user=role), autocommit=True)
        opened.append(conn)
        return conn

    yield open_as
    for conn in opened:
        conn.close()


def scalar(conn: psycopg.Connection, query: Any, *args: object) -> Any:
    row = conn.execute(query, args).fetchone()
    assert row is not None
    return row[0]


class World:
    """One synthetic tenant with one location, and helpers to build a callable contact."""

    def __init__(self, db: str, connect: Connect, own_number: str = OWN_NUMBER) -> None:
        self.db = db
        self.api = connect("app_api")
        self.jobs = connect("app_jobs")
        self.voice = connect("app_voice")
        self.telephony = FakeOutboundTelephony()
        with psycopg.connect(db, autocommit=True) as admin:
            self.tenant = scalar(admin, "INSERT INTO tenants (name) VALUES ('t') RETURNING id")
            self.location = scalar(
                admin,
                "INSERT INTO locations (tenant_id, name) VALUES (%s, 'l') RETURNING id",
                self.tenant,
            )
            admin.execute(
                "INSERT INTO phone_numbers (tenant_id, location_id, e164) VALUES (%s, %s, %s)",
                (self.tenant, self.location, own_number),
            )
            admin.execute(
                "INSERT INTO voice_settings (location_id, tenant_id, forwarded_number, "
                "transfer_target, forwarding_mode, greeting, disclosure, timezone) "
                "VALUES (%s, %s, '+70000000800', '+70000000801', 'always', 'g', 'd', "
                "'Europe/Moscow')",
                (self.location, self.tenant),
            )

    def admin(self) -> psycopg.Connection:
        return psycopg.connect(self.db, autocommit=True)

    def appointment(
        self,
        external_id: str = "a1",
        phone: str = PHONE,
        starts_at: datetime = FUTURE,
        status: str = "active",
    ) -> AppointmentSource:
        with self.admin() as admin:
            admin.execute(
                "INSERT INTO appointments_cache (tenant_id, provider, external_id, source, "
                "contact_phone, service_id, location_id, starts_at, status, last_seen_at) "
                "VALUES (%s, 'fake', %s, 'crm', %s, 's', 'l', %s, %s, now())",
                (self.tenant, external_id, phone, starts_at, status),
            )
        return AppointmentSource("fake", external_id)

    def caller_request(self, phone: str = PHONE, kind: str = "intake") -> RequestSource:
        started = datetime.now(UTC)
        with self.admin() as admin:
            customer = scalar(
                admin,
                "INSERT INTO customers (tenant_id, phone) VALUES (%s, %s) RETURNING id",
                self.tenant,
                phone,
            )
            call = uuid4()
            admin.execute(
                "INSERT INTO calls (id, tenant_id, location_id, customer_id, started_at) "
                "VALUES (%s, %s, %s, %s, %s)",
                (call, self.tenant, self.location, customer, started),
            )
            request = scalar(
                admin,
                "INSERT INTO requests (tenant_id, location_id, call_id, call_started_at, kind, "
                "reason, contact_phone, topic) "
                "VALUES (%s, %s, %s, %s, %s, 'caller_request', %s, 'перезвонить') RETURNING id",
                self.tenant,
                self.location,
                call,
                started,
                kind,
                phone,
            )
        return RequestSource(request)

    def consent(
        self,
        phone: str = PHONE,
        caller: str = CALLER,
        purposes: frozenset[CampaignKind] = frozenset(CampaignKind),
        granted_at: datetime = NOON - timedelta(days=1),
        expires_at: datetime | None = None,
    ) -> UUID:
        return record_consent(
            self.api,
            self.tenant,
            ConsentRecord(
                phone=phone, caller_name=caller, purposes=purposes, form=ConsentForm.WRITTEN,
                evidence_ref="doc:synthetic", granted_at=granted_at, expires_at=expires_at,
            ),
        )

    def campaign(self, kind: CampaignKind = CampaignKind.REMINDER, **options: Any) -> UUID:
        spec = CampaignSpec(
            location_id=self.location, kind=kind, caller_name=CALLER, **options
        )
        return create_campaign(self.api, self.tenant, spec)

    def active(self, kind: CampaignKind = CampaignKind.REMINDER, **options: Any) -> UUID:
        campaign = self.campaign(kind, **options)
        start_campaign(self.api, self.tenant, campaign, allow_launch, now=NOON)
        return campaign

    def contact(self, campaign: UUID, source: AppointmentSource | RequestSource) -> UUID:
        assert load_contacts(self.api, self.tenant, campaign, [source]) == 1
        with tenant_transaction(self.api, self.tenant):
            return scalar(
                self.api,
                "SELECT id FROM campaign_contacts WHERE campaign_id = %s "
                "ORDER BY created_at DESC LIMIT 1",
                campaign,
            )

    def ready_contact(self, external_id: str = "a1", phone: str = PHONE, **options: Any) -> UUID:
        self.consent(phone=phone)
        campaign = self.active(**options)
        return self.contact(campaign, self.appointment(external_id, phone))

    def dial(self, contact: UUID, attempt: int = 1, now: datetime = NOON) -> str:
        return run_dial(
            self.jobs, self.telephony, self.tenant, contact, attempt, now, allow_launch,
            token_secret=TOKEN_SECRET,
        )

    def contact_row(self, contact: UUID) -> tuple[Any, ...]:
        with self.admin() as admin:
            row = admin.execute(
                "SELECT status, attempts, closed_reason, next_attempt_at FROM campaign_contacts "
                "WHERE id = %s",
                (contact,),
            ).fetchone()
        assert row is not None
        return tuple(row)

    def attempts(self, contact: UUID) -> list[tuple[Any, ...]]:
        with self.admin() as admin:
            return [
                tuple(r)
                for r in admin.execute(
                    "SELECT attempt, status, ended_at FROM dial_attempts "
                    "WHERE campaign_contact_id = %s ORDER BY attempt",
                    (contact,),
                ).fetchall()
            ]


@pytest.fixture
def world(db: str, connect: Connect) -> World:
    return World(db, connect)


# --- 3.3: only the closed set of kinds exists


@pytest.mark.parametrize("kind", ["promo", "advertising", "upsell", "cold"])
def test_database_refuses_a_campaign_kind_outside_the_set(world: World, kind: str) -> None:
    with pytest.raises(psycopg.errors.CheckViolation), tenant_transaction(
        world.api, world.tenant
    ):
        world.api.execute(
            "INSERT INTO campaigns (tenant_id, location_id, kind, caller_name, timezone) "
            "VALUES (%s, %s, %s, 'x', 'Europe/Moscow')",
            (world.tenant, world.location, kind),
        )


def test_kind_cannot_be_changed_after_creation(world: World) -> None:
    campaign = world.campaign()
    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(
        world.api, world.tenant
    ):
        world.api.execute("UPDATE campaigns SET kind = 'promo' WHERE id = %s", (campaign,))


def test_database_refuses_a_consent_purpose_outside_the_set(world: World) -> None:
    with pytest.raises(psycopg.errors.CheckViolation), tenant_transaction(
        world.api, world.tenant
    ):
        world.api.execute(
            "INSERT INTO consents (tenant_id, phone, caller_name, purposes, form, evidence_ref, "
            "granted_at) VALUES (%s, %s, 'x', ARRAY['advertising'], 'written', 'doc:1', now())",
            (world.tenant, PHONE),
        )


@pytest.mark.parametrize("start", ["07:00", "08:59"])
def test_database_refuses_a_window_out_of_bounds(world: World, start: str) -> None:
    with pytest.raises(psycopg.errors.CheckViolation), tenant_transaction(
        world.api, world.tenant
    ):
        world.api.execute(
            "INSERT INTO campaigns (tenant_id, location_id, kind, caller_name, timezone, "
            "window_start) VALUES (%s, %s, 'reminder', 'x', 'Europe/Moscow', %s)",
            (world.tenant, world.location, start),
        )


def test_consent_journal_rows_cannot_be_deleted_or_edited(world: World) -> None:
    consent = world.consent()
    for statement in (
        "DELETE FROM consents WHERE id = %s",
        "UPDATE consents SET purposes = ARRAY['reminder'] WHERE id = %s",
    ):
        with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(
            world.api, world.tenant
        ):
            world.api.execute(statement, (consent,))


# --- happy path through the real queue and worker


def run_pending(world: World, **options: Any) -> int:
    handlers = build_handlers(
        make_conninfo(world.db, user="app_jobs"), world.telephony, clock=lambda: NOON,
        gate=allow_launch, token_secret=TOKEN_SECRET, **options,
    )
    # The fixed clock is ahead of the database's now(), which decides what can be claimed.
    with world.admin() as admin:
        admin.execute(
            "UPDATE jobs SET run_at = now() WHERE status = 'ready' AND kind = %s", (TICK_KIND,)
        )
    total = 0
    while (
        count := worker.run_once(
            world.jobs, make_conninfo(world.db, user="app_jobs"), "w1", handlers
        )
    ) > 0:
        total += count
    return total


def test_campaign_dials_through_the_queue(world: World) -> None:
    contact = world.ready_contact()
    run_pending(world)
    assert world.telephony.dials == [(PHONE, OWN_NUMBER, f"{contact}:1")]
    assert world.contact_row(contact)[:2] == ("done", 1)
    assert world.attempts(contact)[0][:2] == (1, "answered")


def test_tick_chain_continues_while_active_and_ends_when_stopped(world: World) -> None:
    campaign = world.active()
    run_pending(world)
    with world.admin() as admin:
        due = scalar(
            admin, "SELECT count(*) FROM jobs WHERE kind = %s AND status = 'ready'", TICK_KIND
        )
        assert due == 1
        admin.execute("UPDATE jobs SET run_at = now() - interval '1 minute' WHERE status='ready'")
    stop_campaign(world.api, world.tenant, campaign)
    run_pending(world)
    with world.admin() as admin:
        assert (
            scalar(admin, "SELECT count(*) FROM jobs WHERE kind = %s AND status='ready'", TICK_KIND)
            == 0
        )


def test_bad_dial_payload_is_a_permanent_failure(world: World) -> None:
    with tenant_transaction(world.api, world.tenant):
        queue.enqueue(world.api, world.tenant, DIAL_KIND, {"contact_id": "nope", "attempt": 1})
    run_pending(world)
    with world.admin() as admin:
        status = scalar(admin, "SELECT status FROM jobs WHERE kind = %s", DIAL_KIND)
    assert status == "dead"
    assert world.telephony.dials == []


# --- 3.1: the gate reads current state at dial time


def test_consent_revoked_after_load_means_no_call(world: World) -> None:
    consent = world.consent()
    contact = world.contact(world.active(), world.appointment())
    revoke_consent(world.api, world.tenant, consent)
    assert world.dial(contact) == "cancelled"
    assert world.telephony.dials == []
    assert world.contact_row(contact)[0:3] == ("cancelled", 0, "no_consent")
    assert world.attempts(contact) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expires_at": NOON - timedelta(minutes=1)},
        {"granted_at": NOON + timedelta(minutes=1)},
        {"caller": "Другая организация"},
        {"purposes": frozenset({CampaignKind.CALLBACK})},
        {"phone": OTHER_PHONE},
    ],
    ids=["expired", "future", "other_caller", "other_purpose", "other_phone"],
)
def test_consent_not_matching_this_call_is_no_basis(
    world: World, kwargs: dict[str, Any]
) -> None:
    if "expires_at" in kwargs:
        kwargs["granted_at"] = NOON - timedelta(days=2)
    world.consent(**kwargs)
    contact = world.contact(world.active(), world.appointment())
    assert world.dial(contact) == "cancelled"
    assert world.telephony.dials == []


def test_no_consent_at_all_means_no_call(world: World) -> None:
    contact = world.contact(world.active(), world.appointment())
    assert world.dial(contact) == "cancelled"
    assert world.telephony.dials == []


def test_consent_at_its_exact_expiry_is_no_basis(world: World) -> None:
    world.consent(granted_at=NOON - timedelta(days=2), expires_at=NOON)
    contact = world.contact(world.active(), world.appointment())
    assert world.dial(contact) == "cancelled"


def test_suppression_after_load_means_no_call(world: World) -> None:
    contact = world.ready_contact()
    with tenant_transaction(world.api, world.tenant):
        world.api.execute(
            "INSERT INTO suppression (tenant_id, phone, reason) VALUES (%s, %s, 'admin')",
            (world.tenant, PHONE),
        )
    assert world.dial(contact) == "cancelled"
    assert world.contact_row(contact)[2] == "suppressed"
    assert world.telephony.dials == []


def test_cancelled_appointment_after_load_means_no_call(world: World) -> None:
    world.consent()
    contact = world.contact(world.active(), world.appointment())
    with world.admin() as admin:
        admin.execute("UPDATE appointments_cache SET status = 'cancelled'")
    assert world.dial(contact) == "cancelled"
    assert world.contact_row(contact)[2] == "source_gone"
    assert world.telephony.dials == []


def test_past_appointment_at_dial_time_means_no_call(world: World) -> None:
    contact = world.ready_contact()
    assert world.dial(contact, now=FUTURE + timedelta(minutes=1)) == "cancelled"


def test_revocation_racing_the_gate_is_serialized(world: World) -> None:
    contact = world.ready_contact()
    blocker = psycopg.connect(make_conninfo(world.db, user="app_api"), autocommit=True)
    results: list[str] = []
    try:
        with tenant_transaction(blocker, world.tenant):
            lock_phone(blocker, world.tenant, PHONE)
            blocker.execute(
                "INSERT INTO suppression (tenant_id, phone, reason) VALUES (%s, %s, 'opt_out')",
                (world.tenant, PHONE),
            )
            thread = threading.Thread(target=lambda: results.append(world.dial(contact)))
            thread.start()
            thread.join(0.5)
            assert thread.is_alive(), "the gate must wait for the concurrent revocation"
        thread.join(10)
    finally:
        blocker.close()
    assert results == ["cancelled"]
    assert world.telephony.dials == []


# --- 3.2: window in the location's zone


def test_outside_window_defers_to_the_next_opening(world: World) -> None:
    contact = world.ready_contact()
    late = NOON.replace(hour=21)
    assert world.dial(contact, now=late) == "outside_window"
    assert world.telephony.dials == []
    status, attempts, _, next_at = world.contact_row(contact)
    assert (status, attempts) == ("pending", 0)
    assert next_at == (late + timedelta(days=1)).replace(hour=9)


def test_window_edge_is_exclusive_at_the_end(world: World) -> None:
    contact = world.ready_contact(window_end=time(20, 0))
    assert world.dial(contact, now=NOON.replace(hour=20)) == "outside_window"
    assert world.dial(contact, now=NOON.replace(hour=19, minute=59)) == "dial"


def test_window_uses_the_zone_of_the_location(world: World) -> None:
    with world.admin() as admin:
        admin.execute(
            "UPDATE voice_settings SET timezone = 'Asia/Vladivostok' WHERE location_id = %s",
            (world.location,),
        )
    contact = world.ready_contact()
    # 12:00 in Moscow is 19:00 in Vladivostok: open. 14:00 in Moscow is 21:00: closed.
    assert world.dial(contact, now=NOON.replace(hour=14)) == "outside_window"
    assert world.dial(contact, now=NOON) == "dial"


# --- 2.2: limits and double-dial protection


def test_number_in_two_campaigns_is_not_dialed_twice_at_once(world: World) -> None:
    world.consent()
    first = world.contact(world.active(), world.appointment("a1"))
    second = world.contact(world.active(), world.appointment("a2"))
    assert world.dial(first) == "dial"
    assert world.dial(second) == "limited"
    assert len(world.telephony.dials) == 1
    assert world.contact_row(second)[:2] == ("pending", 0)


def test_concurrent_gates_for_one_number_allow_a_single_dial(world: World) -> None:
    world.consent()
    contacts = [
        world.contact(world.active(), world.appointment(f"a{i}")) for i in range(4)
    ]
    barrier = threading.Barrier(len(contacts))
    decisions: list[str] = []

    def race(contact: UUID) -> None:
        conn = psycopg.connect(make_conninfo(world.db, user="app_jobs"), autocommit=True)
        try:
            barrier.wait(10)
            decisions.append(begin_attempt(conn, world.tenant, contact, 1, NOON, allow_launch)[0])
        finally:
            conn.close()

    threads = [threading.Thread(target=race, args=(c,)) for c in contacts]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert decisions.count("dial") == 1
    assert decisions.count("limited") == 3


def test_database_refuses_a_second_live_attempt_for_a_number(world: World) -> None:
    world.consent()
    campaign = world.active()
    first = world.contact(campaign, world.appointment("a1"))
    second = world.contact(campaign, world.appointment("a2"))
    assert world.dial(first) == "dial"
    with pytest.raises(psycopg.errors.UniqueViolation), tenant_transaction(
        world.jobs, world.tenant
    ):
        world.jobs.execute(
            "INSERT INTO dial_attempts (tenant_id, campaign_id, campaign_contact_id, attempt, "
            "phone, started_at) VALUES (%s, %s, %s, 1, %s, now())",
            (world.tenant, campaign, second, PHONE),
        )


def test_attempt_is_unique_per_contact(world: World) -> None:
    contact = world.ready_contact()
    assert world.dial(contact) == "dial"
    with world.admin() as admin:
        campaign = scalar(
            admin, "SELECT campaign_id FROM campaign_contacts WHERE id = %s", contact
        )
        admin.execute("UPDATE dial_attempts SET ended_at = now()")
        with pytest.raises(psycopg.errors.UniqueViolation):
            admin.execute(
                "INSERT INTO dial_attempts (tenant_id, campaign_id, campaign_contact_id, attempt, "
                "phone, started_at) VALUES (%s, %s, %s, 1, %s, now())",
                (world.tenant, campaign, contact, PHONE),
            )


def test_concurrency_limit_holds_per_campaign(world: World) -> None:
    world.consent(PHONE)
    world.consent(OTHER_PHONE)
    campaign = world.active(max_concurrent=1)
    first = world.contact(campaign, world.appointment("a1", PHONE))
    second = world.contact(campaign, world.appointment("a2", OTHER_PHONE))
    assert world.dial(first) == "dial"
    assert world.dial(second) == "limited"
    assert len(world.telephony.dials) == 1


def test_daily_limit_counts_attempts_on_the_number(world: World) -> None:
    world.telephony.outcome = DialOutcome.NO_ANSWER
    world.consent()
    first = world.contact(world.active(daily_phone_limit=1), world.appointment("a1"))
    second = world.contact(world.active(daily_phone_limit=1), world.appointment("a2"))
    assert world.dial(first) == "dial"
    assert world.dial(second) == "limited"
    assert len(world.telephony.dials) == 1


def test_finished_call_releases_the_number(world: World) -> None:
    world.consent()
    first = world.contact(world.active(), world.appointment("a1"))
    second = world.contact(world.active(), world.appointment("a2"))
    assert world.dial(first) == "dial"
    with world.admin() as admin:
        attempt_id = scalar(
            admin, "SELECT id FROM dial_attempts WHERE campaign_contact_id = %s", first
        )
    finish_call(world.voice, world.tenant, attempt_id, NOON)
    assert world.dial(second) == "dial"


def test_stopped_campaign_does_not_dial(world: World) -> None:
    world.consent()
    campaign = world.active()
    contact = world.contact(campaign, world.appointment())
    stop_campaign(world.api, world.tenant, campaign)
    assert world.dial(contact) == "campaign_inactive"
    assert world.telephony.dials == []


def test_draft_campaign_does_not_dial(world: World) -> None:
    world.consent()
    contact = world.contact(world.campaign(), world.appointment())
    assert world.dial(contact) == "campaign_inactive"
    assert world.telephony.dials == []


def test_location_without_own_number_cannot_call(db: str, connect: Connect) -> None:
    world = World(db, connect)
    with world.admin() as admin:
        admin.execute("UPDATE phone_numbers SET active = false")
    contact = world.ready_contact()
    assert world.dial(contact) == "no_caller_id"
    assert world.telephony.dials == []


# --- 3.4: an expired lease does not produce a second call


def claim_and_expire(world: World) -> None:
    """Make the job look abandoned by a worker that crashed mid-handler."""
    with world.admin() as admin:
        admin.execute("UPDATE jobs SET locked_until = now() - interval '1 second' "
                      "WHERE status = 'running'")
    with world.admin() as admin:
        admin.execute("SET ROLE app_reaper")
        queue.reap(admin)


def dial_job(world: World, contact: UUID) -> queue.Job:
    with tenant_transaction(world.jobs, world.tenant):
        queue.enqueue(
            world.jobs, world.tenant, DIAL_KIND, {"contact_id": str(contact), "attempt": 1}
        )
    claimed = queue.claim(world.jobs, "crashed", 1, lease_seconds=30)
    assert len(claimed) == 1
    return claimed[0]


def test_expired_lease_after_placing_reconciles_without_a_second_call(world: World) -> None:
    contact = world.ready_contact()
    dial_job(world, contact)
    # The worker placed the call and died before storing the outcome.
    world.telephony.fail_after_placing = ProviderTimeout("dial")
    with pytest.raises(AttemptUnresolved):
        world.dial(contact)
    world.telephony.fail_after_placing = None
    assert world.attempts(contact)[0][1] == "started"
    claim_and_expire(world)
    assert run_pending(world) >= 1
    assert len(world.telephony.dials) == 1
    assert world.attempts(contact)[0][1] == "answered"


def test_redelivery_while_the_attempt_is_open_asks_telephony(world: World) -> None:
    contact = world.ready_contact()
    decision, started = begin_attempt(world.jobs, world.tenant, contact, 1, NOON, allow_launch)
    assert decision == "dial" and started is not None
    world.telephony.records[started.key] = DialResult("fake-prev", DialOutcome.BUSY)
    assert world.dial(contact) == "reconciled"
    assert world.telephony.dials == []
    assert world.attempts(contact)[0][1] == "busy"
    assert world.contact_row(contact)[0] == "pending"


def test_unknown_provider_record_inside_the_grace_stays_open(world: World) -> None:
    contact = world.ready_contact()
    begin_attempt(world.jobs, world.tenant, contact, 1, NOON, allow_launch)
    with pytest.raises(AttemptUnresolved):
        world.dial(contact, now=NOON + timedelta(seconds=10))
    assert world.telephony.dials == []
    assert world.attempts(contact)[0][1] == "started"


def test_missing_record_after_the_grace_closes_the_attempt_without_dialing(world: World) -> None:
    contact = world.ready_contact()
    begin_attempt(world.jobs, world.tenant, contact, 1, NOON, allow_launch)
    assert world.dial(contact, now=NOON + timedelta(minutes=5)) == "reconciled"
    assert world.telephony.dials == []
    assert world.attempts(contact)[0][1] == "not_placed"
    assert world.contact_row(contact)[0] == "pending"


def test_lost_response_is_reconciled_not_redialed(world: World) -> None:
    contact = world.ready_contact()
    world.telephony.fail_after_placing = ProviderTimeout("dial")
    with pytest.raises(AttemptUnresolved):
        world.dial(contact)
    world.telephony.fail_after_placing = None
    assert world.dial(contact, now=NOON + timedelta(seconds=30)) == "reconciled"
    assert len(world.telephony.dials) == 1
    assert world.attempts(contact)[0][1] == "answered"


def test_failed_lookup_stays_retryable(world: World) -> None:
    contact = world.ready_contact()
    begin_attempt(world.jobs, world.tenant, contact, 1, NOON, allow_launch)
    world.telephony.fail_lookup = ProviderError("lookup")
    with pytest.raises(AttemptUnresolved):
        world.dial(contact, now=NOON + timedelta(minutes=10))
    assert world.attempts(contact)[0][1] == "started"
    assert world.telephony.dials == []


def test_stale_job_for_a_past_attempt_does_nothing(world: World) -> None:
    contact = world.ready_contact()
    world.telephony.outcome = DialOutcome.NO_ANSWER
    assert world.dial(contact) == "dial"
    later = NOON + timedelta(hours=3)
    assert world.dial(contact, attempt=3, now=later) == "stale"
    assert len(world.telephony.dials) == 1


def test_stuck_attempt_gets_a_reconcile_job_from_the_tick(world: World) -> None:
    contact = world.ready_contact()
    begin_attempt(
        world.jobs, world.tenant, contact, 1, NOON - timedelta(minutes=10), allow_launch
    )
    run_pending(world)
    assert world.telephony.dials == []
    assert world.attempts(contact)[0][1] == "not_placed"


# --- 2.3: voicemail and outcomes


def test_voicemail_leaves_no_message_and_hangs_up(world: World) -> None:
    world.telephony.outcome = DialOutcome.VOICEMAIL
    contact = world.ready_contact()
    assert world.dial(contact) == "dial"
    assert world.telephony.played == []
    assert world.telephony.hangups == ["fake-1"]
    assert world.attempts(contact)[0][1] == "voicemail"


@pytest.mark.parametrize("outcome", [DialOutcome.NO_ANSWER, DialOutcome.BUSY, DialOutcome.FAILED])
def test_no_contact_is_retried_after_the_gap(world: World, outcome: DialOutcome) -> None:
    world.telephony.outcome = outcome
    contact = world.ready_contact(retry_minutes=60)
    assert world.dial(contact) == "dial"
    status, attempts, _, next_at = world.contact_row(contact)
    assert (status, attempts) == ("pending", 1)
    assert next_at == NOON + timedelta(minutes=60)
    assert world.attempts(contact)[0][2] is not None


def test_attempts_are_exhausted_at_the_campaign_limit(world: World) -> None:
    world.telephony.outcome = DialOutcome.NO_ANSWER
    contact = world.ready_contact(max_attempts=1)
    assert world.dial(contact) == "dial"
    assert world.contact_row(contact)[0] == "exhausted"


# --- 2.4: a refusal is written before the call ends


class RecordingTelephony(FakeOutboundTelephony):
    """Checks from a separate connection what is committed at the moment of hangup."""

    probe: Callable[[], Any] | None = None
    seen: Any = None

    async def hangup(self, call_id: str) -> None:
        if self.probe is not None:
            self.seen = self.probe()
        await super().hangup(call_id)


def attempt_id_of(world: World, contact: UUID) -> UUID:
    with world.admin() as admin:
        return scalar(admin, "SELECT id FROM dial_attempts WHERE campaign_contact_id = %s", contact)


def test_opt_out_is_stored_before_hangup(world: World) -> None:
    contact = world.ready_contact()
    assert world.dial(contact) == "dial"
    telephony = RecordingTelephony()

    def probe() -> Any:
        with world.admin() as admin:
            return scalar(admin, "SELECT count(*) FROM suppression WHERE phone = %s", PHONE)

    telephony.probe = probe
    asyncio.run(
        opt_out_during_call(
            world.voice, telephony, world.tenant, attempt_id_of(world, contact), "call-1"
        )
    )
    assert telephony.seen == 1
    assert telephony.hangups == ["call-1"]
    assert world.attempts(contact)[0][2] is not None


def test_opt_out_cancels_every_pending_contact_of_the_number(world: World) -> None:
    world.consent()
    other = world.contact(world.active(CampaignKind.REMINDER), world.appointment("a2"))
    record_opt_out(world.voice, world.tenant, PHONE)
    assert world.contact_row(other)[:3] == ("cancelled", 0, "suppressed")
    with world.admin() as admin:
        assert (
            scalar(admin, "SELECT count(*) FROM consents WHERE revoked_at IS NULL AND phone = %s",
                   PHONE)
            == 0
        )
    assert world.dial(other) == "stale"
    assert world.telephony.dials == []


def test_call_ends_even_when_storing_the_refusal_fails(world: World, connect: Connect) -> None:
    contact = world.ready_contact()
    assert world.dial(contact) == "dial"
    broken = connect("app_jobs")  # app_jobs has no INSERT on suppression
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        asyncio.run(
            opt_out_during_call(
                broken, world.telephony, world.tenant, attempt_id_of(world, contact), "call-1"
            )
        )
    assert world.telephony.hangups == ["call-1"]


# --- suppression and RLS boundaries


def test_suppression_is_invisible_and_inactive_for_another_tenant(
    db: str, connect: Connect
) -> None:
    a = World(db, connect, OWN_NUMBER)
    b = World(db, connect, "+70000000901")
    record_opt_out(a.voice, a.tenant, PHONE)
    with tenant_transaction(b.api, b.tenant):
        assert b.api.execute("SELECT count(*) FROM suppression").fetchone() == (0,)
    contact = b.ready_contact()
    assert b.dial(contact) == "dial"


def test_tables_return_nothing_without_a_tenant_context(world: World) -> None:
    world.ready_contact()
    for table in TABLES:
        for conn in (world.api, world.jobs, world.voice):
            assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)


def test_tables_are_owned_and_force_rls(world: World) -> None:
    with world.admin() as admin:
        for table in TABLES:
            row = admin.execute(
                "SELECT c.relrowsecurity, c.relforcerowsecurity, r.rolname FROM pg_class c "
                "JOIN pg_roles r ON r.oid = c.relowner WHERE c.relname = %s",
                (table,),
            ).fetchone()
            assert row == (True, True, "app_owner"), table


def test_outbound_adds_no_definer_functions(world: World) -> None:
    with world.admin() as admin:
        row = admin.execute(
            "SELECT count(*) FROM pg_proc WHERE prosecdef AND proname LIKE '%%campaign%%'"
        ).fetchone()
    assert row == (0,)


def test_cross_tenant_campaign_contact_is_rejected(db: str, connect: Connect) -> None:
    a = World(db, connect, OWN_NUMBER)
    b = World(db, connect, "+70000000901")
    campaign = a.campaign()
    source = b.appointment()
    with pytest.raises(OutboundRejected):
        load_contacts(b.api, b.tenant, campaign, [source])


# --- 1.3: contacts come only from a source record


def test_load_rejects_an_unknown_appointment(world: World) -> None:
    campaign = world.campaign()
    with pytest.raises(OutboundRejected) as error:
        load_contacts(world.api, world.tenant, campaign, [AppointmentSource("fake", "ghost")])
    assert error.value.code == "outbound.source_invalid"


def test_load_rejects_past_and_cancelled_appointments(world: World) -> None:
    campaign = world.campaign()
    past = world.appointment("past", starts_at=datetime.now(UTC) - timedelta(hours=1))
    cancelled = world.appointment("gone", status="cancelled")
    for source in (past, cancelled):
        with pytest.raises(OutboundRejected):
            load_contacts(world.api, world.tenant, campaign, [source])


def test_one_invalid_source_rejects_the_whole_load(world: World) -> None:
    campaign = world.campaign()
    good = world.appointment("good")
    with pytest.raises(OutboundRejected):
        load_contacts(world.api, world.tenant, campaign, [good, AppointmentSource("fake", "x")])
    with world.admin() as admin:
        assert scalar(admin, "SELECT count(*) FROM campaign_contacts") == 0


def test_repeated_load_is_idempotent(world: World) -> None:
    campaign = world.campaign()
    source = world.appointment()
    assert load_contacts(world.api, world.tenant, campaign, [source]) == 1
    assert load_contacts(world.api, world.tenant, campaign, [source]) == 0


def test_a_phone_cannot_be_supplied_directly(world: World) -> None:
    campaign = world.campaign()
    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(
        world.api, world.tenant
    ):
        world.api.execute(
            "INSERT INTO campaign_contacts (tenant_id, campaign_id, phone, "
            "appointment_provider, appointment_external_id) "
            "VALUES (%s, %s, %s, 'fake', 'a1')",
            (world.tenant, campaign, OTHER_PHONE),
        )


def test_row_without_a_source_is_refused_by_the_database(world: World) -> None:
    campaign = world.campaign()
    with pytest.raises(psycopg.errors.CheckViolation), tenant_transaction(
        world.api, world.tenant
    ):
        world.api.execute(
            "INSERT INTO campaign_contacts (tenant_id, campaign_id) VALUES (%s, %s)",
            (world.tenant, campaign),
        )


def test_phone_comes_from_the_appointment(world: World) -> None:
    contact = world.contact(world.campaign(), world.appointment(phone=OTHER_PHONE))
    with world.admin() as admin:
        assert (
            scalar(admin, "SELECT phone FROM campaign_contacts WHERE id = %s", contact)
            == OTHER_PHONE
        )


def test_callback_comes_from_a_request_and_its_customer(world: World) -> None:
    world.consent()
    contact = world.contact(world.active(CampaignKind.CALLBACK), world.caller_request())
    assert world.dial(contact) == "dial"
    assert world.telephony.dials[0][0] == PHONE


def test_closed_request_means_no_callback(world: World) -> None:
    world.consent()
    contact = world.contact(world.active(CampaignKind.CALLBACK), world.caller_request())
    with world.admin() as admin:
        admin.execute("UPDATE requests SET status = 'done'")
    assert world.dial(contact) == "cancelled"
    assert world.contact_row(contact)[2] == "source_gone"


@pytest.mark.parametrize(
    ("kind", "request_source"),
    [(CampaignKind.REMINDER, True), (CampaignKind.CALLBACK, False)],
)
def test_source_must_fit_the_campaign_kind(
    world: World, kind: CampaignKind, request_source: bool
) -> None:
    campaign = world.campaign(kind)
    source = world.caller_request() if request_source else world.appointment()
    with pytest.raises(OutboundRejected):
        load_contacts(world.api, world.tenant, campaign, [source])


# --- legal gate: the real registry refuses, and only a closed registry opens


def write_registry(path: Path, status: str) -> Path:
    closing = (
        "  closed_on: 2030-01-01\n  lawyer: synthetic\n  conclusion: synthetic\n"
        if status == "closed"
        else ""
    )
    path.write_text(
        "gates:\n"
        "- id: LG-3\n"
        "  question: q\n"
        "  blocks_text: b\n"
        f"  status: {status}\n"
        "  blocks:\n"
        "  - action: outbound_launch\n"
        "    packs: ['*']\n" + closing,
        encoding="utf-8",
    )
    return path


def seed_pack(world: World) -> None:
    with world.admin() as admin:
        admin.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES ('reference', '1', '{}', %s, 'passed') ON CONFLICT DO NOTHING",
            ("0" * 64,),
        )
        admin.execute(
            "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version) "
            "VALUES (%s, 'reference', '1')",
            (world.tenant,),
        )


def test_open_legal_gate_blocks_start_and_dial(world: World, tmp_path: Path) -> None:
    seed_pack(world)
    gate = registry_launch_gate(write_registry(tmp_path / "gates.yaml", "open"))
    campaign = world.campaign()
    with pytest.raises(ActionBlocked):
        start_campaign(world.api, world.tenant, campaign, gate, now=NOON)

    world.consent()
    active = world.active()
    contact = world.contact(active, world.appointment())
    with pytest.raises(ActionBlocked):
        run_dial(
            world.jobs, world.telephony, world.tenant, contact, 1, NOON, gate,
            token_secret=TOKEN_SECRET,
        )
    assert world.telephony.dials == []
    assert world.contact_row(contact)[:2] == ("pending", 0)


def test_missing_registry_refuses(world: World, tmp_path: Path) -> None:
    seed_pack(world)
    gate = registry_launch_gate(tmp_path / "absent.yaml")
    with pytest.raises(LegalGatesUnavailable):
        start_campaign(world.api, world.tenant, world.campaign(), gate, now=NOON)


def test_tenant_without_a_pack_refuses(world: World, tmp_path: Path) -> None:
    gate = registry_launch_gate(write_registry(tmp_path / "gates.yaml", "closed"))
    with pytest.raises(LaunchBlocked):
        start_campaign(world.api, world.tenant, world.campaign(), gate, now=NOON)


def test_dial_job_under_open_gate_is_dead_and_calls_nobody(world: World, tmp_path: Path) -> None:
    seed_pack(world)
    gate = registry_launch_gate(write_registry(tmp_path / "gates.yaml", "open"))
    world.consent()
    contact = world.contact(world.active(), world.appointment())
    dial_job(world, contact)
    with world.admin() as admin:
        admin.execute("UPDATE jobs SET status = 'ready', lease_token = NULL WHERE kind = %s",
                      (DIAL_KIND,))
    handlers = build_handlers(
        make_conninfo(world.db, user="app_jobs"), world.telephony, clock=lambda: NOON, gate=gate,
        token_secret=TOKEN_SECRET,
    )
    worker.run_once(world.jobs, make_conninfo(world.db, user="app_jobs"), "w1", handlers)
    with world.admin() as admin:
        assert scalar(admin, "SELECT status FROM jobs WHERE kind = %s", DIAL_KIND) == "dead"
    assert world.telephony.dials == []


def test_default_handlers_use_the_real_registry(world: World) -> None:
    """Until LG-3 and LG-4 are closed, nothing can dial with default wiring."""
    seed_pack(world)
    world.consent()
    contact = world.contact(world.active(), world.appointment())
    dial_job(world, contact)
    with world.admin() as admin:
        admin.execute("UPDATE jobs SET status = 'ready', lease_token = NULL WHERE kind = %s",
                      (DIAL_KIND,))
    handlers = build_handlers(
        make_conninfo(world.db, user="app_jobs"), world.telephony, clock=lambda: NOON,
        token_secret=TOKEN_SECRET,
    )
    worker.run_once(world.jobs, make_conninfo(world.db, user="app_jobs"), "w1", handlers)
    assert world.telephony.dials == []


# --- a dialed call is recognised as the service call it is


def test_dialed_call_runs_as_a_service_call(world: World) -> None:
    world.consent()
    contact = world.contact(world.active(), world.appointment())
    with world.admin() as admin:
        pack = load_pack(Path(__file__).parents[2] / "packs" / "reference")
        admin.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES (%s, %s, %s, %s, 'passed') ON CONFLICT DO NOTHING",
            (pack.id, pack.version, Jsonb(pack.model_dump(mode="json")), manifest_digest(pack)),
        )
        admin.execute(
            "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version) "
            "VALUES (%s, %s, %s)",
            (world.tenant, pack.id, pack.version),
        )
    assert world.dial(contact) == "dial"
    attempt = attempt_id_of(world, contact)
    assert len(world.telephony.call_tokens) == 1

    async def answer() -> dict[str, Any]:
        with ConnectionPool(
            make_conninfo(world.db, user="app_api"), min_size=1, max_size=2,
            kwargs={"autocommit": True},
        ) as pool:
            client = ApiClient(world.db, pool, TOKEN_SECRET)
            await client.registry.heartbeat("w1", 6)
            response = await client.post(
                {
                    "event": "call.started",
                    "event_id": "ev-out-1",
                    "call_id": "provider-out-1",
                    "to": PHONE,
                    "from": OWN_NUMBER,
                    "started_at": datetime.now(UTC).isoformat(),
                    "call_token": world.telephony.call_tokens[0],
                }
            )
        body: dict[str, Any] = response.json()
        return body

    body = asyncio.run(answer())

    assert body["action"] == "connect"
    claims = verify_media_token(TOKEN_SECRET, body["token"])
    assert claims.attempt_id == attempt
    ref = _claims_ref(claims)
    assert (ref.tenant_id, ref.location_id) == (world.tenant, world.location)
    with ConnectionPool(
        make_conninfo(world.db, user="app_voice"), min_size=1, max_size=2,
        kwargs={"autocommit": True},
    ) as voice_pool:
        dialog = load_call_dialog(
            world.voice, ref.tenant_id, ref.call_id, "Europe/Moscow", ref=ref, pool=voice_pool
        )
    assert dialog.service_call
    assert dialog.guard("Сегодня у нас скидка на всё.") == ""
    assert dialog.plan("Больше не беспокойте").opt_out


def test_inbound_call_stays_a_regular_call(world: World) -> None:
    async def answer() -> dict[str, Any]:
        with ConnectionPool(
            make_conninfo(world.db, user="app_api"), min_size=1, max_size=2,
            kwargs={"autocommit": True},
        ) as pool:
            client = ApiClient(world.db, pool, TOKEN_SECRET)
            await client.registry.heartbeat("w1", 6)
            response = await client.post(
                {
                    "event": "call.started",
                    "event_id": "ev-in-1",
                    "call_id": "provider-in-1",
                    "to": OWN_NUMBER,
                    "from": PHONE,
                    "started_at": datetime.now(UTC).isoformat(),
                }
            )
        body: dict[str, Any] = response.json()
        return body

    body = asyncio.run(answer())
    assert body["action"] == "connect"
    assert verify_media_token(TOKEN_SECRET, body["token"]).attempt_id is None


def test_dialed_call_end_is_recorded_after_the_token_expired(world: World) -> None:
    world.consent()
    contact = world.contact(world.active(), world.appointment())
    assert world.dial(contact) == "dial"
    token = world.telephony.call_tokens[0]
    claims = verify_attempt_token(TOKEN_SECRET, token)

    async def run() -> None:
        with ConnectionPool(
            make_conninfo(world.db, user="app_api"), min_size=1, max_size=2,
            kwargs={"autocommit": True},
        ) as pool:
            client = ApiClient(world.db, pool, TOKEN_SECRET)
            await client.registry.heartbeat("w1", 6)
            started = await client.post(
                {
                    "event": "call.started",
                    "event_id": "ev-end-1",
                    "call_id": "provider-end-1",
                    "to": PHONE,
                    "from": OWN_NUMBER,
                    "started_at": datetime.now(UTC).isoformat(),
                    "call_token": token,
                }
            )
            assert started.json()["action"] == "connect"
            # `to` is the subscriber: only the token can route this event to the tenant.
            with patch("core.providers.media.time.time", return_value=claims.expires_at + 600):
                ended = await client.post(
                    {
                        "event": "call.ended",
                        "event_id": "ev-end-2",
                        "call_id": "provider-end-1",
                        "to": PHONE,
                        "call_token": token,
                    }
                )
            assert ended.json() == {"action": "ack"}

    asyncio.run(run())
    with world.admin() as admin:
        row = admin.execute(
            "SELECT telephony_ended_at IS NOT NULL FROM calls WHERE id = %s",
            (call_uuid("provider-end-1"),),
        ).fetchone()
    assert row == (True,)


def test_forged_call_token_is_refused(world: World) -> None:
    async def answer() -> dict[str, Any]:
        with ConnectionPool(
            make_conninfo(world.db, user="app_api"), min_size=1, max_size=2,
            kwargs={"autocommit": True},
        ) as pool:
            client = ApiClient(world.db, pool, TOKEN_SECRET)
            await client.registry.heartbeat("w1", 6)
            response = await client.post(
                {
                    "event": "call.started",
                    "event_id": "ev-bad-1",
                    "call_id": "provider-bad-1",
                    "to": PHONE,
                    "from": OWN_NUMBER,
                    "started_at": datetime.now(UTC).isoformat(),
                    "call_token": "forged.token",
                }
            )
        body: dict[str, Any] = response.json()
        return body

    body = asyncio.run(answer())
    assert body == {"action": "hangup", "reason": "invalid_call_token"}


# --- a failed hangup does not leave the attempt open


def test_failed_hangup_still_stores_the_refusal_and_closes_the_attempt(world: World) -> None:
    contact = world.ready_contact()
    assert world.dial(contact) == "dial"

    class BrokenHangup(FakeOutboundTelephony):
        async def hangup(self, call_id: str) -> None:
            raise ProviderError("hangup")

    with pytest.raises(ProviderError):
        asyncio.run(
            opt_out_during_call(
                world.voice, BrokenHangup(), world.tenant, attempt_id_of(world, contact), "c1"
            )
        )
    with world.admin() as admin:
        assert scalar(admin, "SELECT count(*) FROM suppression WHERE phone = %s", PHONE) == 1
    assert world.attempts(contact)[0][2] is not None


# --- an automatic request is no basis for a call (ADR-0005)


def test_automatic_request_is_not_a_source(world: World) -> None:
    campaign = world.campaign(CampaignKind.CALLBACK)
    source = world.caller_request(kind="callback")
    with pytest.raises(OutboundRejected):
        load_contacts(world.api, world.tenant, campaign, [source])


def test_caller_request_is_a_source(world: World) -> None:
    campaign = world.campaign(CampaignKind.CALLBACK)
    assert load_contacts(world.api, world.tenant, campaign, [world.caller_request()]) == 1


# --- an unreadable legal registry stops dialing but not the campaign


def test_unreadable_registry_keeps_the_tick_chain(world: World, tmp_path: Path) -> None:
    seed_pack(world)
    world.consent()
    world.contact(world.active(), world.appointment())
    gate = registry_launch_gate(tmp_path / "absent.yaml")
    handlers = build_handlers(
        make_conninfo(world.db, user="app_jobs"), world.telephony, clock=lambda: NOON, gate=gate,
        token_secret=TOKEN_SECRET,
    )
    with world.admin() as admin:
        admin.execute("UPDATE jobs SET run_at = now() WHERE kind = %s", (TICK_KIND,))
    assert worker.run_once(world.jobs, make_conninfo(world.db, user="app_jobs"), "w1", handlers) > 0
    assert world.telephony.dials == []
    with world.admin() as admin:
        statuses = admin.execute(
            "SELECT status, count(*) FROM jobs WHERE kind = %s GROUP BY status", (TICK_KIND,)
        ).fetchall()
        assert dict(statuses) == {"done": 1, "ready": 1}
        assert scalar(admin, "SELECT count(*) FROM jobs WHERE kind = %s", DIAL_KIND) == 0


def test_unreadable_registry_retries_the_dial_and_calls_nobody(
    world: World, tmp_path: Path
) -> None:
    seed_pack(world)
    gate = registry_launch_gate(tmp_path / "absent.yaml")
    world.consent()
    contact = world.contact(world.active(), world.appointment())
    dial_job(world, contact)
    with world.admin() as admin:
        admin.execute("UPDATE jobs SET status = 'ready', lease_token = NULL WHERE kind = %s",
                      (DIAL_KIND,))
    handlers = build_handlers(
        make_conninfo(world.db, user="app_jobs"), world.telephony, clock=lambda: NOON, gate=gate,
        token_secret=TOKEN_SECRET,
    )
    worker.run_once(world.jobs, make_conninfo(world.db, user="app_jobs"), "w1", handlers)
    with world.admin() as admin:
        assert scalar(admin, "SELECT status FROM jobs WHERE kind = %s", DIAL_KIND) == "ready"
    assert world.telephony.dials == []
    assert world.contact_row(contact)[:2] == ("pending", 0)


# --- retention of what dialing stored


def test_retention_erases_outbound_numbers_and_webhook_bodies(world: World) -> None:
    old = world.ready_contact("a1", PHONE)
    recent = world.ready_contact("a2", OTHER_PHONE)
    assert world.dial(old) == "dial"
    assert world.dial(recent) == "dial"
    sweep = NOON + timedelta(days=100)
    with world.admin() as admin:
        admin.execute(
            "UPDATE dial_attempts SET started_at = %s WHERE campaign_contact_id = %s",
            (sweep - timedelta(days=5), recent),
        )
        for event, age in (("old", 95), ("new", 5)):
            admin.execute(
                "INSERT INTO webhook_inbox (tenant_id, provider, event_id, payload, received_at) "
                "VALUES (%s, 'telephony', %s, %s, %s)",
                (
                    world.tenant, event, Jsonb({"from": "+70000000555"}),
                    sweep - timedelta(days=age),
                ),
            )
        consents = scalar(admin, "SELECT count(*) FROM consents")

    sweep_tenant(world.jobs, world.tenant, retention.TARGETS, sweep)

    with world.admin() as admin:
        assert scalar(admin, "SELECT count(*) FROM dial_attempts") == 1
        contacts = admin.execute("SELECT id FROM campaign_contacts").fetchall()
        assert [row[0] for row in contacts] == [recent]
        assert dict(admin.execute("SELECT event_id, payload FROM webhook_inbox").fetchall()) == {
            "old": {},
            "new": {"from": "+70000000555"},
        }
        assert scalar(admin, "SELECT count(*) FROM consents") == consents
