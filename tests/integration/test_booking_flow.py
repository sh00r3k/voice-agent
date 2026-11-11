from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.guardrail.facts import FactKind, is_fresh
from core.integrations import booking as booking_module
from core.integrations import cache
from core.integrations.booking import (
    DEFAULT_SETTINGS,
    BookingSettings,
    book,
    cancel,
    enqueue_booking,
    file_request,
    may_book_manually,
    reschedule,
)
from core.integrations.credentials import CredentialCipher, load_credential, store_credential
from core.integrations.errors import ConfirmationRequired
from core.integrations.facts import CacheFactSource
from core.integrations.fake import FakeAdapter
from core.integrations.jobs import (
    SYNC_APPOINTMENTS_KIND,
    SYNC_SLOTS_KIND,
    SyncSettings,
    build_handlers,
)
from core.integrations.manual import apply_manual_schedule, parse_manual_csv
from core.integrations.models import (
    Appointment,
    BookingResult,
    Contact,
    Outcome,
    Proposal,
    Service,
    Slot,
    confirm,
)
from core.jobs import queue, worker

pytestmark = pytest.mark.integration

NOW = datetime(2030, 3, 1, 9, 0, tzinfo=UTC)
START = NOW + timedelta(days=2)
PHONE = "+70000000001"
CONTACT = Contact(name="Тест Тестов", phone=PHONE)
FAST = BookingSettings(write_timeout=0.05, reconcile_rounds=3)


def make_slot(slot_id: str = "s1", offset_hours: int = 0) -> Slot:
    start = START + timedelta(hours=offset_hours)
    return Slot(
        slot_id=slot_id,
        service_id="svc",
        location_id="loc",
        resource_id="res",
        starts_at=start,
        ends_at=start + timedelta(minutes=30),
    )


def proposal(slot: Slot | None = None) -> Proposal:
    return Proposal(
        service_name="Приём", location_name="Центр", slot=slot or make_slot(), contact=CONTACT
    )


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def connect(db: str) -> Iterator[Callable[[str], psycopg.Connection]]:
    opened: list[psycopg.Connection] = []

    def open_as(role: str) -> psycopg.Connection:
        connection = psycopg.connect(make_conninfo(db, user=role), autocommit=True)
        opened.append(connection)
        return connection

    yield open_as
    for connection in opened:
        connection.close()


@pytest.fixture
def voice(connect: Callable[[str], psycopg.Connection]) -> psycopg.Connection:
    return connect("app_voice")


@pytest.fixture
def jobs(connect: Callable[[str], psycopg.Connection]) -> psycopg.Connection:
    return connect("app_jobs")


@pytest.fixture
def jobs_url(db: str) -> str:
    return make_conninfo(db, user="app_jobs")


def add_tenant(db: str, name: str = "a") -> UUID:
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "INSERT INTO tenants (name) VALUES (%s) RETURNING id", (name,)
        ).fetchone()
    assert row is not None
    return UUID(str(row[0]))


@pytest.fixture
def tenant(db: str) -> UUID:
    return add_tenant(db)


def seed_slots(jobs: psycopg.Connection, tenant: UUID, *slots: Slot) -> None:
    with tenant_transaction(jobs, tenant):
        cache.replace_slots(jobs, tenant, "fake", list(slots), NOW)


def handlers(
    fake: FakeAdapter | None, settings: BookingSettings = FAST
) -> dict[str, worker.Handler]:
    return build_handlers(lambda _c, _t, _p: fake, booking=settings, clock=lambda: NOW)


def drain(db: str, jobs: psycopg.Connection, url: str, table: dict[str, worker.Handler]) -> int:
    """Run every queued job immediately, including follow-ups, and return how many ran."""
    total = 0
    for _ in range(50):
        with psycopg.connect(db, autocommit=True) as admin:
            admin.execute("UPDATE jobs SET run_at = now() WHERE status = 'ready'")
        ran = worker.run_once(jobs, url, "w", table)
        if not ran:
            return total
        total += ran
    raise AssertionError("queue did not drain")


def one(db: str, query: str) -> tuple[object, ...]:
    with psycopg.connect(db) as admin:
        row = admin.execute(query.encode()).fetchone()
    assert row is not None
    return tuple(row)


def book_one(
    voice: psycopg.Connection,
    tenant: UUID,
    fake: FakeAdapter | None,
    *,
    call_id: UUID | None = None,
    slot: Slot | None = None,
    settings: BookingSettings = FAST,
) -> BookingResult:
    chosen = proposal(slot)
    return book(
        voice, tenant, call_id or uuid4(), chosen, confirm(chosen), fake, now=NOW,
        settings=settings,
    )


def test_confirmed_only_with_identifier_from_the_system(
    voice: psycopg.Connection, tenant: UUID
) -> None:
    fake = FakeAdapter()

    result = book_one(voice, tenant, fake)

    assert result.outcome is Outcome.CONFIRMED
    assert result.may_say_booked
    assert result.external_id in fake.appointments


def test_repeated_operation_does_not_write_twice(voice: psycopg.Connection, tenant: UUID) -> None:
    fake = FakeAdapter()
    call_id = uuid4()

    first = book_one(voice, tenant, fake, call_id=call_id)
    second = book_one(voice, tenant, fake, call_id=call_id)

    assert fake.create_calls == 1
    assert second.external_id == first.external_id


def test_race_for_a_slot_gives_exactly_one_booking(
    tenant: UUID, connect: Callable[[str], psycopg.Connection]
) -> None:
    fake = FakeAdapter()
    results: list[BookingResult] = []
    barrier = threading.Barrier(8)

    def caller() -> None:
        connection = connect("app_voice")
        barrier.wait()
        results.append(book_one(connection, tenant, fake))

    threads = [threading.Thread(target=caller) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    outcomes = sorted(result.outcome.value for result in results)
    assert outcomes == ["confirmed"] + ["slot_taken"] * 7
    assert len(fake.appointments) == 1


def test_concurrent_repeats_of_one_operation_write_once(
    tenant: UUID, connect: Callable[[str], psycopg.Connection]
) -> None:
    fake = FakeAdapter()
    call_id = uuid4()
    barrier = threading.Barrier(8)

    def caller() -> None:
        connection = connect("app_voice")
        barrier.wait()
        book_one(connection, tenant, fake, call_id=call_id)

    threads = [threading.Thread(target=caller) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert fake.create_calls == 1
    assert len(fake.appointments) == 1


def test_taken_slot_is_not_offered_again(
    voice: psycopg.Connection, jobs: psycopg.Connection, tenant: UUID
) -> None:
    taken, free = make_slot("s1"), make_slot("s2", offset_hours=1)
    seed_slots(jobs, tenant, taken, free)
    fake = FakeAdapter()
    book_one(voice, tenant, fake, slot=taken)

    result = book_one(voice, tenant, fake, slot=taken)
    offer = cache.offer_slots(
        voice, tenant, "fake", "svc", "loc", max_age=timedelta(minutes=5), now=NOW
    )

    assert result.outcome is Outcome.SLOT_TAKEN
    assert not result.may_say_booked
    assert [slot.slot_id for slot in offer.slots] == ["s2"]


def test_timeout_is_unknown_and_blocks_manual_booking(
    db: str, voice: psycopg.Connection, tenant: UUID
) -> None:
    fake = FakeAdapter()
    fake.faults.append("hang")

    result = book_one(voice, tenant, fake)
    fake.release_hang.set()

    assert result.outcome is Outcome.UNKNOWN
    assert not result.may_say_booked
    assert result.request_id is not None
    assert not may_book_manually(voice, tenant, result.request_id)
    assert one(db, "SELECT status FROM booking_requests") == ("awaiting_reconcile",)


def test_lost_response_is_found_by_reconcile_without_second_write(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    fake.faults.append("lost_response")
    result = book_one(voice, tenant, fake)
    assert result.outcome is Outcome.UNKNOWN

    drain(db, jobs, jobs_url, handlers(fake))

    assert fake.create_calls == 1
    assert len(fake.appointments) == 1
    external_id = next(iter(fake.appointments))
    assert one(db, "SELECT status, external_id FROM bookings") == ("confirmed", external_id)
    assert one(db, "SELECT status, external_id FROM booking_requests") == ("closed", external_id)


def test_reconcile_catches_a_write_that_lands_late(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter(supports_idempotency=False)
    fake.faults.append("late_create")
    book_one(voice, tenant, fake)
    table = handlers(fake, replace(FAST, reconcile_rounds=5))

    with psycopg.connect(db, autocommit=True) as admin:
        admin.execute("UPDATE jobs SET run_at = now() WHERE status = 'ready'")
    worker.run_once(jobs, jobs_url, "w", table)
    assert one(db, "SELECT status FROM bookings") == ("unknown",)

    fake.apply_late()
    drain(db, jobs, jobs_url, table)

    assert one(db, "SELECT status FROM bookings") == ("confirmed",)
    assert fake.create_calls == 1


def test_miss_opens_the_request_only_after_all_rounds(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    fake.faults.append("timeout_not_created")
    result = book_one(voice, tenant, fake)
    assert result.request_id is not None

    ran = drain(db, jobs, jobs_url, handlers(fake))

    assert ran == 3
    assert fake.search_calls == 3
    assert one(db, "SELECT status FROM bookings") == ("not_found",)
    assert one(db, "SELECT status, outcome FROM booking_requests") == ("open", "not_found")
    assert may_book_manually(voice, tenant, result.request_id)


def test_failed_search_is_unresolved_not_a_miss(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    fake.faults.append("timeout_not_created")
    fake.search_fails = True
    book_one(voice, tenant, fake)

    drain(db, jobs, jobs_url, handlers(fake))

    assert one(db, "SELECT status FROM bookings") == ("unresolved",)
    assert one(db, "SELECT status, outcome FROM booking_requests") == ("open", "unresolved")


class _Crash(BaseException):
    """Stands in for the process dying between the external write and recording it."""


def test_crash_after_write_is_resolved_by_committed_reconcile(
    db: str,
    voice: psycopg.Connection,
    jobs: psycopg.Connection,
    jobs_url: str,
    tenant: UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeAdapter()

    def write_then_die(*args: object, **_kwargs: object) -> None:
        row = args[1]
        fake.create_appointment(row.slot, row.contact, row.idempotency_key, 3.0)  # type: ignore[attr-defined]
        raise _Crash

    monkeypatch.setattr(booking_module, "attempt_write", write_then_die)
    with pytest.raises(_Crash):
        book_one(voice, tenant, fake)
    assert one(db, "SELECT status FROM bookings") == ("pending",)

    drain(db, jobs, jobs_url, handlers(fake))

    assert one(db, "SELECT status FROM bookings") == ("confirmed",)
    assert fake.create_calls == 1


def test_crash_before_any_write_ends_with_the_administrator(
    db: str,
    voice: psycopg.Connection,
    jobs: psycopg.Connection,
    jobs_url: str,
    tenant: UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeAdapter()

    def die(*_args: object, **_kwargs: object) -> None:
        raise _Crash

    monkeypatch.setattr(booking_module, "attempt_write", die)
    with pytest.raises(_Crash):
        book_one(voice, tenant, fake)

    drain(db, jobs, jobs_url, handlers(fake))

    assert one(db, "SELECT status, outcome FROM booking_requests") == ("open", "not_found")
    assert fake.create_calls == 0


def queue_create(voice: psycopg.Connection, tenant: UUID) -> None:
    chosen = proposal()
    enqueue_booking(voice, tenant, uuid4(), chosen, confirm(chosen), "fake")


def fail_completion_once(monkeypatch: pytest.MonkeyPatch) -> None:
    original = queue.complete
    state = {"failed": False}

    def flaky(conn: psycopg.Connection, job: queue.Job) -> None:
        if not state["failed"]:
            state["failed"] = True
            raise RuntimeError("crash after write")
        original(conn, job)

    monkeypatch.setattr(queue, "complete", flaky)


@pytest.mark.parametrize("idempotent", [True, False])
def test_redelivery_after_successful_write_creates_no_second_appointment(
    db: str,
    voice: psycopg.Connection,
    jobs: psycopg.Connection,
    jobs_url: str,
    tenant: UUID,
    monkeypatch: pytest.MonkeyPatch,
    idempotent: bool,
) -> None:
    fake = FakeAdapter(supports_idempotency=idempotent)
    queue_create(voice, tenant)
    fail_completion_once(monkeypatch)

    drain(db, jobs, jobs_url, handlers(fake))

    assert len(fake.appointments) == 1
    assert one(db, "SELECT status FROM bookings") == ("confirmed",)
    assert one(db, "SELECT attempts FROM jobs WHERE kind = 'booking.create'") == (2,)
    assert fake.create_calls == (2 if idempotent else 1)


def test_redelivery_without_idempotency_never_blindly_rewrites(
    db: str,
    voice: psycopg.Connection,
    jobs: psycopg.Connection,
    jobs_url: str,
    tenant: UUID,
) -> None:
    fake = FakeAdapter(supports_idempotency=False)
    queue_create(voice, tenant)
    with psycopg.connect(db, autocommit=True) as admin:
        admin.execute("UPDATE jobs SET attempts = 1 WHERE kind = 'booking.create'")

    drain(db, jobs, jobs_url, handlers(fake))

    assert fake.create_calls == 0
    assert one(db, "SELECT status FROM bookings") == ("not_found",)


def test_duplicate_reconcile_delivery_is_harmless(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    fake.faults.append("lost_response")
    book_one(voice, tenant, fake)
    with psycopg.connect(db, autocommit=True) as admin:
        admin.execute(
            "INSERT INTO jobs (tenant_id, kind, payload) "
            "SELECT tenant_id, kind, payload FROM jobs WHERE kind = 'booking.reconcile'"
        )

    drain(db, jobs, jobs_url, handlers(fake))

    assert one(db, "SELECT count(*) FROM booking_requests WHERE status = 'closed'") == (1,)
    assert one(db, "SELECT status FROM bookings") == ("confirmed",)


def test_late_live_result_cannot_undo_a_reconciled_booking(
    db: str, voice: psycopg.Connection, tenant: UUID
) -> None:
    fake = FakeAdapter()
    book_one(voice, tenant, fake)
    with tenant_transaction(voice, tenant):
        row = voice.execute("SELECT id FROM bookings").fetchone()
        assert row is not None
        loaded = booking_module.load_booking(voice, UUID(str(row[0])))
    assert loaded is not None

    result = booking_module.settle(
        voice, loaded, booking_module.Attempt("failed"), FAST, NOW
    )

    assert result.outcome is Outcome.CONFIRMED
    assert one(db, "SELECT status FROM bookings") == ("confirmed",)
    assert one(db, "SELECT count(*) FROM booking_requests") == (0,)


def test_cancel_for_another_callers_phone_searches_the_appointments_owner(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    original = book_one(voice, tenant, fake)
    assert original.external_id is not None
    target = fake.appointments[original.external_id]
    fake.faults.append("timeout_not_created")
    relative = Contact(name="Родственник", phone="+70000000002")

    cancel(voice, tenant, uuid4(), target, relative, fake, now=NOW, settings=FAST)
    drain(db, jobs, jobs_url, handlers(fake))

    assert one(db, "SELECT status FROM bookings WHERE operation = 'cancel'") == ("not_found",)


def test_changed_details_need_a_new_confirmation(voice: psycopg.Connection, tenant: UUID) -> None:
    fake = FakeAdapter()
    first, corrected = proposal(make_slot("s1")), proposal(make_slot("s2", offset_hours=24))
    agreed_to_first = confirm(first)

    with pytest.raises(ConfirmationRequired):
        book(voice, tenant, uuid4(), corrected, agreed_to_first, fake, now=NOW)
    assert fake.create_calls == 0

    result = book(voice, tenant, uuid4(), corrected, confirm(corrected), fake, now=NOW)

    assert result.outcome is Outcome.CONFIRMED
    assert [a.starts_at for a in fake.appointments.values()] == [corrected.slot.starts_at]


def test_booking_inside_a_transaction_is_refused(voice: psycopg.Connection, tenant: UUID) -> None:
    with tenant_transaction(voice, tenant), pytest.raises(RuntimeError):
        book_one(voice, tenant, FakeAdapter())


def test_unavailable_integration_files_a_visible_request(
    voice: psycopg.Connection, connect: Callable[[str], psycopg.Connection], tenant: UUID
) -> None:
    call_id = uuid4()

    result = book_one(voice, tenant, None, call_id=call_id)
    repeat = book_one(voice, tenant, None, call_id=call_id)

    assert result.outcome is Outcome.REQUEST_FILED
    assert not result.may_say_booked
    assert repeat.request_id == result.request_id
    api = connect("app_api")
    with tenant_transaction(api, tenant):
        rows = api.execute("SELECT contact_phone, topic, status FROM booking_requests").fetchall()
    assert rows == [(PHONE, "booking.create", "open")]
    assert result.request_id is not None
    assert may_book_manually(api, tenant, result.request_id)


def test_definite_outage_files_an_open_request(voice: psycopg.Connection, tenant: UUID) -> None:
    fake = FakeAdapter()
    fake.faults.append("unavailable")

    result = book_one(voice, tenant, fake)

    assert result.outcome is Outcome.REQUEST_FILED
    assert result.request_id is not None
    assert may_book_manually(voice, tenant, result.request_id)


@pytest.mark.parametrize("synced_minutes_ago", [None, 11])
def test_stale_or_never_synced_schedule_offers_nothing(
    voice: psycopg.Connection,
    jobs: psycopg.Connection,
    tenant: UUID,
    synced_minutes_ago: int | None,
) -> None:
    if synced_minutes_ago is not None:
        with tenant_transaction(jobs, tenant):
            cache.replace_slots(
                jobs, tenant, "fake", [make_slot()],
                NOW - timedelta(minutes=synced_minutes_ago),
            )

    offer = cache.offer_slots(
        voice, tenant, "fake", "svc", "loc", max_age=timedelta(minutes=10), now=NOW
    )

    assert offer.slots == ()
    assert not offer.fresh


def test_fresh_schedule_offers_future_slots_only(
    voice: psycopg.Connection, jobs: psycopg.Connection, tenant: UUID
) -> None:
    past = Slot(
        slot_id="old",
        service_id="svc",
        location_id="loc",
        resource_id="res",
        starts_at=NOW - timedelta(hours=1),
        ends_at=NOW - timedelta(minutes=30),
    )
    seed_slots(jobs, tenant, past, make_slot("s1"))

    offer = cache.offer_slots(
        voice, tenant, "fake", "svc", "loc", max_age=timedelta(minutes=10), now=NOW
    )

    assert offer.fresh and offer.synced_at == NOW
    assert [slot.slot_id for slot in offer.slots] == ["s1"]


def test_stale_catalog_returns_nothing(
    voice: psycopg.Connection, jobs: psycopg.Connection, tenant: UUID
) -> None:
    service = Service(service_id="s", location_id="l", name="Приём", duration_minutes=30)
    with tenant_transaction(jobs, tenant):
        cache.replace_catalog(jobs, tenant, "fake", [service], NOW - timedelta(hours=2))

    stale = cache.read_catalog(voice, tenant, "fake", max_age=timedelta(hours=1), now=NOW)
    fresh = cache.read_catalog(voice, tenant, "fake", max_age=timedelta(hours=3), now=NOW)

    assert stale.services == () and not stale.fresh
    assert fresh.services == (service,)


def test_slot_sync_job_refreshes_and_schedules_next_run(
    db: str, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    fake.slots = [make_slot()]
    with tenant_transaction(jobs, tenant):
        queue.enqueue(jobs, tenant, SYNC_SLOTS_KIND, {"provider": "fake"})

    worker.run_once(jobs, jobs_url, "w", handlers(fake))

    assert one(db, "SELECT count(*) FROM slots_cache") == (1,)
    assert one(db, "SELECT synced_at FROM integration_sync_state WHERE scope = 'slots'") == (NOW,)
    assert one(db, "SELECT count(*) FROM jobs WHERE status = 'ready'") == (1,)


def test_failed_sync_keeps_old_freshness_date(
    db: str, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    seed_slots(jobs, tenant, make_slot())
    fake = FakeAdapter()

    def broken(_start: datetime, _end: datetime) -> list[Slot]:
        raise RuntimeError("down")

    fake.list_slots = broken  # type: ignore[method-assign]
    table = build_handlers(lambda _c, _t, _p: fake, clock=lambda: NOW + timedelta(hours=1))
    with tenant_transaction(jobs, tenant):
        queue.enqueue(jobs, tenant, SYNC_SLOTS_KIND, {"provider": "fake"})

    worker.run_once(jobs, jobs_url, "w", table)

    assert one(db, "SELECT synced_at FROM integration_sync_state") == (NOW,)


def appointment(external_id: str, offset_days: int) -> Appointment:
    return Appointment(
        external_id=external_id,
        contact_phone=PHONE,
        service_id="svc",
        location_id="loc",
        starts_at=NOW + timedelta(days=offset_days),
    )


def test_appointment_missing_from_sync_is_cancelled_with_source_kept(
    db: str, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    keep, gone = appointment("keep", 1), appointment("gone", 2)
    fake.appointments = {"keep": keep, "gone": gone}
    table = build_handlers(
        lambda _c, _t, _p: fake,
        sync=SyncSettings(horizon=timedelta(days=7)),
        clock=lambda: NOW,
    )

    def sync() -> None:
        with tenant_transaction(jobs, tenant):
            queue.enqueue(jobs, tenant, SYNC_APPOINTMENTS_KIND, {"provider": "fake"})
        worker.run_once(jobs, jobs_url, "w", table)

    sync()
    assert one(db, "SELECT count(*), min(source) FROM appointments_cache") == (2, "fake")
    del fake.appointments["gone"]
    with psycopg.connect(db, autocommit=True) as admin:
        admin.execute("DELETE FROM jobs")
    sync()

    assert one(db, "SELECT status FROM appointments_cache WHERE external_id = 'gone'") == (
        "cancelled",
    )
    assert one(db, "SELECT status FROM appointments_cache WHERE external_id = 'keep'") == (
        "active",
    )


def test_sync_does_not_touch_appointments_outside_its_window(
    db: str, jobs: psycopg.Connection, tenant: UUID
) -> None:
    far = appointment("far", 30)
    with tenant_transaction(jobs, tenant):
        cache.sync_appointments(jobs, tenant, "fake", [far], NOW, NOW + timedelta(days=60), NOW)
        cache.sync_appointments(jobs, tenant, "fake", [], NOW, NOW + timedelta(days=7), NOW)

    assert one(db, "SELECT status FROM appointments_cache") == ("active",)


def test_reschedule_lost_response_is_reconciled(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    original = book_one(voice, tenant, fake)
    assert original.external_id is not None
    target = fake.appointments[original.external_id]
    moved = proposal(make_slot("s2", offset_hours=3))
    fake.faults.append("lost_response")

    result = reschedule(
        voice, tenant, uuid4(), target, moved, confirm(moved), fake, now=NOW, settings=FAST
    )
    drain(db, jobs, jobs_url, handlers(fake))

    assert result.outcome is Outcome.UNKNOWN
    assert one(db, "SELECT status FROM bookings WHERE operation = 'reschedule'") == ("confirmed",)
    assert fake.appointments[original.external_id].starts_at == moved.slot.starts_at


def test_cancel_lost_response_is_reconciled(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    original = book_one(voice, tenant, fake)
    assert original.external_id is not None
    target = fake.appointments[original.external_id]
    fake.faults.append("lost_response")

    result = cancel(voice, tenant, uuid4(), target, CONTACT, fake, now=NOW, settings=FAST)
    drain(db, jobs, jobs_url, handlers(fake))

    assert result.outcome is Outcome.UNKNOWN
    assert one(db, "SELECT status FROM bookings WHERE operation = 'cancel'") == ("confirmed",)


def test_cancel_not_applied_is_not_reported_as_done(
    db: str, voice: psycopg.Connection, jobs: psycopg.Connection, jobs_url: str, tenant: UUID
) -> None:
    fake = FakeAdapter()
    original = book_one(voice, tenant, fake)
    assert original.external_id is not None
    target = fake.appointments[original.external_id]
    fake.faults.append("timeout_not_created")

    cancel(voice, tenant, uuid4(), target, CONTACT, fake, now=NOW, settings=FAST)
    drain(db, jobs, jobs_url, handlers(fake))

    assert one(db, "SELECT status FROM bookings WHERE operation = 'cancel'") == ("not_found",)


def test_manual_upload_fills_caches_and_booking_becomes_a_request(
    db: str, connect: Callable[[str], psycopg.Connection], voice: psycopg.Connection, tenant: UUID
) -> None:
    text = (
        "service_id,service_name,location_id,resource_id,starts_at,ends_at,price_minor\n"
        f"svc,Приём,loc,res,{START.isoformat()},"
        f"{(START + timedelta(minutes=30)).isoformat()},150000\n"
    )
    apply_manual_schedule(connect("app_api"), tenant, parse_manual_csv(text), NOW)

    offer = cache.offer_slots(
        voice, tenant, "manual", "svc", "loc", max_age=timedelta(minutes=5), now=NOW
    )

    assert offer.fresh and len(offer.slots) == 1
    assert book_one(voice, tenant, None, slot=offer.slots[0]).outcome is Outcome.REQUEST_FILED
    assert one(db, "SELECT price_minor FROM catalog_cache") == (150000,)


TENANT_TABLES = (
    "integration_credentials",
    "integration_sync_state",
    "catalog_cache",
    "slots_cache",
    "appointments_cache",
    "bookings",
    "booking_requests",
)


def test_every_table_forces_rls_and_is_owned_by_app_owner(db: str) -> None:
    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT c.relname, c.relrowsecurity, c.relforcerowsecurity, r.rolname "
            "FROM pg_class c JOIN pg_roles r ON r.oid = c.relowner "
            "WHERE c.relname = ANY(%s)",
            (list(TENANT_TABLES),),
        ).fetchall()
    assert {row[0] for row in rows} == set(TENANT_TABLES)
    assert all(row[1] and row[2] and row[3] == "app_owner" for row in rows)


def test_other_tenant_and_no_context_see_nothing(
    db: str, voice: psycopg.Connection, tenant: UUID
) -> None:
    other = add_tenant(db, "b")
    book_one(voice, tenant, FakeAdapter())
    file_request(voice, tenant, uuid4(), CONTACT, "booking.create")

    for table in ("bookings", "booking_requests"):
        query = f"SELECT count(*) FROM {table}".encode()
        assert voice.execute(query).fetchone() == (0,)
        with tenant_transaction(voice, other):
            assert voice.execute(query).fetchone() == (0,)
        with tenant_transaction(voice, tenant):
            assert voice.execute(query).fetchone() == (1,)


def test_credentials_are_ciphertext_and_isolated(
    db: str, connect: Callable[[str], psycopg.Connection], jobs: psycopg.Connection, tenant: UUID
) -> None:
    cipher = CredentialCipher({"k1": bytes(range(32))}, "k1")
    store_credential(connect("app_api"), cipher, tenant, "medods", "synthetic-token")

    stored = one(db, "SELECT ciphertext FROM integration_credentials")[0]

    assert b"synthetic-token" not in bytes(stored)  # type: ignore[arg-type]
    assert load_credential(jobs, cipher, tenant, "medods") == "synthetic-token"


def test_no_personal_data_in_logs_on_failure_paths(
    db: str,
    voice: psycopg.Connection,
    jobs: psycopg.Connection,
    jobs_url: str,
    tenant: UUID,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake = FakeAdapter()
    fake.faults.append("timeout_not_created")
    caplog.set_level(logging.DEBUG)

    book_one(voice, tenant, fake)
    drain(db, jobs, jobs_url, handlers(fake))

    assert PHONE not in caplog.text
    assert "Тестов" not in caplog.text


def test_default_settings_keep_the_three_second_budget() -> None:
    assert DEFAULT_SETTINGS.write_timeout == 3.0
    assert DEFAULT_SETTINGS.reconcile_delay.total_seconds() > DEFAULT_SETTINGS.write_timeout


def fact_source(voice: psycopg.Connection, tenant: UUID) -> CacheFactSource:
    return CacheFactSource(
        voice,
        tenant,
        "fake",
        catalog_max_age=timedelta(hours=1),
        slots_max_age=timedelta(minutes=10),
        clock=lambda: NOW,
    )


def test_guardrail_facts_come_from_fresh_cache(
    voice: psycopg.Connection, jobs: psycopg.Connection, tenant: UUID
) -> None:
    service = Service(
        service_id="s", location_id="l", name="Приём", duration_minutes=30, price_minor=150050
    )
    with tenant_transaction(jobs, tenant):
        cache.replace_catalog(jobs, tenant, "fake", [service], NOW)
    seed_slots(jobs, tenant, make_slot())

    snapshot = fact_source(voice, tenant).snapshot()

    assert snapshot.slots == (START,)
    assert snapshot.services[0].price == Decimal("1500.50")
    assert is_fresh(snapshot, FactKind.PRICE, {FactKind.PRICE: timedelta(hours=1)}, NOW)
    limits = {FactKind.AVAILABILITY: timedelta(minutes=10)}
    assert is_fresh(snapshot, FactKind.AVAILABILITY, limits, NOW)


def test_guardrail_gets_no_facts_from_stale_cache(
    voice: psycopg.Connection, jobs: psycopg.Connection, tenant: UUID
) -> None:
    old = NOW - timedelta(hours=2)
    service = Service(service_id="s", location_id="l", name="Приём", duration_minutes=30)
    with tenant_transaction(jobs, tenant):
        cache.replace_catalog(jobs, tenant, "fake", [service], old)
        cache.replace_slots(jobs, tenant, "fake", [make_slot()], old)

    snapshot = fact_source(voice, tenant).snapshot()

    assert snapshot.slots is None
    assert snapshot.services == ()
    assert snapshot.fetched_at == {}


def test_empty_or_partial_sync_does_not_cancel(
    db: str, jobs: psycopg.Connection, tenant: UUID
) -> None:
    first, second = appointment("a1", 1), appointment("a2", 2)
    with tenant_transaction(jobs, tenant):
        cache.sync_appointments(jobs, tenant, "fake", [first, second], NOW, NOW + timedelta(days=7), NOW)  # noqa: E501
        cache.sync_appointments(jobs, tenant, "fake", [first], NOW, NOW + timedelta(days=7), NOW)
        cache.sync_appointments(jobs, tenant, "fake", [], NOW, NOW + timedelta(days=7), NOW, complete=True)  # noqa: E501

    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT external_id, status FROM appointments_cache ORDER BY external_id"
        ).fetchall()
    assert rows == [("a1", "active"), ("a2", "active")]


def test_complete_sync_cancels_the_absent_and_keeps_unknown_rows(
    db: str, jobs: psycopg.Connection, tenant: UUID
) -> None:
    first, second, third = appointment("a1", 1), appointment("a2", 2), appointment("a3", 3)
    with tenant_transaction(jobs, tenant):
        cache.sync_appointments(jobs, tenant, "fake", [first, second, third], NOW, NOW + timedelta(days=7), NOW)  # noqa: E501
        cache.sync_appointments(
            jobs, tenant, "fake", [first, third.model_copy(update={"status": "unknown"})],
            NOW, NOW + timedelta(days=7), NOW, complete=True,
        )  # fmt: skip

    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT external_id, status FROM appointments_cache ORDER BY external_id"
        ).fetchall()
    assert rows == [("a1", "active"), ("a2", "cancelled"), ("a3", "active")]
