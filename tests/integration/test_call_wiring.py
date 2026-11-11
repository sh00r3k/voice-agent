"""Joints between finishing a call, QA, billing, retention and the console, on real Postgres."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from voice_dialog import REFERENCE

from apps.console.pg_ports import PgPorts
from apps.voice.dialog import load_call_dialog
from apps.voice.store import CallRef, finish_call
from apps.worker.__main__ import call_ended_handler, registry, retention_handler
from apps.worker.sync import schedule_all
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.guardrail.models import Action, Hit
from core.integrations.jobs import SyncSettings
from core.jobs.queue import Job
from core.jobs.retention import RETENTION_KIND
from core.packs.loader import manifest_digest
from core.packs.repository import PackNotConfigured
from core.qa.call_source import PgCallSource
from core.qa.fakes import FakeQAModel
from core.qa.job import make_handler
from core.qa.store import QA_KIND
from integration.test_voice_schema import insert_call, seed

pytestmark = pytest.mark.integration
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)
TURNS = [
    {"role": "user", "text": "сколько стоит"},
    {"role": "assistant", "text": "Консультация стоит 2500 рублей."},
]
FACTS = [{"field": "price", "subject": "консультация", "value": "2500 ₽"}]


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def conn(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_voice"), autocommit=True) as voice:
        yield voice


@pytest.fixture
def jobs(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as connection:
        yield connection


def new_call(
    db: str, *, started: datetime | None = None, tenant: tuple[UUID, UUID] | None = None
) -> tuple[CallRef, UUID, UUID]:
    tenant_id, location = tenant or seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    with (
        psycopg.connect(make_conninfo(db, user="app_api"), autocommit=True) as api,
        tenant_transaction(api, tenant_id),
    ):
        call_id, started_at = insert_call(api, tenant_id, location, started)
    return CallRef(call_id, tenant_id, location, started_at), tenant_id, location


def job(kind: str, tenant: UUID, **payload: Any) -> Job:
    return Job(1, tenant, kind, payload, uuid4(), 1)


def admin_one(db: str, query: str, *params: Any) -> Any:
    with psycopg.connect(db) as admin:
        return admin.execute(query, params).fetchone()


def finish_transferred(
    conn: psycopg.Connection, ref: CallRef, ended: datetime, transferred: datetime
) -> None:
    finish_call(
        conn,
        ref,
        status="transferred",
        end_reason="transferred",
        transcript=TURNS,
        buffer_degraded=False,
        transfer_reason="caller_request",
        ended_at=ended,
        transferred_at=transferred,
        transfer_summary="Причина: caller_request. Абонент: сколько стоит",
        facts=FACTS,
        hits=[Hit("G-FACT", Action.REPLACE)],
    )


def test_finish_stores_transfer_details_enqueues_qa_and_journals_hits(
    db: str, conn: psycopg.Connection
) -> None:
    ref, _, _ = new_call(db)
    transferred = datetime.now(UTC)

    finish_transferred(conn, ref, transferred + timedelta(seconds=30), transferred)

    row = admin_one(
        db, "SELECT transferred_at, transfer_summary, facts FROM calls WHERE id = %s", ref.call_id
    )
    assert row[0] == transferred
    assert "caller_request" in row[1]
    assert row[2] == FACTS
    assert admin_one(
        db,
        "SELECT kind FROM jobs WHERE dedupe_key = %s AND kind = %s",
        f"qa:{ref.call_id}",
        QA_KIND,
    ) == (QA_KIND,)
    assert admin_one(db, "SELECT count(*) FROM guardrail_hits WHERE call_id = %s", ref.call_id) == (
        1,
    )


def test_call_without_speech_is_not_sent_to_qa(db: str, conn: psycopg.Connection) -> None:
    ref, _, _ = new_call(db)

    finish_call(
        conn, ref, status="dropped", end_reason="media_lost", transcript=[], buffer_degraded=False
    )

    assert admin_one(
        db, "SELECT count(*) FROM jobs WHERE dedupe_key = %s", f"qa:{ref.call_id}"
    ) == (0,)


def test_call_ended_bills_only_bot_time_and_is_redeliverable(
    db: str, conn: psycopg.Connection, jobs: psycopg.Connection
) -> None:
    started = datetime.now(UTC) - timedelta(minutes=5)
    ref, tenant, _ = new_call(db, started=started)
    finish_transferred(conn, ref, started + timedelta(minutes=2), started + timedelta(seconds=45))
    ended = job(
        "call.ended", tenant, call_id=str(ref.call_id), started_at=ref.started_at.isoformat()
    )

    with tenant_transaction(jobs, tenant):
        call_ended_handler(jobs, ended)
        call_ended_handler(jobs, ended)

    billed = admin_one(db, "SELECT bot_seconds FROM usage_minutes WHERE call_id = %s", ref.call_id)
    assert billed == (45,)


def test_call_source_reads_facts_booking_and_transfer(
    db: str, conn: psycopg.Connection, jobs: psycopg.Connection
) -> None:
    ref, tenant, _ = new_call(db)
    finish_transferred(conn, ref, datetime.now(UTC), datetime.now(UTC))
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO bookings (tenant_id, call_id, operation, idempotency_key, provider, "
            "slot_id, service_id, location_id, resource_id, starts_at, ends_at, contact_name, "
            "contact_phone, status, external_id) VALUES (%s, %s, 'create', %s, 'fake', 's', 'v', "
            "'l', 'r', now(), now(), 'Синтетика', '+79994445566', 'confirmed', 'x')",
            (tenant, ref.call_id, uuid4().hex),
        )

    with tenant_transaction(jobs, tenant):
        loaded = PgCallSource().load(jobs, ref.call_id)

    assert loaded is not None
    call, started = loaded
    assert started == ref.started_at
    assert [t.speaker for t in call.turns] == ["customer", "agent"]
    assert call.facts[0].value == "2500 ₽"
    assert call.booking_confirmed is True
    assert call.transferred is True


def test_call_source_does_not_see_another_tenants_call(
    db: str, conn: psycopg.Connection, jobs: psycopg.Connection
) -> None:
    ref, _, _ = new_call(db)
    finish_transferred(conn, ref, datetime.now(UTC), datetime.now(UTC))
    other, _ = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")

    with tenant_transaction(jobs, other):
        assert PgCallSource().load(jobs, ref.call_id) is None


def test_qa_handler_scores_a_finished_call(
    db: str, conn: psycopg.Connection, jobs: psycopg.Connection
) -> None:
    ref, tenant, _ = new_call(db)
    finish_transferred(conn, ref, datetime.now(UTC), datetime.now(UTC))
    from test_qa_pipeline import model

    handler = make_handler(PgCallSource(), model())
    with tenant_transaction(jobs, tenant):
        handler(jobs, job(QA_KIND, tenant, call_id=str(ref.call_id)))

    assert admin_one(db, "SELECT status FROM qa_results WHERE call_id = %s", ref.call_id) == (
        "scored",
    )


def test_retention_erases_personal_data_past_the_period(
    db: str, conn: psycopg.Connection, jobs: psycopg.Connection
) -> None:
    ids = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    tenant = ids[0]
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE tenants SET retention_days = 1 WHERE id = %s", (tenant,))
    old_time = datetime.now(UTC) - timedelta(days=10)
    old, _, _ = new_call(db, started=old_time, tenant=ids)
    fresh, _, _ = new_call(db, tenant=ids)
    with psycopg.connect(db) as admin:
        customer = admin.execute(
            "INSERT INTO customers (tenant_id, phone, created_at) VALUES (%s, '+79990001122', %s) "
            "RETURNING id",
            (tenant, old_time),
        ).fetchone()
        assert customer is not None
        kept_customer = admin.execute(
            "INSERT INTO customers (tenant_id, phone, created_at) VALUES (%s, '+79990003344', %s) "
            "RETURNING id",
            (tenant, old_time),
        ).fetchone()
        assert kept_customer is not None
        admin.execute("UPDATE calls SET customer_id = %s WHERE id = %s", (customer[0], old.call_id))
        admin.execute(
            "UPDATE calls SET customer_id = %s WHERE id = %s", (kept_customer[0], fresh.call_id)
        )
        booking = admin.execute(
            "INSERT INTO bookings (tenant_id, call_id, operation, idempotency_key, provider, "
            "slot_id, service_id, location_id, resource_id, starts_at, ends_at, contact_name, "
            "contact_phone, created_at) VALUES (%s, %s, 'create', 'k', 'fake', 's', 'v', 'l', 'r', "
            "now(), now(), 'Синтетика', '+79994445566', %s) RETURNING id",
            (tenant, old.call_id, old_time),
        ).fetchone()
        assert booking is not None
        admin.execute(
            "INSERT INTO booking_requests (tenant_id, call_id, dedupe_key, booking_id, "
            "contact_name, contact_phone, topic, status, created_at) VALUES "
            "(%s, %s, 'd', %s, 'Синтетика', '+79994445566', 't', 'open', %s)",
            (tenant, old.call_id, booking[0], old_time),
        )
        admin.execute(
            "INSERT INTO appointments_cache (tenant_id, provider, external_id, source, "
            "contact_phone, service_id, location_id, starts_at, status, last_seen_at) VALUES "
            "(%s, 'fake', 'e', 'x', '+79994445566', 's', 'l', %s, 'active', now())",
            (tenant, old_time),
        )
        admin.execute(
            "INSERT INTO qa_results (tenant_id, call_id, status, queue, started_at) VALUES "
            "(%s, %s, 'scored', 'auto_pass', %s)",
            (tenant, old.call_id, old_time),
        )
    finish_call(
        conn, old, status="completed", end_reason="caller_hangup", transcript=TURNS,
        buffer_degraded=False, transfer_summary="Абонент: сколько стоит",
    )
    finish_call(
        conn, fresh, status="completed", end_reason="caller_hangup", transcript=TURNS,
        buffer_degraded=False,
    )

    with tenant_transaction(jobs, tenant):
        retention_handler(jobs, job(RETENTION_KIND, tenant))

    assert admin_one(
        db, "SELECT transcript, transfer_summary, customer_id FROM calls WHERE id = %s", old.call_id
    ) == (None, None, None)
    kept = admin_one(db, "SELECT transcript IS NOT NULL FROM calls WHERE id = %s", fresh.call_id)
    assert kept == (True,)
    for table in ("booking_requests", "bookings", "appointments_cache", "qa_results"):
        assert admin_one(db, f"SELECT count(*) FROM {table}") == (0,), table  # noqa: S608
    assert admin_one(db, "SELECT count(*) FROM customers WHERE id = %s", customer[0]) == (0,)
    assert admin_one(db, "SELECT count(*) FROM customers WHERE id = %s", kept_customer[0]) == (1,)
    assert admin_one(
        db, "SELECT count(*) FROM audit_log WHERE call_id = %s", old.call_id
    ) == (1,)


def test_sync_scheduler_covers_each_credential_and_repeats_as_no_op(
    db: str, jobs: psycopg.Connection
) -> None:
    tenant, _ = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO integration_credentials (tenant_id, provider, key_id, nonce, ciphertext) "
            "VALUES (%s, 'fake', 'k', '\\x00', '\\x00')",
            (tenant,),
        )

    assert schedule_all(jobs, SyncSettings(), NOW) == 1
    schedule_all(jobs, SyncSettings(), NOW)

    row = admin_one(
        db, "SELECT count(*), count(DISTINCT kind) FROM jobs WHERE tenant_id = %s", tenant
    )
    assert row == (3, 3)


def test_console_detail_shows_summary_while_list_keeps_the_reason(
    db: str, conn: psycopg.Connection
) -> None:
    ref, tenant, _ = new_call(db)
    finish_transferred(conn, ref, datetime.now(UTC), datetime.now(UTC))

    with (
        psycopg.connect(make_conninfo(db, user="app_api"), autocommit=True) as api,
        tenant_transaction(api, tenant),
    ):
        detail = PgPorts().get_call(api, ref.call_id)
        listed = PgPorts().list_calls(api, location_ids=None, limit=5, before=None)

    assert detail is not None and detail.transfer_summary is not None
    assert "сколько стоит" in detail.transfer_summary
    assert listed[0].transfer_summary == "caller_request"


def test_registry_without_providers_omits_handlers_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        handlers = registry({})

    assert QA_KIND not in handlers
    assert "call.ended" in handlers
    assert "worker.qa_disabled" in caplog.text


def test_registry_with_providers_registers_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.worker import __main__ as worker_main
    from core.integrations.jobs import SYNC_SLOTS_KIND

    monkeypatch.setattr(worker_main, "model_from_env", lambda _env: FakeQAModel({}))
    handlers = registry({"QA_LLM_URL": "https://qa.local"}, lambda _c, _t, _p: None)

    assert {QA_KIND, SYNC_SLOTS_KIND} <= set(handlers)


def test_finish_call_keeps_working_for_the_reaper_role(db: str) -> None:
    ref, _, _ = new_call(db)
    with (
        ConnectionPool(make_conninfo(db, user="app_reaper"), min_size=1, max_size=1, open=True)
        as pool,
        pool.connection() as reaper,
    ):
        assert finish_call(
            reaper, ref, status="dropped", end_reason="worker_lost", transcript=TURNS,
            buffer_degraded=False,
        )
    assert admin_one(
        db, "SELECT count(*) FROM jobs WHERE dedupe_key = %s", f"qa:{ref.call_id}"
    ) == (1,)


def test_call_dialog_pins_the_active_pack_for_the_voice_role(
    db: str, conn: psycopg.Connection
) -> None:
    tenant, _ = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES (%s, %s, %s, %s, 'passed')",
            (
                REFERENCE.id,
                REFERENCE.version,
                Jsonb(REFERENCE.model_dump(mode="json")),
                manifest_digest(REFERENCE),
            ),
        )
        admin.execute(
            "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version) "
            "VALUES (%s, %s, %s)",
            (tenant, REFERENCE.id, REFERENCE.version),
        )

    dialog = load_call_dialog(conn, tenant, uuid4(), "Europe/Moscow")

    assert dialog.machine.manifest.id == REFERENCE.id
    assert dialog.owns_disclosures is True
    assert dialog.facts == []


def test_call_without_an_active_pack_is_refused(db: str, conn: psycopg.Connection) -> None:
    tenant, _ = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")

    with pytest.raises(PackNotConfigured):
        load_call_dialog(conn, tenant, uuid4(), "Europe/Moscow")


def test_registry_with_telephony_registers_outbound_handlers() -> None:
    from core.outbound.dialer import DIAL_KIND
    from core.outbound.telephony import FakeOutboundTelephony

    assert DIAL_KIND not in registry({})
    handlers = registry(
        {"MEDIA_TOKEN_SECRET": "synthetic"},
        telephony=FakeOutboundTelephony(),
        jobs_url="postgresql://stub",
    )
    assert DIAL_KIND in handlers
