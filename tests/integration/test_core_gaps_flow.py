"""Live-call joints against real Postgres: tools, requests, the console and retention."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from voice_dialog import REFERENCE

from apps.console.pg_ports import PgPorts
from apps.voice.dialog import CallDialog, load_call_dialog
from apps.voice.store import CallRef, create_work_request
from apps.worker.retention import delete_work_requests
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.integrations import cache
from core.integrations.fake import FakeAdapter
from core.integrations.models import Appointment, Service, Slot
from core.packs.extension import WorkRequest
from core.packs.loader import load_pack, manifest_digest
from core.providers.base import ToolCall
from integration.test_voice_schema import seed

pytestmark = pytest.mark.integration
STARTED = datetime(2026, 11, 9, 12, tzinfo=UTC)
SLOT_START = STARTED + timedelta(days=30)
PHONE = "+79000000111"
CLINIC = load_pack(Path(__file__).parents[2] / "packs" / "clinic")
BEAUTY = load_pack(Path(__file__).parents[2] / "packs" / "beauty")


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


def _world(db: str, *, pack: Any = REFERENCE) -> tuple[UUID, UUID, CallRef]:
    tenant, location = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES (%s, %s, %s, %s, 'passed') ON CONFLICT DO NOTHING",
            (pack.id, pack.version, Jsonb(pack.model_dump(mode="json")), manifest_digest(pack)),
        )
        admin.execute(
            "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version) "
            "VALUES (%s, %s, %s)",
            (tenant, pack.id, pack.version),
        )
        customer = admin.execute(
            "INSERT INTO customers (tenant_id, phone, name) VALUES (%s, %s, %s) RETURNING id",
            (tenant, PHONE, "Тестов Тест"),
        ).fetchone()
        assert customer is not None
        call_id = uuid4()
        admin.execute(
            "INSERT INTO calls (id, tenant_id, location_id, customer_id, started_at, status) "
            "VALUES (%s, %s, %s, %s, %s, 'active')",
            (call_id, tenant, location, customer[0], STARTED),
        )
    return tenant, location, CallRef(call_id, tenant, location, STARTED)


def _dialog(db: str, ref: CallRef, pool: ConnectionPool, adapter: FakeAdapter | None) -> CallDialog:
    with psycopg.connect(make_conninfo(db, user="app_voice"), autocommit=True) as conn:
        return load_call_dialog(
            conn, ref.tenant_id, ref.call_id, "Europe/Moscow", ref=ref, pool=pool,
            adapters=(lambda _c, _t, _p: adapter) if adapter is not None else None,
        )  # fmt: skip


def _seed_slot(db: str, tenant: UUID) -> Slot:
    slot = Slot(
        slot_id="s-1", service_id="svc", location_id="loc", resource_id="anna",
        starts_at=SLOT_START, ends_at=SLOT_START + timedelta(minutes=30),
    )  # fmt: skip
    with psycopg.connect(db) as admin, tenant_transaction(admin, tenant):
        cache.replace_catalog(
            admin, tenant, "fake",
            [Service(service_id="svc", location_id="loc", name="Консультация", duration_minutes=30,
                     price_minor=100000)],
            datetime.now(UTC),
        )  # fmt: skip
        cache.replace_slots(admin, tenant, "fake", [slot], datetime.now(UTC))
    return slot


@pytest.fixture
def pool(db: str) -> Iterator[ConnectionPool]:
    url = make_conninfo(db, user="app_voice")
    with ConnectionPool(url, min_size=1, max_size=2, kwargs={"autocommit": True}) as opened:
        yield opened


async def _tool(dialog: CallDialog, name: str, **args: Any) -> dict[str, Any]:
    raw = await dialog.run_tool(ToolCall(name, args), f"k-{name}")
    result: dict[str, Any] = json.loads(raw)
    return result


def test_booking_runs_only_after_readback_and_yes_and_unlocks_booked(
    db: str, pool: ConnectionPool
) -> None:
    tenant, _location, ref = _world(db)
    _seed_slot(db, tenant)
    adapter = FakeAdapter()
    dialog = _dialog(db, ref, pool, adapter)
    state = dialog.machine.state

    async def flow() -> None:
        first = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        assert first["data"]["needs_confirmation"] and adapter.create_calls == 0
        readback = first["data"]["readback"]
        again = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        assert again["data"]["needs_confirmation"] and adapter.create_calls == 0

        dialog.begin()
        reply = dialog.current()
        reply.spoken.append(readback)
        dialog.finish(interrupted=False)
        dialog.plan("Да, всё верно")
        booked = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        assert booked["ok"] and booked["data"]["confirmed"]

    asyncio.run(flow())
    assert adapter.create_calls == 1
    assert "booking" in state.confirmed_operations


def test_interrupted_readback_does_not_count(db: str, pool: ConnectionPool) -> None:
    tenant, _location, ref = _world(db)
    _seed_slot(db, tenant)
    adapter = FakeAdapter()
    dialog = _dialog(db, ref, pool, adapter)

    async def flow() -> None:
        first = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        dialog.begin()
        dialog.current().spoken.append(first["data"]["readback"])
        dialog.finish(interrupted=True)
        dialog.plan("Да")
        result = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        assert result["data"]["needs_confirmation"]

    asyncio.run(flow())
    assert adapter.create_calls == 0


def test_without_adapter_booking_files_a_request_and_says_nothing_booked(
    db: str, pool: ConnectionPool
) -> None:
    tenant, _location, ref = _world(db)
    _seed_slot(db, tenant)
    dialog = _dialog(db, ref, pool, None)

    async def flow() -> None:
        first = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        dialog.begin()
        dialog.current().spoken.append(first["data"]["readback"])
        dialog.finish(interrupted=False)
        dialog.plan("Да")
        result = await _tool(dialog, "create_booking", service="Консультация", slot="s-1")
        assert result["data"]["request_filed"]

    asyncio.run(flow())
    assert "booking" not in dialog.machine.state.confirmed_operations
    with psycopg.connect(db) as admin, tenant_transaction(admin, tenant):
        assert admin.execute("SELECT count(*) FROM booking_requests").fetchone() == (1,)


def test_identify_tool_uses_the_card_from_the_call(db: str, pool: ConnectionPool) -> None:
    _tenant, _location, ref = _world(db)
    dialog = _dialog(db, ref, pool, None)

    async def flow() -> None:
        wrong = await _tool(dialog, "identify_caller", full_name="Другой Человек")
        assert wrong["data"]["identified"] is False
        right = await _tool(dialog, "identify_caller", full_name="тестов тест")
        assert right["data"]["identified"] is True

    asyncio.run(flow())
    assert dialog.machine.state.identified is True


def test_booking_for_someone_else_is_refused(db: str, pool: ConnectionPool) -> None:
    tenant, _location, ref = _world(db, pack=CLINIC)
    _seed_slot(db, tenant)
    with psycopg.connect(db) as admin, tenant_transaction(admin, tenant):
        cache.sync_appointments(
            admin, tenant, "fake",
            [Appointment(external_id="other", contact_phone="+79000000222", service_id="svc",
                         location_id="loc", starts_at=SLOT_START),
             Appointment(external_id="mine", contact_phone=PHONE, service_id="svc",
                         location_id="loc", starts_at=SLOT_START)],
            STARTED, SLOT_START + timedelta(days=1), datetime.now(UTC),
        )  # fmt: skip
    dialog = _dialog(db, ref, pool, FakeAdapter())
    dialog.machine.state.identified = True

    async def flow() -> None:
        result = await _tool(dialog, "cancel_booking", appointment_id="other")
        assert result["error"] == "tool.failed"
        own = await _tool(dialog, "cancel_booking", appointment_id="mine")
        assert own["data"]["needs_confirmation"]

    asyncio.run(flow())


def _work(topic: str = "Наследство") -> WorkRequest:
    return WorkRequest(
        kind="intake", reason="intake.new", contact_phone="+79000000333",
        topic=topic, dedupe_key="key-1", callback_promised="два рабочих дня",
    )  # fmt: skip


def test_work_request_is_idempotent_and_visible_in_the_console(db: str) -> None:
    tenant, location, ref = _world(db)
    with psycopg.connect(make_conninfo(db, user="app_voice"), autocommit=True) as voice:
        first = create_work_request(voice, ref, _work())
        second = create_work_request(voice, ref, _work())
    assert first == second
    with (
        psycopg.connect(make_conninfo(db, user="app_api"), autocommit=True) as api,
        tenant_transaction(api, tenant),
    ):
        items = PgPorts().list_requests(api, location_ids=[location], status=None, limit=10)
    assert [(i.topic, i.contact, i.reason) for i in items] == [
        ("Наследство", "+79000000333", "intake.new")
    ]


def test_requests_kind_is_checked(db: str) -> None:
    tenant, location = seed(db, str(uuid4()), f"+7000{uuid4().int % 10**7:07d}")
    with psycopg.connect(db) as admin, pytest.raises(psycopg.errors.CheckViolation):
        admin.execute(
            "INSERT INTO requests (tenant_id, location_id, kind, reason) "
            "VALUES (%s, %s, 'other', 'x')",
            (tenant, location),
        )


def test_retention_deletes_only_work_requests(db: str) -> None:
    tenant, location, ref = _world(db)
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO requests (tenant_id, location_id, kind, reason, contact_phone, topic, "
            "created_at) VALUES (%s, %s, 'intake', 'intake.new', %s, 'Т', "
            "now() - interval '999 days')",
            (tenant, location, "+79000000444"),
        )
        admin.execute(
            "INSERT INTO requests (tenant_id, location_id, kind, reason, created_at) "
            "VALUES (%s, %s, 'callback', 'busy', now() - interval '999 days')",
            (tenant, location),
        )
    with (
        psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as jobs,
        tenant_transaction(jobs, tenant),
    ):
        delete_work_requests(jobs, datetime.now(UTC) - timedelta(days=30))
        rows = jobs.execute("SELECT kind FROM requests").fetchall()
    assert rows == [("callback",)]


# --- a call offers and books only its own branch's slots


def _seed_two_branches(db: str, tenant: UUID, location: UUID, *, mapped: bool) -> None:
    with psycopg.connect(db) as admin:
        if mapped:
            admin.execute(
                "UPDATE locations SET booking_location_id = 'own' WHERE id = %s", (location,)
            )
        admin.execute("INSERT INTO locations (tenant_id, name) VALUES (%s, 'other')", (tenant,))
    slots = [
        Slot(
            slot_id=f"s-{site}", service_id="svc", location_id=site, resource_id="anna",
            starts_at=SLOT_START, ends_at=SLOT_START + timedelta(minutes=30),
        )
        for site in ("own", "other")
    ]  # fmt: skip
    with psycopg.connect(db) as admin, tenant_transaction(admin, tenant):
        cache.replace_catalog(
            admin, tenant, "fake",
            [Service(service_id="svc", location_id=site, name="Консультация", duration_minutes=30,
                     price_minor=100000) for site in ("own", "other")],
            datetime.now(UTC),
        )  # fmt: skip
        cache.replace_slots(admin, tenant, "fake", slots, datetime.now(UTC))


def test_slots_of_another_branch_are_not_offered_or_booked(db: str, pool: ConnectionPool) -> None:
    tenant, location, ref = _world(db, pack=BEAUTY)
    _seed_two_branches(db, tenant, location, mapped=True)
    dialog = _dialog(db, ref, pool, FakeAdapter())

    async def flow() -> None:
        found = await _tool(dialog, "find_slots", service="Консультация")
        assert [slot["slot"] for slot in found["data"]["slots"]] == ["s-own"]
        foreign = await _tool(
            dialog, "create_booking", service="Консультация", master="Анна", slot="s-other"
        )
        assert foreign["error"] == "tool.failed"
        own = await _tool(
            dialog, "create_booking", service="Консультация", master="Анна", slot="s-own"
        )
        assert own["data"]["needs_confirmation"]

    asyncio.run(flow())


def test_unmapped_branch_of_a_multi_branch_tenant_offers_nothing(
    db: str, pool: ConnectionPool
) -> None:
    tenant, location, ref = _world(db, pack=BEAUTY)
    _seed_two_branches(db, tenant, location, mapped=False)
    dialog = _dialog(db, ref, pool, FakeAdapter())

    async def flow() -> None:
        found = await _tool(dialog, "find_slots", service="Консультация")
        assert not found["ok"] and found["error"] == "tool.failed"

    asyncio.run(flow())
