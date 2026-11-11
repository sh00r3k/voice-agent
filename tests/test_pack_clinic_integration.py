"""Clinic pack on real Postgres: activation gate and the outage path through real booking code."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
import yaml
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.types.json import Jsonb

from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.dialog.gateway import ToolGateway, ToolResult
from core.dialog.machine import DialogMachine
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import StaticFacts
from core.integrations.booking import BookingSettings, book
from core.integrations.fake import FakeAdapter
from core.integrations.models import Contact, Outcome, Proposal, Slot, confirm
from core.ops.legal_gates import REGISTRY_PATH, ActionBlocked, LegalGatesUnavailable
from core.packs.loader import SettingRejected, guardrail_config, load_pack, manifest_digest
from core.packs.repository import (
    ActivationRefused,
    activate,
    active_manifest,
    rollback,
    update_settings,
)
from core.packs.schema import Expect, PackManifest, RegressionScenario, RegressionTurn
from core.sim.runner import register_with_regression

pytestmark = pytest.mark.integration

ADMIN_URL = os.environ.get("TEST_DATABASE_URL", "postgresql://postgres@127.0.0.1:55432/postgres")
MANIFEST = load_pack(Path(__file__).parent.parent / "packs" / "clinic")
NOW = datetime(2030, 3, 1, 9, 0, tzinfo=UTC)
FAST = BookingSettings(write_timeout=0.05, reconcile_rounds=3)


@pytest.fixture
def db() -> Iterator[str]:
    name = f"test_{uuid.uuid4().hex}"
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    url = make_conninfo(ADMIN_URL, dbname=name)
    try:
        migrate(url)
        yield url
    finally:
        with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def connect(db: str, role: str) -> psycopg.Connection:
    return psycopg.connect(make_conninfo(db, user=role), autocommit=True)


@pytest.fixture
def tenant(db: str) -> UUID:
    with psycopg.connect(db) as admin:
        row = admin.execute("INSERT INTO tenants (name) VALUES ('t') RETURNING id").fetchone()
    assert row is not None
    return UUID(str(row[0]))


def broken(manifest: PackManifest) -> PackManifest:
    bad = RegressionScenario(
        id="impossible",
        title="must fail",
        turns=[RegressionTurn(draft="Чем могу помочь?", expect=Expect(contains=["такого нет"]))],
    )
    regression = manifest.regression.model_copy(update={"scenarios": [bad]})
    return manifest.model_copy(update={"version": "0.0.1", "regression": regression})


async def test_pack_activates_only_with_a_green_regression(
    db: str, tenant: UUID, cleared_gates: Path
) -> None:
    with connect(db, "app_jobs") as jobs, connect(db, "app_admin") as api:
        assert await register_with_regression(jobs, MANIFEST)
        assert not await register_with_regression(jobs, broken(MANIFEST))

        with pytest.raises(ActivationRefused), tenant_transaction(api, tenant):
            activate(api, tenant, MANIFEST.id, "0.0.1", gates=cleared_gates)
        with tenant_transaction(api, tenant):
            activate(api, tenant, MANIFEST.id, MANIFEST.version, gates=cleared_gates)
        with tenant_transaction(api, tenant):
            active = active_manifest(api, tenant, MANIFEST.id)

    assert active.version == MANIFEST.version
    assert active.recording_policy.enabled is False


async def test_recording_setting_is_refused_on_an_active_pack(
    db: str, tenant: UUID, cleared_gates: Path
) -> None:
    with (
        connect(db, "app_jobs") as jobs,
        connect(db, "app_admin") as admin_role,
        connect(db, "app_api") as api,
    ):
        await register_with_regression(jobs, MANIFEST)
        with tenant_transaction(admin_role, tenant):
            activate(admin_role, tenant, MANIFEST.id, MANIFEST.version, gates=cleared_gates)
        with pytest.raises(SettingRejected), tenant_transaction(api, tenant):
            update_settings(api, tenant, MANIFEST.id, {"recording_enabled": True})


async def test_booking_system_down_files_a_request_and_nothing_claims_a_booking(
    db: str, tenant: UUID
) -> None:
    start = NOW + timedelta(days=2)
    slot = Slot(
        slot_id="s1",
        service_id="svc",
        location_id="loc",
        resource_id="res",
        starts_at=start,
        ends_at=start + timedelta(minutes=30),
    )
    proposal = Proposal(
        service_name="Приём терапевта",
        location_name="Филиал",
        slot=slot,
        contact=Contact(name="Тест Тестов", phone="+70000000001"),
    )
    adapter = FakeAdapter()
    adapter.faults.append("unavailable")
    regression = MANIFEST.regression
    engine = GuardrailEngine(
        guardrail_config(MANIFEST),
        StaticFacts(regression.facts.snapshot(regression.now)),
        now=lambda: regression.now,
    )
    call_id = uuid4()
    machine = DialogMachine(MANIFEST, str(call_id), engine)
    _, ids = machine.opening_disclosures()
    machine.commit_disclosures(ids, interrupted=False)

    with connect(db, "app_voice") as voice, connect(db, "app_api") as api:
        outcomes: list[Outcome] = []

        async def create_booking(args: Mapping[str, Any], key: str) -> ToolResult:
            result = book(
                voice, tenant, call_id, proposal, confirm(proposal), adapter, now=NOW,
                settings=FAST,
            )
            outcomes.append(result.outcome)
            operation = result.external_id if result.may_say_booked else None
            return ToolResult(data={"outcome": result.outcome.value}, operation_id=operation)

        gateway = ToolGateway(MANIFEST.tools, {"create_booking": create_booking})
        await gateway.call(
            machine.state, "create_booking", {"service": "терапевт", "slot": "2030-03-03T09:00"}
        )
        reply = machine.begin_reply()
        spoken = machine.engine.check_fragment("Вы записаны на 3 марта.", reply).text

        with tenant_transaction(api, tenant):
            rows = api.execute("SELECT topic, status FROM booking_requests").fetchall()

    assert outcomes == [Outcome.REQUEST_FILED]
    assert rows == [("booking.create", "open")]
    assert machine.state.confirmed_operations == {}
    assert "записаны" not in spoken.lower()
    assert "администратор" in spoken


# --- legal blockers at activation (spec: production-operations, LG-1, LG-2, LG-7) ----------


def gates_with_closed(directory: Path, *ids: str) -> Path:
    data = yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8"))
    for gate in data["gates"]:
        if gate["id"] in ids:
            gate.update(
                status="closed", closed_on="2027-01-10", lawyer="Синтетический Ю.", conclusion="ok"
            )
    path = directory / "legal-gates.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def recording(manifest: PackManifest) -> PackManifest:
    policy = manifest.recording_policy.model_copy(update={"enabled": True})
    return manifest.model_copy(update={"version": "9.9.9", "recording_policy": policy})


def store_passed(db: str, manifest: PackManifest) -> None:
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES (%s, %s, %s, %s, 'passed')",
            (manifest.id, manifest.version, Jsonb(manifest.model_dump(mode="json")),
             manifest_digest(manifest)),
        )


def pack_config(db: str) -> list[tuple[Any, ...]]:
    with psycopg.connect(db) as admin:
        return admin.execute(
            "SELECT active_version, previous_version FROM tenant_pack_config"
        ).fetchall()


def test_open_blockers_refuse_activation_and_write_nothing(db: str, tenant: UUID) -> None:
    store_passed(db, MANIFEST)
    with (
        connect(db, "app_admin") as api,
        pytest.raises(ActionBlocked) as error,
        tenant_transaction(api, tenant),
    ):
        activate(api, tenant, MANIFEST.id, MANIFEST.version)

    assert error.value.gate_ids == ("LG-1", "LG-7")
    assert pack_config(db) == []


def test_recording_version_is_refused_while_lg2_is_open(
    db: str, tenant: UUID, tmp_path: Path
) -> None:
    gates = gates_with_closed(tmp_path, "LG-1", "LG-7")
    store_passed(db, MANIFEST)
    store_passed(db, recording(MANIFEST))
    with connect(db, "app_admin") as api:
        with pytest.raises(ActionBlocked) as error, tenant_transaction(api, tenant):
            activate(api, tenant, MANIFEST.id, "9.9.9", gates=gates)
        with tenant_transaction(api, tenant):
            activate(api, tenant, MANIFEST.id, MANIFEST.version, gates=gates)

    assert error.value.gate_ids == ("LG-2",)
    assert pack_config(db) == [(MANIFEST.version, None)]


def test_rollback_to_a_recording_version_is_refused(
    db: str, tenant: UUID, tmp_path: Path
) -> None:
    gates = gates_with_closed(tmp_path, "LG-1", "LG-7")
    store_passed(db, MANIFEST)
    store_passed(db, recording(MANIFEST))
    with psycopg.connect(db) as admin:
        admin.execute(
            "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version, previous_version) "
            "VALUES (%s, %s, %s, '9.9.9')",
            (tenant, MANIFEST.id, MANIFEST.version),
        )
    with (
        connect(db, "app_admin") as api,
        pytest.raises(ActionBlocked) as error,
        tenant_transaction(api, tenant),
    ):
        rollback(api, tenant, MANIFEST.id, gates=gates)

    assert error.value.gate_ids == ("LG-2",)
    assert pack_config(db) == [(MANIFEST.version, "9.9.9")]


def test_unreadable_registry_refuses_activation(db: str, tenant: UUID, tmp_path: Path) -> None:
    store_passed(db, MANIFEST)
    with (
        connect(db, "app_admin") as api,
        pytest.raises(LegalGatesUnavailable),
        tenant_transaction(api, tenant),
    ):
        activate(api, tenant, MANIFEST.id, MANIFEST.version, gates=tmp_path / "missing.yaml")
    assert pack_config(db) == []
