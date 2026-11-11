"""Pack activation gate, rollback, tenant settings and the hit journal on real Postgres."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.guardrail.hits import record_hits
from core.guardrail.models import Action, Hit
from core.packs.loader import SettingRejected, load_pack
from core.packs.repository import (
    ActivationRefused,
    NoPreviousVersion,
    activate,
    active_manifest,
    record_regression,
    register_version,
    rollback,
    update_settings,
)
from core.packs.schema import PackManifest
from core.sim.runner import register_with_regression

pytestmark = pytest.mark.integration
BASE = load_pack(Path(__file__).parent.parent.parent / "packs" / "reference")


def version(number: str) -> PackManifest:
    return BASE.model_copy(update={"version": number})


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def jobs(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
        yield conn


@pytest.fixture
def api(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_api"), autocommit=True) as conn:
        yield conn


@pytest.fixture
def admin_role(db: str) -> Iterator[psycopg.Connection]:
    """The activation tool's role: the only one that may write the active version."""
    with psycopg.connect(make_conninfo(db, user="app_admin"), autocommit=True) as conn:
        yield conn


@pytest.fixture
def voice(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_voice"), autocommit=True) as conn:
        yield conn


@pytest.fixture
def tenant(db: str) -> UUID:
    return new_tenant(db)


def new_tenant(db: str) -> UUID:
    with psycopg.connect(db) as admin:
        row = admin.execute("INSERT INTO tenants (name) VALUES ('t') RETURNING id").fetchone()
    assert row is not None
    return UUID(str(row[0]))


def passed(jobs: psycopg.Connection, number: str) -> PackManifest:
    manifest = version(number)
    register_version(jobs, manifest)
    record_regression(jobs, manifest, passed=True)
    return manifest


def current(conn: psycopg.Connection, tenant: UUID) -> str:
    with tenant_transaction(conn, tenant):
        return active_manifest(conn, tenant, BASE.id).version


_GATES: list[Path] = []


@pytest.fixture(autouse=True)
def _cleared(cleared_gates: Path) -> Iterator[None]:
    # Version switching is under test here; legal blocking has its own tests.
    _GATES.append(cleared_gates)
    yield
    _GATES.clear()


def switch(conn: psycopg.Connection, tenant: UUID, number: str) -> None:
    with tenant_transaction(conn, tenant):
        activate(conn, tenant, BASE.id, number, gates=_GATES[0])


def test_new_tables_force_row_level_security(db: str) -> None:
    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT relname FROM pg_class WHERE relname = ANY(%s) "
            "AND relrowsecurity AND relforcerowsecurity",
            (["pack_versions", "tenant_pack_config", "guardrail_hits"],),
        ).fetchall()
    assert len(rows) == 3


async def test_real_regression_verdict_opens_activation(
    jobs: psycopg.Connection,
    api: psycopg.Connection,
    tenant: UUID,
    admin_role: psycopg.Connection,
) -> None:
    assert await register_with_regression(jobs, version("2.0.0"))
    switch(admin_role, tenant, "2.0.0")
    assert current(api, tenant) == "2.0.0"


def test_red_regression_keeps_the_previous_version(
    jobs: psycopg.Connection, api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    passed(jobs, "1.0.0")
    switch(admin_role, tenant, "1.0.0")
    red = version("1.1.0")
    register_version(jobs, red)
    record_regression(jobs, red, passed=False)
    with pytest.raises(ActivationRefused):
        switch(admin_role, tenant, "1.1.0")
    assert current(api, tenant) == "1.0.0"


def test_pending_version_cannot_be_activated(
    jobs: psycopg.Connection, api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    register_version(jobs, version("3.0.0"))
    with pytest.raises(ActivationRefused):
        switch(admin_role, tenant, "3.0.0")


def test_unknown_version_cannot_be_activated(
    api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    with pytest.raises(ActivationRefused):
        switch(admin_role, tenant, "9.9.9")


def test_api_role_cannot_grant_itself_a_green_regression(
    jobs: psycopg.Connection, api: psycopg.Connection
) -> None:
    register_version(jobs, version("4.0.0"))
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        api.execute("UPDATE pack_versions SET regression_status = 'passed'")


def test_new_version_cannot_be_inserted_as_passed(jobs: psycopg.Connection) -> None:
    manifest = version("5.0.0")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        jobs.execute(
            "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
            "VALUES (%s, %s, '{}', %s, 'passed')",
            (manifest.id, manifest.version, "a" * 64),
        )


def test_verdict_is_final(jobs: psycopg.Connection) -> None:
    manifest = passed(jobs, "6.0.0")
    record_regression(jobs, manifest, passed=False)
    row = jobs.execute(
        "SELECT regression_status FROM pack_versions WHERE version = '6.0.0'"
    ).fetchone()
    assert row == ("passed",)


def test_manifest_cannot_be_rewritten(jobs: psycopg.Connection) -> None:
    passed(jobs, "6.1.0")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        jobs.execute("UPDATE pack_versions SET manifest = '{}'")


def test_rollback_returns_the_previous_version(
    jobs: psycopg.Connection, api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    passed(jobs, "1.0.0")
    passed(jobs, "1.1.0")
    switch(admin_role, tenant, "1.0.0")
    switch(admin_role, tenant, "1.1.0")
    pinned = current(api, tenant)
    with tenant_transaction(admin_role, tenant):
        assert rollback(admin_role, tenant, BASE.id, gates=_GATES[0]) == "1.0.0"
    assert pinned == "1.1.0"
    assert current(api, tenant) == "1.0.0"


def test_second_rollback_has_nothing_to_return_to(
    jobs: psycopg.Connection, api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    passed(jobs, "1.0.0")
    passed(jobs, "1.1.0")
    switch(admin_role, tenant, "1.0.0")
    switch(admin_role, tenant, "1.1.0")
    with tenant_transaction(admin_role, tenant):
        rollback(admin_role, tenant, BASE.id, gates=_GATES[0])
    with pytest.raises(NoPreviousVersion), tenant_transaction(admin_role, tenant):
        rollback(admin_role, tenant, BASE.id, gates=_GATES[0])


def test_reactivating_the_same_version_keeps_rollback_target(
    jobs: psycopg.Connection, api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    passed(jobs, "1.0.0")
    passed(jobs, "1.1.0")
    switch(admin_role, tenant, "1.0.0")
    switch(admin_role, tenant, "1.1.0")
    switch(admin_role, tenant, "1.1.0")
    with tenant_transaction(admin_role, tenant):
        assert rollback(admin_role, tenant, BASE.id, gates=_GATES[0]) == "1.0.0"


def test_tenant_config_is_isolated(
    db: str,
    jobs: psycopg.Connection,
    api: psycopg.Connection,
    tenant: UUID,
    admin_role: psycopg.Connection,
) -> None:
    passed(jobs, "1.0.0")
    switch(admin_role, tenant, "1.0.0")
    other = new_tenant(db)
    with tenant_transaction(api, other):
        rows = api.execute("SELECT * FROM tenant_pack_config").fetchall()
    assert rows == []
    assert api.execute("SELECT * FROM tenant_pack_config").fetchall() == []


def test_settings_are_validated_against_the_active_version(
    jobs: psycopg.Connection, api: psycopg.Connection, tenant: UUID, admin_role: psycopg.Connection
) -> None:
    passed(jobs, "1.0.0")
    switch(admin_role, tenant, "1.0.0")
    with pytest.raises(SettingRejected), tenant_transaction(api, tenant):
        update_settings(api, tenant, BASE.id, {"guardrail.G-MED": False})
    with tenant_transaction(api, tenant):
        update_settings(api, tenant, BASE.id, {"greeting_name": "Ромашка"})
        row = api.execute("SELECT settings FROM tenant_pack_config").fetchone()
    assert row == ({"greeting_name": "Ромашка"},)


def test_voice_role_reads_config_and_cannot_change_it(
    jobs: psycopg.Connection,
    api: psycopg.Connection,
    voice: psycopg.Connection,
    tenant: UUID,
    admin_role: psycopg.Connection,
) -> None:
    passed(jobs, "1.0.0")
    switch(admin_role, tenant, "1.0.0")
    assert current(voice, tenant) == "1.0.0"
    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(voice, tenant):
        voice.execute("UPDATE tenant_pack_config SET settings = '{}'")


def test_hits_are_journaled_per_tenant_without_text(
    db: str, voice: psycopg.Connection, api: psycopg.Connection, tenant: UUID
) -> None:
    call_id = uuid4()
    with tenant_transaction(voice, tenant):
        written = record_hits(
            voice,
            tenant_id=tenant,
            call_id=call_id,
            hits=[Hit("G-FACT", Action.REPLACE, fail_closed=True), Hit("G-INJECT", Action.ALLOW)],
        )
    assert written == 2
    with tenant_transaction(api, tenant):
        rows = api.execute(
            "SELECT rule_id, action, fail_closed FROM guardrail_hits ORDER BY id"
        ).fetchall()
    assert rows == [("G-FACT", "replace", True), ("G-INJECT", "allow", False)]
    with tenant_transaction(api, new_tenant(db)):
        assert api.execute("SELECT count(*) FROM guardrail_hits").fetchone() == (0,)


def test_hit_for_another_tenant_is_refused(
    db: str, voice: psycopg.Connection, tenant: UUID
) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(voice, tenant):
        record_hits(voice, tenant_id=new_tenant(db), call_id=uuid4(),
                    hits=[Hit("G-FACT", Action.REPLACE)])  # fmt: skip


def test_hit_rule_id_is_constrained(voice: psycopg.Connection, tenant: UUID) -> None:
    with pytest.raises(psycopg.errors.CheckViolation), tenant_transaction(voice, tenant):
        voice.execute(
            "INSERT INTO guardrail_hits (tenant_id, call_id, rule_id, action) "
            "VALUES (%s, %s, 'Иванов Иван', 'replace')",
            (tenant, uuid4()),
        )
