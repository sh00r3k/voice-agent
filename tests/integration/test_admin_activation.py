"""Pack activation only through the admin tool and its legal-gates check. Synthetic data only."""

from __future__ import annotations

import io
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from apps.admin.activate import (
    EXIT_BLOCKED,
    EXIT_OK,
    EXIT_REFUSED,
    EXIT_UNAVAILABLE,
    EXIT_USAGE,
    run,
)
from core.db.tenant import tenant_transaction
from core.ops.roles import ROLE_ENV
from core.packs.loader import load_pack
from core.packs.repository import record_regression, register_version

pytestmark = pytest.mark.integration
BASE = load_pack(Path(__file__).parents[2] / "packs" / "reference")


@pytest.fixture
def tenant(database_url: str) -> UUID:
    with psycopg.connect(database_url) as admin:
        row = admin.execute("INSERT INTO tenants (name) VALUES ('t') RETURNING id").fetchone()
    assert row is not None
    return UUID(str(row[0]))


@pytest.fixture
def env(database_url: str) -> dict[str, str]:
    return {"DATABASE_URL_ADMIN": make_conninfo(database_url, user="app_admin")}


def passed(database_url: str, number: str) -> None:
    with psycopg.connect(make_conninfo(database_url, user="app_jobs"), autocommit=True) as jobs:
        manifest = BASE.model_copy(update={"version": number})
        register_version(jobs, manifest)
        record_regression(jobs, manifest, passed=True)


def config(database_url: str) -> list[tuple[str, str | None]]:
    with psycopg.connect(database_url) as admin:
        return [
            (str(r[0]), r[1])
            for r in admin.execute(
                "SELECT active_version, previous_version FROM tenant_pack_config"
            ).fetchall()
        ]


def activate_args(tenant: UUID, number: str) -> list[str]:
    return ["activate", "--tenant", str(tenant), "--pack", BASE.id, "--version", number]


def test_api_role_cannot_choose_the_active_version(database_url: str, tenant: UUID) -> None:
    passed(database_url, "1.0.0")
    with psycopg.connect(make_conninfo(database_url, user="app_api"), autocommit=True) as api:
        with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(api, tenant):
            api.execute(
                "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version) "
                "VALUES (%s, %s, '1.0.0')",
                (tenant, BASE.id),
            )
        with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(api, tenant):
            api.execute("UPDATE tenant_pack_config SET active_version = '1.0.0'")
        # The console still edits settings.
        with tenant_transaction(api, tenant):
            api.execute("UPDATE tenant_pack_config SET settings = '{}', updated_at = now()")


def test_cleared_gates_activate_and_roll_back(
    database_url: str, tenant: UUID, env: dict[str, str], cleared_gates: Path
) -> None:
    passed(database_url, "1.0.0")
    passed(database_url, "1.1.0")
    out = io.StringIO()

    assert run(activate_args(tenant, "1.0.0"), env, gates=cleared_gates, out=out) == EXIT_OK
    assert run(activate_args(tenant, "1.1.0"), env, gates=cleared_gates, out=out) == EXIT_OK
    assert config(database_url) == [("1.1.0", "1.0.0")]
    rolled = ["rollback", "--tenant", str(tenant), "--pack", BASE.id]
    assert run(rolled, env, gates=cleared_gates, out=out) == EXIT_OK
    assert config(database_url) == [("1.0.0", None)]
    assert out.getvalue().splitlines()[-1] == f"tenant {tenant}: {BASE.id} 1.0.0"


def test_open_gates_block_and_write_nothing(
    database_url: str, tenant: UUID, env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    passed(database_url, "1.0.0")

    # The real registry: LG-7 is open for every pack.
    assert run(activate_args(tenant, "1.0.0"), env) == EXIT_BLOCKED
    assert "LG-7" in capsys.readouterr().err
    assert config(database_url) == []


@pytest.mark.parametrize("case", ["unknown_tenant", "no_regression", "nothing_to_roll_back"])
def test_refusals(
    database_url: str, tenant: UUID, env: dict[str, str], cleared_gates: Path, case: str
) -> None:
    argv = {
        "unknown_tenant": activate_args(uuid4(), "1.0.0"),
        "no_regression": activate_args(tenant, "1.0.0"),
        "nothing_to_roll_back": ["rollback", "--tenant", str(tenant), "--pack", BASE.id],
    }[case]
    if case == "unknown_tenant":
        passed(database_url, "1.0.0")

    assert run(argv, env, gates=cleared_gates) == EXIT_REFUSED
    assert config(database_url) == []


def test_usage_and_unavailable(tenant: UUID, env: dict[str, str], tmp_path: Path) -> None:
    assert run(["activate", "--tenant", "not-a-uuid", "--pack", "p", "--version", "1"], env) == (
        EXIT_USAGE
    )
    assert run(activate_args(tenant, "1.0.0"), {}) == EXIT_USAGE
    missing = tmp_path / "missing.yaml"
    assert run(activate_args(tenant, "1.0.0"), env, gates=missing) == EXIT_UNAVAILABLE


def test_admin_role_gets_a_password_on_deploy() -> None:
    assert ROLE_ENV["app_admin"] == "APP_ADMIN_DB_PASSWORD"
