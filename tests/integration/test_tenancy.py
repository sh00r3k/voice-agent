from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from core.db.audit import ReasonRequired, record_access
from core.db.migrate import migrate
from core.db.tenant import TenantContextError, tenant_transaction

pytestmark = pytest.mark.integration

Connect = Callable[[str], psycopg.Connection]
APP_ROLES = ("app_api", "app_voice", "app_jobs", "app_reaper")


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def connect(db: str) -> Iterator[Connect]:
    opened: list[psycopg.Connection] = []

    def _connect(role: str) -> psycopg.Connection:
        conn = psycopg.connect(make_conninfo(db, user=role), autocommit=True)
        opened.append(conn)
        return conn

    yield _connect
    for conn in opened:
        conn.close()


def seed_tenant(db: str, name: str, number: str) -> tuple[UUID, UUID]:
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "INSERT INTO tenants (name) VALUES (%s) RETURNING id", (name,)
        ).fetchone()
        assert row is not None
        tenant_id: UUID = row[0]
        row = admin.execute(
            "INSERT INTO locations (tenant_id, name) VALUES (%s, 'main') RETURNING id",
            (tenant_id,),
        ).fetchone()
        assert row is not None
        location_id: UUID = row[0]
        admin.execute(
            "INSERT INTO phone_numbers (tenant_id, location_id, e164) VALUES (%s, %s, %s)",
            (tenant_id, location_id, number),
        )
        admin.execute(
            "INSERT INTO users (tenant_id, email, password_hash, role) "
            "VALUES (%s, %s, 'hash', 'owner')",
            (tenant_id, f"{name}@example.test"),
        )
    return tenant_id, location_id


@contextmanager
def two_tenants(db: str) -> Iterator[tuple[UUID, UUID]]:
    a, _ = seed_tenant(db, "a", "+70000000001")
    b, _ = seed_tenant(db, "b", "+70000000002")
    yield a, b


def test_no_context_returns_zero_rows(db: str, connect: Connect) -> None:
    seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")
    assert conn.execute("SELECT count(*) FROM phone_numbers").fetchone() == (0,)


def test_reused_connection_has_no_context_and_no_error(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")

    with tenant_transaction(conn, tenant_id):
        assert conn.execute("SELECT count(*) FROM phone_numbers").fetchone() == (1,)

    assert conn.execute("SHOW app.tenant_id").fetchone() == ("",)
    assert conn.execute("SELECT count(*) FROM phone_numbers").fetchone() == (0,)


def test_tenant_cannot_read_other_tenant(db: str, connect: Connect) -> None:
    with two_tenants(db) as (a, b):
        conn = connect("app_api")
        with tenant_transaction(conn, a):
            found = conn.execute("SELECT tenant_id FROM phone_numbers").fetchall()
            hidden = conn.execute("SELECT count(*) FROM users WHERE tenant_id = %s", (b,))
            assert found == [(a,)]
            assert hidden.fetchone() == (0,)


def test_tenant_cannot_write_other_tenant(db: str, connect: Connect) -> None:
    with two_tenants(db) as (a, b):
        conn = connect("app_api")
        with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(conn, a):
            conn.execute("INSERT INTO locations (tenant_id, name) VALUES (%s, 'x')", (b,))

        with tenant_transaction(conn, a):
            cur = conn.execute("UPDATE locations SET name = 'x' WHERE tenant_id = %s", (b,))
            assert cur.rowcount == 0


def test_job_role_reads_only_its_tenant(db: str, connect: Connect) -> None:
    with two_tenants(db) as (a, b):
        conn = connect("app_jobs")
        with tenant_transaction(conn, a):
            row = conn.execute("SELECT count(*) FROM users WHERE tenant_id = %s", (b,)).fetchone()
            assert row == (0,)


def test_partition_is_not_directly_accessible(db: str, connect: Connect) -> None:
    with psycopg.connect(db) as admin:
        admin.execute("SET LOCAL ROLE app_owner")
        admin.execute(
            "CREATE TABLE sample (tenant_id uuid NOT NULL, at date NOT NULL) "
            "PARTITION BY RANGE (at)"
        )
        admin.execute(
            "CREATE TABLE sample_2026 PARTITION OF sample "
            "FOR VALUES FROM ('2026-01-01') TO ('2027-01-01')"
        )
        admin.execute("GRANT SELECT ON sample TO app_api")

    conn = connect("app_api")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("SELECT * FROM sample_2026")


def test_no_application_role_can_bypass_rls(db: str) -> None:
    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT rolname, rolbypassrls, rolsuper FROM pg_roles WHERE rolname = ANY(%s)",
            (list(APP_ROLES),),
        ).fetchall()
    assert sorted(r[0] for r in rows) == sorted(APP_ROLES)
    assert all(not bypass and not superuser for _, bypass, superuser in rows)


def test_every_tenant_table_forces_rls(db: str) -> None:
    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') "
            "AND c.relname <> 'schema_migrations' "
            "AND NOT (c.relrowsecurity AND c.relforcerowsecurity)"
        ).fetchall()
    assert rows == []


def test_resolve_number_returns_only_identifiers(db: str, connect: Connect) -> None:
    tenant_id, location_id = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_voice")

    cur = conn.execute("SELECT * FROM resolve_number('+70000000001')")
    assert cur.description is not None
    assert [c.name for c in cur.description] == ["tenant_id", "location_id"]
    assert cur.fetchall() == [(tenant_id, location_id)]
    assert conn.execute("SELECT * FROM resolve_number('+79999999999')").fetchall() == []


def test_login_lookup_finds_single_user_case_insensitive(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    seed_tenant(db, "b", "+70000000002")
    conn = connect("app_api")

    rows = conn.execute("SELECT tenant_id FROM login_lookup('A@EXAMPLE.TEST')").fetchall()
    assert rows == [(tenant_id,)]


@pytest.mark.parametrize(
    ("role", "call"),
    [
        ("app_jobs", "SELECT * FROM resolve_number('+7')"),
        ("app_reaper", "SELECT * FROM resolve_number('+7')"),
        ("app_voice", "SELECT * FROM login_lookup('x')"),
    ],
)
def test_function_matrix_denies_other_roles(connect: Connect, role: str, call: str) -> None:
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        connect(role).execute(call)


FUNCTION_MATRIX = {
    "resolve_number(text)": {"app_api", "app_voice"},
    "login_lookup(text)": {"app_api"},
    "inbox_put(text,text,jsonb,uuid)": {"app_api"},
    "claim_jobs(text,int,int,int)": {"app_jobs"},
    "extend_lease(bigint,uuid,int)": {"app_jobs"},
    "complete_job(bigint,uuid)": {"app_jobs"},
    "fail_job(bigint,uuid,text,boolean)": {"app_jobs"},
    "reap_expired(int)": {"app_reaper"},
    "schedule_retention()": {"app_reaper"},
    "stale_calls(int,int)": {"app_reaper"},
    "integration_sync_targets()": {"app_jobs"},
}


def test_function_grants_match_the_matrix_exactly(db: str) -> None:
    with psycopg.connect(db) as admin:
        for function, allowed in FUNCTION_MATRIX.items():
            for role in APP_ROLES:
                row = admin.execute(
                    "SELECT has_function_privilege(%s, %s, 'EXECUTE')", (role, function)
                ).fetchone()
                assert row == (role in allowed,), f"{role} on {function}"


def test_every_security_definer_function_is_in_the_matrix_and_pins_pg_temp_last(db: str) -> None:
    with psycopg.connect(db) as admin:
        rows = admin.execute(
            "SELECT p.oid::regprocedure::text, p.proconfig FROM pg_proc p "
            "JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'public' AND p.prosecdef"
        ).fetchall()
    assert len(rows) == len(FUNCTION_MATRIX)
    assert all(config == ["search_path=pg_catalog, public, pg_temp"] for _, config in rows)


def test_application_roles_cannot_create_temp_objects(db: str, connect: Connect) -> None:
    for role in APP_ROLES:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            connect(role).execute("CREATE TEMP VIEW phone_numbers AS SELECT 1")


def test_temp_object_cannot_shadow_table_in_definer_function(db: str, connect: Connect) -> None:
    """Regression for a full RLS bypass, even if TEMP is granted back by mistake."""
    tenant_id, location_id = seed_tenant(db, "a", "+70000000001")
    with psycopg.connect(db, autocommit=True) as admin:
        admin.execute(
            sql.SQL("GRANT TEMPORARY ON DATABASE {} TO app_voice").format(
                sql.Identifier(admin.info.dbname)
            )
        )
    conn = connect("app_voice")
    conn.execute(
        "CREATE TEMP VIEW phone_numbers AS SELECT NULL::uuid AS tenant_id, "
        "NULL::uuid AS location_id, '+70000000001'::text AS e164, true AS active"
    )

    rows = conn.execute("SELECT * FROM resolve_number('+70000000001')").fetchall()

    assert rows == [(tenant_id, location_id)]


def test_nested_block_for_another_tenant_is_refused(db: str, connect: Connect) -> None:
    with two_tenants(db) as (a, b):
        conn = connect("app_api")
        with (
            pytest.raises(TenantContextError),
            tenant_transaction(conn, a),
            tenant_transaction(conn, b),
        ):
            pass


def test_nested_block_for_same_tenant_is_allowed(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant_id), tenant_transaction(conn, tenant_id):
        assert conn.execute("SELECT count(*) FROM phone_numbers").fetchone() == (1,)


def test_tenant_block_inside_contextless_transaction_is_refused(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")
    with (
        pytest.raises(TenantContextError),
        conn.transaction(),
        tenant_transaction(conn, tenant_id),
    ):
        pass


def test_api_cannot_forge_system_action(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")
    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(conn, tenant_id):
        conn.execute(
            "INSERT INTO audit_log (tenant_id, action) VALUES (%s, 'system.retention_delete')",
            (tenant_id,),
        )


def test_active_number_belongs_to_one_tenant(db: str) -> None:
    seed_tenant(db, "a", "+70000000001")
    with pytest.raises(psycopg.errors.UniqueViolation):
        seed_tenant(db, "b", "+70000000001")


def test_access_without_required_reason_is_refused(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")
    with pytest.raises(ReasonRequired), tenant_transaction(conn, tenant_id):
        record_access(
            conn, tenant_id=tenant_id, user_id=uuid4(), action="view_transcript",
            call_id=uuid4(), reason="  ",
        )
    with tenant_transaction(conn, tenant_id):
        assert conn.execute("SELECT count(*) FROM audit_log").fetchone() == (0,)


def test_audit_log_references_user_and_is_append_only(db: str, connect: Connect) -> None:
    tenant_id, _ = seed_tenant(db, "a", "+70000000001")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant_id):
        row = conn.execute("SELECT id FROM users").fetchone()
        assert row is not None
        conn.execute(
            "INSERT INTO audit_log (tenant_id, user_id, action, reason) "
            "VALUES (%s, %s, 'view_transcript', 'complaint')",
            (tenant_id, row[0]),
        )

    with pytest.raises(psycopg.errors.InsufficientPrivilege), tenant_transaction(conn, tenant_id):
        conn.execute("DELETE FROM audit_log")

    with pytest.raises(psycopg.errors.ForeignKeyViolation), tenant_transaction(conn, tenant_id):
        conn.execute(
            "INSERT INTO audit_log (tenant_id, user_id, action) "
            "VALUES (%s, gen_random_uuid(), 'view_transcript')",
            (tenant_id,),
        )
