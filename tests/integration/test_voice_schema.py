"""Call tables: partitions, foreign keys including the partition key, and tenant isolation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core.db.migrate import migrate
from core.db.tenant import tenant_transaction

pytestmark = pytest.mark.integration
Connect = Callable[[str], psycopg.Connection]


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


def seed(db: str, name: str, number: str) -> tuple[UUID, UUID]:
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "INSERT INTO tenants (name) VALUES (%s) RETURNING id", (name,)
        ).fetchone()
        assert row is not None
        tenant = row[0]
        row = admin.execute(
            "INSERT INTO locations (tenant_id, name) VALUES (%s, 'main') RETURNING id", (tenant,)
        ).fetchone()
        assert row is not None
        location = row[0]
        admin.execute(
            "INSERT INTO phone_numbers (tenant_id, location_id, e164) VALUES (%s, %s, %s)",
            (tenant, location, number),
        )
    return tenant, location


def insert_call(
    conn: psycopg.Connection,
    tenant: UUID,
    location: UUID,
    started: datetime | None = None,
    worker: str = "w1",
) -> tuple[UUID, datetime]:
    call_id, started_at = uuid4(), started or datetime.now(UTC)
    conn.execute(
        "INSERT INTO calls (id, tenant_id, location_id, started_at, worker_id) "
        "VALUES (%s, %s, %s, %s, %s)",
        (call_id, tenant, location, started_at, worker),
    )
    return call_id, started_at


def test_calls_is_partitioned_with_composite_key(db: str) -> None:
    with psycopg.connect(db) as admin:
        kind = admin.execute(
            "SELECT relkind FROM pg_class WHERE relname = 'calls'"
        ).fetchone()
        key = admin.execute(
            "SELECT array_agg(a.attname ORDER BY k.ord) FROM pg_index i "
            "CROSS JOIN LATERAL unnest(i.indkey) WITH ORDINALITY k(attnum, ord) "
            "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
            "WHERE i.indrelid = 'calls'::regclass AND i.indisprimary"
        ).fetchone()
        partitions = admin.execute(
            "SELECT count(*) FROM pg_inherits WHERE inhparent = 'calls'::regclass"
        ).fetchone()

    assert kind == ("p",)
    assert key == (["id", "started_at"],)
    assert partitions is not None and partitions[0] >= 37


def test_call_row_lands_in_its_month_partition(db: str, connect: Connect) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant):
        insert_call(conn, tenant, location)

    with psycopg.connect(db) as admin:
        name = admin.execute("SELECT tableoid::regclass::text FROM calls").fetchone()
    month = datetime.now(UTC).strftime("%Y_%m")
    assert name == (f"calls_{month}",)


def test_far_future_call_lands_in_the_default_partition(db: str, connect: Connect) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant):
        insert_call(conn, tenant, location, datetime(2099, 1, 1, tzinfo=UTC))

    with psycopg.connect(db) as admin:
        name = admin.execute("SELECT tableoid::regclass::text FROM calls").fetchone()
    assert name == ("calls_default",)


def test_requests_fk_includes_partition_key_and_tenant(db: str, connect: Connect) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant):
        call_id, started = insert_call(conn, tenant, location)
    voice = connect("app_voice")
    with tenant_transaction(voice, tenant):
        voice.execute(
            "INSERT INTO requests (tenant_id, location_id, call_id, call_started_at, kind, reason)"
            " VALUES (%s, %s, %s, %s, 'callback', 'busy')",
            (tenant, location, call_id, started),
        )

    with pytest.raises(psycopg.errors.ForeignKeyViolation), tenant_transaction(voice, tenant):
        voice.execute(
            "INSERT INTO requests (tenant_id, location_id, call_id, call_started_at, kind, reason)"
            " VALUES (%s, %s, %s, %s, 'callback', 'busy')",
            (tenant, location, uuid4(), started),
        )


def test_tenant_a_cannot_see_tenant_b_calls_or_requests(db: str, connect: Connect) -> None:
    tenant_a, location_a = seed(db, "a", "+70000000001")
    tenant_b, _ = seed(db, "b", "+70000000002")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant_a):
        insert_call(conn, tenant_a, location_a)

    with tenant_transaction(conn, tenant_b):
        assert conn.execute("SELECT count(*) FROM calls").fetchone() == (0,)
    with tenant_transaction(conn, tenant_a):
        assert conn.execute("SELECT count(*) FROM calls").fetchone() == (1,)
    # No context at all: zero rows, not an error (SR-3).
    assert conn.execute("SELECT count(*) FROM calls").fetchone() == (0,)


def test_app_role_cannot_read_a_partition_directly(db: str, connect: Connect) -> None:
    month = datetime.now(UTC).strftime("%Y_%m")
    conn = connect("app_api")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute(f"SELECT * FROM calls_{month}")


def test_transfer_target_must_differ_from_forwarded_number(db: str, connect: Connect) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    conn = connect("app_api")
    with pytest.raises(psycopg.errors.CheckViolation), tenant_transaction(conn, tenant):
        conn.execute(
            "INSERT INTO voice_settings (location_id, tenant_id, forwarded_number, "
            "transfer_target, forwarding_mode, greeting, disclosure) "
            "VALUES (%s, %s, '+70000000005', '+70000000005', 'busy', 'g', 'd')",
            (location, tenant),
        )


def test_stale_calls_is_reaper_only_and_returns_identifiers(db: str, connect: Connect) -> None:
    tenant, location = seed(db, "a", "+70000000001")
    conn = connect("app_api")
    with tenant_transaction(conn, tenant):
        insert_call(conn, tenant, location, datetime(2020, 1, 1, tzinfo=UTC))

    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        connect("app_voice").execute("SELECT * FROM stale_calls(10, 0)")

    rows = connect("app_reaper").execute("SELECT * FROM stale_calls(10, 0)").fetchall()
    assert len(rows) == 1 and rows[0][1] == tenant and rows[0][3] == "w1"
