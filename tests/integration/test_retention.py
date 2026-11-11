from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core.db.migrate import migrate
from core.jobs.retention import AUDIT_ACTION, sweep_tenant

pytestmark = pytest.mark.integration
NOW = datetime(2026, 11, 9, tzinfo=UTC)


def seed(db: str, name: str, days: int, age_days: int) -> tuple[UUID, UUID]:
    call_id = uuid4()
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "INSERT INTO tenants (name, retention_days) VALUES (%s, %s) RETURNING id", (name, days)
        ).fetchone()
        assert row is not None
        admin.execute(
            "INSERT INTO sample_calls (tenant_id, call_id, at) VALUES (%s, %s, %s)",
            (row[0], call_id, NOW - timedelta(days=age_days)),
        )
    return row[0], call_id


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    with psycopg.connect(database_url) as admin:
        admin.execute("SET LOCAL ROLE app_owner")
        admin.execute(
            "CREATE TABLE sample_calls (tenant_id uuid NOT NULL, call_id uuid, at timestamptz)"
        )
        admin.execute("ALTER TABLE sample_calls ENABLE ROW LEVEL SECURITY")
        admin.execute(
            "CREATE POLICY p ON sample_calls USING (tenant_id = current_tenant()) "
            "WITH CHECK (tenant_id = current_tenant())"
        )
        admin.execute("GRANT SELECT, DELETE ON sample_calls TO app_jobs")
    return database_url


def delete_old(conn: psycopg.Connection, cutoff: datetime) -> Sequence[UUID]:
    rows = conn.execute(
        "DELETE FROM sample_calls WHERE at < %s RETURNING call_id", (cutoff,)
    ).fetchall()
    return [row[0] for row in rows]


def remaining(db: str) -> int:
    with psycopg.connect(db) as admin:
        row = admin.execute("SELECT count(*) FROM sample_calls").fetchone()
    assert row is not None
    return int(row[0])


def test_expired_call_is_deleted_and_journaled(db: str) -> None:
    tenant_id, call_id = seed(db, "a", days=30, age_days=31)
    with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
        assert sweep_tenant(conn, tenant_id, [delete_old], NOW) == 1

    assert remaining(db) == 0
    with psycopg.connect(db) as admin:
        rows = admin.execute("SELECT action, call_id, user_id FROM audit_log").fetchall()
    assert rows == [(AUDIT_ACTION, call_id, None)]


def test_period_is_per_tenant_and_scoped(db: str) -> None:
    long_tenant, _ = seed(db, "long", days=365, age_days=31)
    short_tenant, _ = seed(db, "short", days=30, age_days=31)
    with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
        assert sweep_tenant(conn, long_tenant, [delete_old], NOW) == 0
        assert remaining(db) == 2
        assert sweep_tenant(conn, short_tenant, [delete_old], NOW) == 1
    assert remaining(db) == 1


def test_failure_keeps_data_and_journal_consistent(db: str) -> None:
    tenant_id, _ = seed(db, "a", days=30, age_days=31)

    def broken(conn: psycopg.Connection, cutoff: datetime) -> Sequence[UUID]:
        delete_old(conn, cutoff)
        raise RuntimeError

    with (
        psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn,
        pytest.raises(RuntimeError),
    ):
        sweep_tenant(conn, tenant_id, [broken], NOW)

    assert remaining(db) == 1
    with psycopg.connect(db) as admin:
        assert admin.execute("SELECT count(*) FROM audit_log").fetchone() == (0,)


def test_user_action_cannot_omit_author(db: str) -> None:
    tenant_id, _ = seed(db, "a", days=30, age_days=1)
    with psycopg.connect(db) as admin, pytest.raises(psycopg.errors.CheckViolation):
        admin.execute(
            "INSERT INTO audit_log (tenant_id, action) VALUES (%s, 'view_transcript')",
            (tenant_id,),
        )
