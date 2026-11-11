from __future__ import annotations

from datetime import UTC, datetime

import psycopg
import pytest

from core.db.migrate import migrate
from core.ops.metrics import collect
from core.ops.partitions import maintain

pytestmark = pytest.mark.integration
NOW = datetime(2026, 11, 10, tzinfo=UTC)


def as_monitor(database_url: str) -> psycopg.Connection:
    conn = psycopg.connect(database_url, autocommit=True)
    conn.execute("SET ROLE app_monitor")
    return conn


def test_monitor_sees_queue_age_but_not_payload(database_url: str) -> None:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute(
            "INSERT INTO jobs (kind, payload, run_at) "
            "VALUES ('test', '{\"phone\": \"synthetic\"}', now() - interval '3 minutes')"
        )
    with as_monitor(database_url) as conn:
        stats = collect(conn)
        assert stats.ready_jobs == 1 and stats.oldest_ready_age_seconds > 120
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("SELECT payload FROM jobs")


def test_partitions_created_ahead_and_old_empty_ones_dropped(database_url: str) -> None:
    migrate(database_url)
    with psycopg.connect(database_url, autocommit=True) as admin:
        admin.execute("SET ROLE app_owner")
        admin.execute(
            "CREATE TABLE t_calls (id uuid, started_at timestamptz NOT NULL) "
            "PARTITION BY RANGE (started_at)"
        )
        admin.execute(
            "CREATE TABLE calls_old_empty PARTITION OF t_calls "
            "FOR VALUES FROM ('2025-01-01 00:00+00') TO ('2025-02-01 00:00+00')"
        )
        admin.execute(
            "CREATE TABLE calls_old_full PARTITION OF t_calls "
            "FOR VALUES FROM ('2025-02-01 00:00+00') TO ('2025-03-01 00:00+00')"
        )
        admin.execute("INSERT INTO t_calls VALUES (gen_random_uuid(), '2025-02-10 00:00+00')")
        admin.execute("RESET ROLE")
        admin.execute("INSERT INTO tenants (name, retention_days) VALUES ('synthetic', 90)")
    with psycopg.connect(database_url) as conn:
        report = maintain(conn, NOW, "t_calls")
        again = maintain(conn, NOW, "t_calls")
    months = ("2026_11", "2026_12", "2027_01", "2027_02")
    assert report.created == tuple(f"t_calls_{month}" for month in months)
    assert report.dropped == ("calls_old_empty",)
    assert report.blocked == ("calls_old_full",)
    assert again.created == () and again.dropped == ()
