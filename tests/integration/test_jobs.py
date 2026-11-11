from __future__ import annotations

import hashlib
import hmac
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from uuid import UUID

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.jobs import queue, webhooks
from core.jobs.queue import LeaseLost

pytestmark = pytest.mark.integration


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def jobs_conn(db: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
        yield conn


def tenant(db: str, name: str = "a") -> UUID:
    with psycopg.connect(db) as admin:
        row = admin.execute("INSERT INTO tenants (name) VALUES (%s) RETURNING id", (name,))
        result = row.fetchone()
    assert result is not None
    return UUID(str(result[0]))


def put(conn: psycopg.Connection, tenant_id: UUID, count: int = 1, **kwargs: object) -> None:
    with tenant_transaction(conn, tenant_id):
        for _ in range(count):
            queue.enqueue(conn, tenant_id, "test", **kwargs)  # type: ignore[arg-type]


def expire(db: str, job_id: int) -> None:
    with psycopg.connect(db) as admin:
        admin.execute(
            "UPDATE jobs SET locked_until = now() - interval '1 second' WHERE id = %s", (job_id,)
        )


def status(db: str, job_id: int) -> str:
    with psycopg.connect(db) as admin:
        row = admin.execute("SELECT status FROM jobs WHERE id = %s", (job_id,)).fetchone()
    assert row is not None
    return str(row[0])


def test_enqueue_rolls_back_with_transaction(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id = tenant(db)

    class Boom(Exception):
        pass

    with pytest.raises(Boom), tenant_transaction(jobs_conn, tenant_id):
        queue.enqueue(jobs_conn, tenant_id, "test")
        raise Boom

    assert queue.claim(jobs_conn, "w") == []


def test_twenty_workers_never_share_a_job(db: str, jobs_conn: psycopg.Connection) -> None:
    tenants = [tenant(db, str(i)) for i in range(4)]
    for tenant_id in tenants:
        put(jobs_conn, tenant_id, 50)

    def work(worker: int) -> list[int]:
        taken: list[int] = []
        idle = 0
        with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
            while idle < 20:
                claimed = queue.claim(conn, f"w{worker}", 2, tenant_limit=1000)
                idle = 0 if claimed else idle + 1
                for job in claimed:
                    taken.append(job.id)
                    queue.complete(conn, job)
        return taken

    with ThreadPoolExecutor(20) as pool:
        results = list(pool.map(work, range(20)))

    counts = Counter(job_id for taken in results for job_id in taken)
    assert len(counts) == 200
    assert set(counts.values()) == {1}


def test_tenant_limit_holds_under_concurrency(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id = tenant(db)
    put(jobs_conn, tenant_id, 100)

    def work(worker: int) -> list[queue.Job]:
        with psycopg.connect(make_conninfo(db, user="app_jobs"), autocommit=True) as conn:
            return [
                job
                for _ in range(5)
                for job in queue.claim(conn, f"w{worker}", 3, tenant_limit=5)
            ]

    with ThreadPoolExecutor(20) as pool:
        claimed = [job for jobs in pool.map(work, range(20)) for job in jobs]

    assert len(claimed) == 5


def test_late_done_after_expiry_is_rejected(db: str, jobs_conn: psycopg.Connection) -> None:
    put(jobs_conn, tenant(db))
    job = queue.claim(jobs_conn, "w")[0]
    expire(db, job.id)

    with pytest.raises(LeaseLost):
        queue.complete(jobs_conn, job)
    assert status(db, job.id) == "running"


def test_zombie_done_after_reclaim_by_same_worker_is_rejected(
    db: str, jobs_conn: psycopg.Connection
) -> None:
    put(jobs_conn, tenant(db))
    first = queue.claim(jobs_conn, "w")[0]
    expire(db, first.id)
    with psycopg.connect(make_conninfo(db, user="app_reaper"), autocommit=True) as reaper:
        assert queue.reap(reaper) == (1, 0)
    second = queue.claim(jobs_conn, "w")[0]
    assert second.id == first.id
    assert second.attempts == 2

    with pytest.raises(LeaseLost):
        queue.complete(jobs_conn, first)
    queue.complete(jobs_conn, second)
    assert status(db, first.id) == "done"


def test_lost_lease_rolls_back_handler_result(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id = tenant(db)
    put(jobs_conn, tenant_id)
    job = queue.claim(jobs_conn, "w")[0]
    expire(db, job.id)

    with pytest.raises(LeaseLost), tenant_transaction(jobs_conn, tenant_id):
        queue.enqueue(jobs_conn, tenant_id, "handler_result")
        queue.complete(jobs_conn, job)

    with psycopg.connect(db) as admin:
        row = admin.execute("SELECT count(*) FROM jobs WHERE kind = 'handler_result'").fetchone()
    assert row == (0,)


def test_extend_keeps_lease_alive(db: str, jobs_conn: psycopg.Connection) -> None:
    put(jobs_conn, tenant(db))
    job = queue.claim(jobs_conn, "w", lease_seconds=1)[0]
    queue.extend(jobs_conn, job, 120)
    with psycopg.connect(make_conninfo(db, user="app_reaper"), autocommit=True) as reaper:
        assert queue.reap(reaper) == (0, 0)
    queue.complete(jobs_conn, job)


def test_future_job_is_not_claimed(db: str, jobs_conn: psycopg.Connection) -> None:
    put(jobs_conn, tenant(db), run_at=datetime.now(UTC) + timedelta(hours=1))
    assert queue.claim(jobs_conn, "w") == []


def test_dedupe_blocks_only_unfinished_jobs(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id = tenant(db)
    with tenant_transaction(jobs_conn, tenant_id):
        assert queue.enqueue(jobs_conn, tenant_id, "test", dedupe_key="k") is not None
        assert queue.enqueue(jobs_conn, tenant_id, "test", dedupe_key="k") is None

    queue.complete(jobs_conn, queue.claim(jobs_conn, "w")[0])

    with tenant_transaction(jobs_conn, tenant_id):
        assert queue.enqueue(jobs_conn, tenant_id, "test", dedupe_key="k") is not None


def test_small_tenant_is_served_despite_large_backlog(
    db: str, jobs_conn: psycopg.Connection
) -> None:
    big, small = tenant(db, "big"), tenant(db, "small")
    put(jobs_conn, big, 300)
    put(jobs_conn, small)

    claimed = queue.claim(jobs_conn, "w", 5, tenant_limit=3)

    assert Counter(job.tenant_id for job in claimed) == {big: 3, small: 1}


def test_priority_orders_within_tenant(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id = tenant(db)
    put(jobs_conn, tenant_id, priority=100, dedupe_key="low")
    put(jobs_conn, tenant_id, priority=10, dedupe_key="high")

    job = queue.claim(jobs_conn, "w")[0]
    with psycopg.connect(db) as admin:
        row = admin.execute("SELECT priority FROM jobs WHERE id = %s", (job.id,)).fetchone()
    assert row == (10,)


def test_failure_backs_off_then_dies(db: str, jobs_conn: psycopg.Connection) -> None:
    tenant_id = tenant(db)
    put(jobs_conn, tenant_id)
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET max_attempts = 2")

    job = queue.claim(jobs_conn, "w")[0]
    assert queue.fail(jobs_conn, job, "provider.timeout") == "ready"
    assert queue.claim(jobs_conn, "w") == []

    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET run_at = now()")
    job = queue.claim(jobs_conn, "w")[0]
    assert queue.fail(jobs_conn, job, "provider.timeout") == "dead"


def test_permanent_failure_dies_immediately_and_alerts(
    db: str, jobs_conn: psycopg.Connection, caplog: pytest.LogCaptureFixture
) -> None:
    put(jobs_conn, tenant(db))
    job = queue.claim(jobs_conn, "w")[0]
    assert queue.fail(jobs_conn, job, "bad_payload", permanent=True) == "dead"
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == ["job.dead"]


def test_failure_rejects_free_text(db: str, jobs_conn: psycopg.Connection) -> None:
    put(jobs_conn, tenant(db))
    job = queue.claim(jobs_conn, "w")[0]
    with pytest.raises(ValueError, match="machine code"):
        queue.fail(jobs_conn, job, "Иванов не ответил")


def test_reaper_kills_job_out_of_attempts(db: str, jobs_conn: psycopg.Connection) -> None:
    put(jobs_conn, tenant(db))
    with psycopg.connect(db) as admin:
        admin.execute("UPDATE jobs SET max_attempts = 1")
    job = queue.claim(jobs_conn, "w")[0]
    expire(db, job.id)
    with psycopg.connect(make_conninfo(db, user="app_reaper"), autocommit=True) as reaper:
        assert queue.reap(reaper) == (0, 1)
    assert status(db, job.id) == "dead"


def test_tenant_cannot_read_other_tenants_jobs(db: str, jobs_conn: psycopg.Connection) -> None:
    a, b = tenant(db, "a"), tenant(db, "b")
    put(jobs_conn, b)
    with tenant_transaction(jobs_conn, a):
        assert jobs_conn.execute("SELECT count(*) FROM jobs").fetchone() == (0,)
    with tenant_transaction(jobs_conn, b):
        assert jobs_conn.execute("SELECT count(*) FROM jobs").fetchone() == (1,)


def signed(body: bytes) -> str:
    return hmac.new(b"s3", body, hashlib.sha256).hexdigest()


def inbox_count(db: str) -> int:
    with psycopg.connect(db) as admin:
        row = admin.execute("SELECT count(*) FROM webhook_inbox").fetchone()
    assert row is not None
    return int(row[0])


def test_webhook_duplicate_does_not_change_state(db: str) -> None:
    def deliver(conn: psycopg.Connection, body: bytes) -> bool:
        return webhooks.accept(
            conn, secret=b"s3", body=body, signature=signed(body), provider="p",
            event_id=lambda event: str(event["id"]),
        )

    with psycopg.connect(make_conninfo(db, user="app_api"), autocommit=True) as conn:
        first = deliver(conn, b'{"id": 1, "a": 1}')
        second = deliver(conn, b'{"id": 1, "a": 2}')

    assert (first, second) == (True, False)
    with psycopg.connect(db) as admin:
        assert admin.execute("SELECT payload FROM webhook_inbox").fetchall() == [
            ({"id": 1, "a": 1},)
        ]


def test_webhook_bad_signature_is_not_stored(db: str) -> None:
    with (
        psycopg.connect(make_conninfo(db, user="app_api"), autocommit=True) as conn,
        pytest.raises(webhooks.InvalidSignature),
    ):
        webhooks.accept(
            conn, secret=b"s3", body=b"{}", signature="0" * 64,
            provider="p", event_id=lambda _event: "1",
        )

    assert inbox_count(db) == 0
