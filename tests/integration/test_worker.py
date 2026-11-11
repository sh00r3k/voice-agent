from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from uuid import UUID

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from apps.worker.__main__ import retention_handler
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.jobs import queue, worker
from core.jobs.queue import Job
from core.jobs.retention import RETENTION_KIND
from core.jobs.worker import (
    Handler,
    PermanentJobError,
    run_maintenance,
    run_once,
    run_worker,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def db(database_url: str) -> str:
    migrate(database_url)
    return database_url


@pytest.fixture
def jobs_url(db: str) -> str:
    return make_conninfo(db, user="app_jobs")


@pytest.fixture
def conn(jobs_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(jobs_url, autocommit=True) as connection:
        yield connection


def tenant(db: str, name: str = "a") -> UUID:
    with psycopg.connect(db) as admin:
        row = admin.execute(
            "INSERT INTO tenants (name) VALUES (%s) RETURNING id", (name,)
        ).fetchone()
    assert row is not None
    return UUID(str(row[0]))


def put(conn: psycopg.Connection, tenant_id: UUID, kind: str = "test") -> None:
    with tenant_transaction(conn, tenant_id):
        queue.enqueue(conn, tenant_id, kind)


def job_rows(db: str, kind: str = "test") -> list[tuple[str, str | None]]:
    with psycopg.connect(db) as admin:
        return admin.execute(
            "SELECT status, last_error FROM jobs WHERE kind = %s", (kind,)
        ).fetchall()


def write_result(conn: psycopg.Connection, job: Job) -> None:
    assert job.tenant_id is not None
    queue.enqueue(conn, job.tenant_id, "result")


def test_success_commits_result_with_completion(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))

    assert run_once(conn, jobs_url, "w", {"test": write_result}) == 1

    assert job_rows(db) == [("done", None)]
    assert job_rows(db, "result") == [("ready", None)]


def test_handler_error_rolls_back_and_retries(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))

    def broken(connection: psycopg.Connection, job: Job) -> None:
        write_result(connection, job)
        raise ValueError("Иванов +79161234567")

    run_once(conn, jobs_url, "w", {"test": broken})

    assert job_rows(db) == [("ready", "handler.valueerror")]
    assert job_rows(db, "result") == []


def test_permanent_error_and_unknown_kind_are_dead(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))
    put(conn, tenant(db, "b"), "unregistered")

    def permanent(_conn: psycopg.Connection, _job: Job) -> None:
        raise PermanentJobError("bad_payload")

    assert run_once(conn, jobs_url, "w", {"test": permanent}, batch=2) == 2

    assert job_rows(db) == [("dead", "bad_payload")]
    assert job_rows(db, "unregistered") == [("dead", "unknown_kind")]


def test_invalid_permanent_code_does_not_crash_worker(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))

    def permanent(_conn: psycopg.Connection, _job: Job) -> None:
        raise PermanentJobError("Иванов +79161234567")

    run_once(conn, jobs_url, "w", {"test": permanent})

    assert job_rows(db) == [("dead", "invalid_error_code")]


def test_handler_runs_in_its_tenants_context(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    a, b = tenant(db, "a"), tenant(db, "b")
    put(conn, a)
    seen: list[list[tuple[UUID]]] = []

    def read_tenants(connection: psycopg.Connection, _job: Job) -> None:
        seen.append(connection.execute("SELECT id FROM tenants").fetchall())

    run_once(conn, jobs_url, "w", {"test": read_tenants})

    assert seen == [[(a,)]]
    assert b not in {row[0] for row in seen[0]}
    assert conn.execute("SELECT count(*) FROM tenants").fetchone() == (0,)


def test_expired_lease_discards_handler_result(
    db: str, jobs_url: str, conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(conn, tenant(db))
    monkeypatch.setattr(worker, "_heartbeat", _no_heartbeat)

    def expire_then_write(connection: psycopg.Connection, job: Job) -> None:
        write_result(connection, job)
        with psycopg.connect(db) as admin:
            admin.execute("UPDATE jobs SET locked_until = now() - interval '1 second'")

    run_once(conn, jobs_url, "w", {"test": expire_then_write})

    assert job_rows(db, "result") == []
    assert job_rows(db)[0][0] == "running"


@worker.contextmanager
def _no_heartbeat(*_args: object) -> Iterator[None]:
    yield


def test_statement_timeout_is_the_jobs_failure_and_keeps_connection(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))

    def slow_sql(connection: psycopg.Connection, _job: Job) -> None:
        connection.execute("SELECT pg_sleep(5)")

    run_once(conn, jobs_url, "w", {"test": slow_sql}, max_runtime_seconds=0.2)

    assert job_rows(db) == [("ready", "handler.querycanceled")]
    assert not conn.closed


def test_failure_to_record_does_not_crash_or_log_text(
    db: str,
    jobs_url: str,
    conn: psycopg.Connection,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    put(conn, tenant(db))

    def broken(_conn: psycopg.Connection, _job: Job) -> None:
        raise ValueError("Иванов +79161234567")

    def refuse(*_args: object, **_kwargs: object) -> str:
        raise psycopg.errors.ReadOnlySqlTransaction("Иванов +79161234567")

    monkeypatch.setattr(queue, "fail", refuse)

    assert run_once(conn, jobs_url, "w", {"test": broken}) == 1

    assert "job.failure_not_recorded" in [r.getMessage() for r in caplog.records]
    assert "Иванов" not in caplog.text
    assert job_rows(db)[0][0] == "running"


@pytest.mark.parametrize("name", ["Err12345", "Ошибка"])
def test_unusual_exception_names_still_record(
    db: str, jobs_url: str, conn: psycopg.Connection, name: str
) -> None:
    put(conn, tenant(db))
    error_type = type(name, (Exception,), {})

    def broken(_conn: psycopg.Connection, _job: Job) -> None:
        raise error_type

    run_once(conn, jobs_url, "w", {"test": broken})

    assert job_rows(db)[0][0] == "ready"


def test_worker_reconnects_after_losing_its_connection(
    db: str, jobs_url: str, conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "_RECONNECT_SECONDS", 0.05)
    tenant_id = tenant(db)
    put(conn, tenant_id, "kill")
    put(conn, tenant_id, "test")
    stop = threading.Event()

    def kill_own_backend(connection: psycopg.Connection, _job: Job) -> None:
        with psycopg.connect(db, autocommit=True) as admin:
            admin.execute("SELECT pg_terminate_backend(%s)", (connection.info.backend_pid,))
        connection.execute("SELECT 1")

    handlers: dict[str, Handler] = {
        "kill": kill_own_backend,
        "test": lambda _c, _j: stop.set(),
    }
    outcome: list[bool] = []
    thread = threading.Thread(
        target=lambda: outcome.append(
            run_worker(jobs_url, "w", handlers, stop, idle_seconds=0.05)
        ),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=15)

    assert not thread.is_alive()
    assert outcome == [True]
    assert job_rows(db) == [("done", None)]
    assert job_rows(db, "kill")[0][0] == "running"


def test_lost_maintenance_rights_stop_the_process(db: str) -> None:
    with psycopg.connect(db, autocommit=True) as admin:
        admin.execute("REVOKE EXECUTE ON FUNCTION reap_expired(int) FROM app_reaper")
    stop = threading.Event()

    ok = run_maintenance(make_conninfo(db, user="app_reaper"), stop, reap_seconds=0.05)

    assert ok is False
    assert stop.is_set()


def test_maintenance_reaps_and_schedules(db: str) -> None:
    tenant(db)
    stop = threading.Event()
    timer = threading.Timer(0.3, stop.set)
    timer.start()

    assert run_maintenance(make_conninfo(db, user="app_reaper"), stop, reap_seconds=0.05)
    timer.join()

    assert job_rows(db, RETENTION_KIND) == [("ready", None)]


def test_retention_is_not_rescheduled_after_done_the_same_day(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    tenant(db)
    with psycopg.connect(make_conninfo(db, user="app_reaper"), autocommit=True) as reaper:
        reaper.execute("SELECT schedule_retention()")
        run_once(conn, jobs_url, "w", {RETENTION_KIND: retention_handler})
        reaper.execute("SET datestyle = 'German'")
        assert reaper.execute("SELECT schedule_retention()").fetchone() == (0,)


def test_hung_handler_ends_the_process(
    db: str, jobs_url: str, conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(conn, tenant(db))
    hung: list[int] = []
    monkeypatch.setattr(worker, "_hard_exit", lambda job: hung.append(job.id))

    def hang(_conn: psycopg.Connection, _job: Job) -> None:
        time.sleep(2.0)

    run_once(conn, jobs_url, "w", {"test": hang}, lease_seconds=1, max_runtime_seconds=0.1)

    assert len(hung) == 1


def test_heartbeat_survives_losing_its_connection(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))

    def slow_with_heartbeat_loss(connection: psycopg.Connection, _job: Job) -> None:
        time.sleep(0.5)
        with psycopg.connect(db, autocommit=True) as admin:
            admin.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE usename = 'app_jobs' AND datname = current_database() AND pid <> %s",
                (connection.info.backend_pid,),
            )
        time.sleep(2.0)

    run_once(conn, jobs_url, "w", {"test": slow_with_heartbeat_loss}, lease_seconds=1)

    assert job_rows(db) == [("done", None)]


def test_heartbeat_keeps_slow_handler_alive(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    put(conn, tenant(db))

    def slow(_conn: psycopg.Connection, _job: Job) -> None:
        time.sleep(2.5)

    run_once(conn, jobs_url, "w", {"test": slow}, lease_seconds=1)

    assert job_rows(db) == [("done", None)]


def test_run_worker_stops_on_signal(db: str, jobs_url: str, conn: psycopg.Connection) -> None:
    put(conn, tenant(db))
    stop = threading.Event()
    handlers: dict[str, Handler] = {"test": lambda _c, _j: stop.set()}

    thread = threading.Thread(
        target=run_worker,
        args=(jobs_url, "w", handlers, stop),
        kwargs={"idle_seconds": 0.05},
        daemon=True,
    )
    thread.start()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert job_rows(db) == [("done", None)]


def test_retention_is_scheduled_once_and_runs_through_worker(
    db: str, jobs_url: str, conn: psycopg.Connection
) -> None:
    tenant(db, "a")
    tenant(db, "b")
    with psycopg.connect(make_conninfo(db, user="app_reaper"), autocommit=True) as reaper:
        assert reaper.execute("SELECT schedule_retention()").fetchone() == (2,)
        assert reaper.execute("SELECT schedule_retention()").fetchone() == (0,)

    assert run_once(conn, jobs_url, "w", {RETENTION_KIND: retention_handler}, batch=2) == 2

    assert job_rows(db, RETENTION_KIND) == [("done", None), ("done", None)]


def test_application_roles_cannot_schedule_retention(jobs_url: str) -> None:
    with (
        psycopg.connect(jobs_url, autocommit=True) as connection,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
    ):
        connection.execute("SELECT schedule_retention()")
