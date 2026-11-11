"""Job worker: runs each handler in its tenant's transaction, atomically with completion.

Failure policy. A failed statement on a live connection is the job's failure. A lost
connection reconnects, and the reaper requeues the job. Anything else in the loop is fatal:
the process exits non-zero for its supervisor. Errors are logged by type only, because
exception text and tracebacks can carry personal data (SR-1).
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager

import psycopg

from core.db.tenant import tenant_transaction
from core.jobs import queue
from core.jobs.queue import Job, LeaseLost
from core.security.logs import is_error_code

logger = logging.getLogger(__name__)

Handler = Callable[[psycopg.Connection, Job], None]
_Step = Callable[[psycopg.Connection], bool]

DEFAULT_MAX_RUNTIME_SECONDS = 300.0
_RECONNECT_SECONDS = 5.0
_CONNECT_TIMEOUT_SECONDS = 5
_HEARTBEAT_JOIN_SECONDS = 5.0
_HUNG_EXIT_CODE = 70


class PermanentJobError(Exception):
    """Retrying cannot help. ``code`` is a machine code without personal data."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code if is_error_code(code) else "invalid_error_code"


class _ConnectionGone(psycopg.OperationalError):
    """The worker's connection is dead. Carries no text from the original error."""


def _error_code(error: BaseException, prefix: str = "handler") -> str:
    name = re.sub(r"[^a-z_]", "", type(error).__name__.lower()) or "unknown"
    return f"{prefix}.{name}"


def _hard_exit(job: Job) -> None:
    """A hung handler cannot be interrupted from Python, so the process ends."""
    logger.critical("job.handler_hung", extra={"job_id": job.id})
    logging.shutdown()
    os._exit(_HUNG_EXIT_CODE)


def _is_dead(conn: psycopg.Connection) -> bool:
    return conn.closed or conn.broken


@contextmanager
def _job_transaction(
    conn: psycopg.Connection, job: Job, max_runtime_seconds: float
) -> Iterator[None]:
    timeout_ms = str(int(max_runtime_seconds * 1000))
    # The tenant block must be outermost: a nested one is refused without the same context.
    with conn.transaction() if job.tenant_id is None else tenant_transaction(conn, job.tenant_id):
        conn.execute("SELECT set_config('statement_timeout', %s, true)", (timeout_ms,))
        yield


@contextmanager
def _heartbeat(
    conninfo: str, job: Job, lease_seconds: int, max_runtime_seconds: float
) -> Iterator[None]:
    """Extend the lease from a separate connection while the handler's transaction is open.

    Extension stops at the runtime limit plus one lease, which exits a hung process.
    """
    stop = threading.Event()
    deadline = time.monotonic() + max_runtime_seconds + lease_seconds

    def beat() -> None:
        conn: psycopg.Connection | None = None
        try:
            while not stop.wait(lease_seconds / 3):
                if time.monotonic() > deadline:
                    _hard_exit(job)
                    return
                try:
                    if conn is None or _is_dead(conn):
                        conn = psycopg.connect(
                            conninfo, autocommit=True, connect_timeout=_CONNECT_TIMEOUT_SECONDS
                        )
                    queue.extend(conn, job, lease_seconds)
                except LeaseLost:
                    if not stop.is_set():
                        logger.warning("job.heartbeat_lease_lost", extra={"job_id": job.id})
                    return
                except psycopg.Error as error:
                    # Retry on the next beat; a lease survives two missed beats.
                    code = _error_code(error, "heartbeat")
                    logger.warning(
                        "job.heartbeat_failed", extra={"job_id": job.id, "error_code": code}
                    )
        finally:
            if conn is not None:
                conn.close()

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(_HEARTBEAT_JOIN_SECONDS)


def _record_failure(conn: psycopg.Connection, job: Job, code: str, *, permanent: bool) -> None:
    try:
        queue.fail(conn, job, code, permanent=permanent)
    except LeaseLost:
        logger.warning("job.lease_lost", extra={"job_id": job.id})
    except Exception as error:
        if _is_dead(conn):
            raise _ConnectionGone from None
        # The lease expires and the reaper requeues the job.
        logger.error(
            "job.failure_not_recorded",
            extra={"job_id": job.id, "error_code": _error_code(error, "record")},
        )


def process(
    conn: psycopg.Connection,
    conninfo: str,
    job: Job,
    handlers: Mapping[str, Handler],
    lease_seconds: int,
    max_runtime_seconds: float = DEFAULT_MAX_RUNTIME_SECONDS,
) -> None:
    handler = handlers.get(job.kind)
    try:
        if handler is None:
            raise PermanentJobError("unknown_kind")
        with (
            _heartbeat(conninfo, job, lease_seconds, max_runtime_seconds),
            _job_transaction(conn, job, max_runtime_seconds),
        ):
            handler(conn, job)
            queue.complete(conn, job)
    except LeaseLost:
        logger.warning("job.lease_lost", extra={"job_id": job.id})
    except PermanentJobError as error:
        _record_failure(conn, job, error.code, permanent=True)
    except Exception as error:
        if _is_dead(conn):
            raise _ConnectionGone from None
        _record_failure(conn, job, _error_code(error), permanent=False)


def run_once(
    conn: psycopg.Connection,
    conninfo: str,
    worker_id: str,
    handlers: Mapping[str, Handler],
    *,
    # One at a time: a heartbeat covers only the job being run, so a batch tail could expire.
    batch: int = 1,
    lease_seconds: int = queue.DEFAULT_LEASE_SECONDS,
    tenant_limit: int = queue.DEFAULT_TENANT_LIMIT,
    max_runtime_seconds: float = DEFAULT_MAX_RUNTIME_SECONDS,
) -> int:
    jobs = queue.claim(
        conn, worker_id, batch, lease_seconds=lease_seconds, tenant_limit=tenant_limit
    )
    for job in jobs:
        process(conn, conninfo, job, handlers, lease_seconds, max_runtime_seconds)
    return len(jobs)


def _loop(conninfo: str, stop: threading.Event, idle_seconds: float, step: _Step) -> bool:
    """Run ``step`` until stopped. Return False after a fatal error, which also sets ``stop``."""
    while not stop.is_set():
        try:
            with psycopg.connect(
                conninfo, autocommit=True, connect_timeout=_CONNECT_TIMEOUT_SECONDS
            ) as conn:
                while not stop.is_set():
                    if not step(conn):
                        stop.wait(idle_seconds)
        except psycopg.OperationalError:
            logger.error("job.database_unavailable", extra={"error_code": "db.unavailable"})
            stop.wait(_RECONNECT_SECONDS)
        except Exception as error:
            logger.critical("worker.fatal", extra={"error_code": _error_code(error, "worker")})
            stop.set()
            return False
    return True


def run_worker(
    conninfo: str,
    worker_id: str,
    handlers: Mapping[str, Handler],
    stop: threading.Event,
    *,
    idle_seconds: float = 1.0,
) -> bool:
    """Process jobs until ``stop`` is set. Return False after a fatal error."""

    def step(conn: psycopg.Connection) -> bool:
        return run_once(conn, conninfo, worker_id, handlers) > 0

    return _loop(conninfo, stop, idle_seconds, step)


def run_maintenance(
    conninfo: str,
    stop: threading.Event,
    *,
    reap_seconds: float = 15.0,
    retention_every: int = 240,
) -> bool:
    """Reap expired leases and schedule retention; scheduling is deduplicated per UTC day."""
    ticks = 0

    def step(conn: psycopg.Connection) -> bool:
        nonlocal ticks
        queue.reap(conn)
        if ticks % retention_every == 0:
            conn.execute("SELECT schedule_retention()")
        ticks += 1
        return False

    return _loop(conninfo, stop, reap_seconds, step)
