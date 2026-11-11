"""Job worker process: python -m apps.worker

Requires DATABASE_URL_JOBS (role app_jobs) and DATABASE_URL_REAPER (role app_reaper).
QA runs when QA_LLM_URL is set (see core.qa.llm.model_from_env). Booking integrations run when
BOOKING_ADAPTER_FACTORY names a ``module:callable`` that returns an AdapterFactory. Without
them the corresponding handlers are not registered: their jobs end up dead, which for QA
puts the call in manual review.
"""

from __future__ import annotations

import importlib
import logging
import os
import signal
import socket
import sys
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from types import FrameType
from typing import cast
from uuid import UUID

import psycopg

from apps.voice.store import CALL_ENDED_KIND
from apps.worker import retention
from apps.worker.sync import run_sync_scheduler
from core.integrations.jobs import (
    AdapterFactory,
    SyncSettings,
    build_handlers,
    load_adapter_factory,
)
from core.jobs.queue import Job
from core.jobs.retention import RETENTION_KIND, RetentionTarget, sweep_tenant
from core.jobs.worker import Handler, PermanentJobError, run_maintenance, run_worker
from core.metering.minutes import record_call_usage
from core.outbound.dialer import build_handlers as build_outbound_handlers
from core.outbound.telephony import OutboundTelephony
from core.qa.call_source import PgCallSource
from core.qa.job import make_handler
from core.qa.llm import model_from_env
from core.qa.store import QA_KIND
from core.security.allowlist import enforce_from_env
from core.security.logs import configure_logging

logger = logging.getLogger(__name__)

RETENTION_TARGETS: Sequence[RetentionTarget] = retention.TARGETS


def retention_handler(conn: psycopg.Connection, job: Job) -> None:
    if job.tenant_id is None:
        raise PermanentJobError("retention.no_tenant")
    sweep_tenant(conn, job.tenant_id, RETENTION_TARGETS, datetime.now(UTC))


def call_ended_handler(conn: psycopg.Connection, job: Job) -> None:
    """Record billable bot time once the call is closed. Safe to redeliver (AR-5)."""
    if job.tenant_id is None:
        raise PermanentJobError("call.no_tenant")
    try:
        call_id = UUID(str(job.payload["call_id"]))
        started_at = datetime.fromisoformat(str(job.payload["started_at"]))
    except (KeyError, ValueError):
        raise PermanentJobError("call.bad_payload") from None
    row = conn.execute(
        "SELECT location_id, ended_at, transferred_at FROM calls "
        "WHERE id = %s AND started_at = %s",
        (call_id, started_at),
    ).fetchone()
    if row is None or row[1] is None:
        raise PermanentJobError("call.not_finished")
    record_call_usage(
        conn,
        tenant_id=job.tenant_id,
        location_id=row[0],
        call_id=call_id,
        started_at=started_at,
        ended_at=row[1],
        transferred_at=row[2],
    )


def _qa_handlers(env: Mapping[str, str]) -> dict[str, Handler]:
    if not env.get("QA_LLM_URL"):
        logger.warning("worker.qa_disabled", extra={"error_code": "qa.no_model"})
        return {}
    return {QA_KIND: make_handler(PgCallSource(), model_from_env(env))}


def load_telephony(env: Mapping[str, str]) -> OutboundTelephony | None:
    """Service calls run when OUTBOUND_TELEPHONY_FACTORY names a ``module:callable``."""
    spec = env.get("OUTBOUND_TELEPHONY_FACTORY")
    if not spec:
        logger.warning("worker.outbound_disabled", extra={"error_code": "outbound.no_telephony"})
        return None
    module_name, _, attribute = spec.partition(":")
    make = getattr(importlib.import_module(module_name), attribute)
    return cast(OutboundTelephony, make(env))


def registry(
    env: Mapping[str, str],
    adapters: AdapterFactory | None = None,
    *,
    telephony: OutboundTelephony | None = None,
    jobs_url: str | None = None,
) -> dict[str, Handler]:
    handlers: dict[str, Handler] = {
        RETENTION_KIND: retention_handler,
        CALL_ENDED_KIND: call_ended_handler,
        **_qa_handlers(env),
    }
    if adapters is not None:
        handlers.update(build_handlers(adapters))
    if telephony is not None and jobs_url is not None:
        # Without the secret a call could not prove it is a service call: refuse to start.
        secret = env["MEDIA_TOKEN_SECRET"].encode()
        handlers.update(build_outbound_handlers(jobs_url, telephony, token_secret=secret))
    return handlers


def main() -> None:
    configure_logging()
    enforce_from_env(os.environ)
    jobs_url = os.environ["DATABASE_URL_JOBS"]
    reaper_url = os.environ["DATABASE_URL_REAPER"]
    stop = threading.Event()
    adapters = load_adapter_factory(os.environ)
    telephony = load_telephony(os.environ)
    handlers = registry(os.environ, adapters, telephony=telephony, jobs_url=jobs_url)

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    maintenance_results: list[bool] = []

    def maintain() -> None:
        maintenance_results.append(run_maintenance(reaper_url, stop))

    maintenance = threading.Thread(target=maintain, daemon=True)
    maintenance.start()
    if adapters is not None:
        threading.Thread(
            target=run_sync_scheduler, args=(jobs_url, stop, SyncSettings()), daemon=True
        ).start()
    worker_ok = run_worker(jobs_url, f"{socket.gethostname()}:{os.getpid()}", handlers, stop)
    maintenance.join()
    if not (worker_ok and all(maintenance_results)):
        sys.exit(1)


if __name__ == "__main__":
    main()
