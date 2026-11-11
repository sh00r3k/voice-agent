"""Keeps the integration sync jobs scheduled for every tenant with a provider."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime

import psycopg

from core.db.tenant import tenant_transaction
from core.integrations.jobs import (
    SYNC_APPOINTMENTS_KIND,
    SYNC_CATALOG_KIND,
    SYNC_SLOTS_KIND,
    SyncSettings,
    schedule_sync,
)

logger = logging.getLogger(__name__)

TICK_SECONDS = 60.0
_RECONNECT_SECONDS = 5.0


def schedule_all(conn: psycopg.Connection, settings: SyncSettings, now: datetime) -> int:
    """Enqueue each kind's next run for every target. Time buckets make a repeat a no-op."""
    targets = conn.execute("SELECT tenant_id, provider FROM integration_sync_targets()").fetchall()
    for tenant_id, provider in targets:
        with tenant_transaction(conn, tenant_id):
            schedule_sync(
                conn, tenant_id, SYNC_CATALOG_KIND, provider, settings.catalog_interval, now
            )
            schedule_sync(conn, tenant_id, SYNC_SLOTS_KIND, provider, settings.slots_interval, now)
            schedule_sync(
                conn,
                tenant_id,
                SYNC_APPOINTMENTS_KIND,
                provider,
                settings.appointments_interval,
                now,
            )
    return len(targets)


def run_sync_scheduler(conninfo: str, stop: threading.Event, settings: SyncSettings) -> None:
    """Runs on its own thread. Errors are logged by code and retried on the next tick."""
    while not stop.is_set():
        try:
            with psycopg.connect(conninfo, autocommit=True, connect_timeout=5) as conn:
                while not stop.is_set():
                    schedule_all(conn, settings, datetime.now(UTC))
                    stop.wait(TICK_SECONDS)
        except psycopg.OperationalError:
            logger.error("worker.sync_db_unavailable", extra={"error_code": "db.unavailable"})
            stop.wait(_RECONNECT_SECONDS)
        except psycopg.Error as error:
            code = f"sync.{type(error).__name__.lower()}"
            logger.error("worker.sync_failed", extra={"error_code": code})
            stop.wait(TICK_SECONDS)
