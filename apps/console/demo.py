"""Local demo for visual checks: ``python -m apps.console.demo``. Synthetic data only.

Uses a throwaway database on the loopback test Postgres (scripts/dev/test-db.sh) and in-memory
ports. ``/__demo/mode?m=normal|error|slow|empty`` switches the state shown by the data screens.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import psycopg
import uvicorn
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from apps.console.app import create_app
from apps.console.auth import hash_password
from apps.console.config import ConsoleConfig
from apps.console.fakes import FakePorts
from apps.console.ports import CallRecord, PackField, RequestRecord, TranscriptTurn
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.metering.minutes import record_call_usage

ADMIN_URL = "postgresql://postgres@127.0.0.1:55432/postgres"
DB_NAME = "console_demo"
PASSWORD = "demo-pass"
PORT = int(os.environ.get("CONSOLE_DEMO_PORT", "8091"))
# Data screens only: sign-in and the session check keep working in every mode.
_DATA_PATHS = ("/api/calls", "/api/requests", "/api/report", "/api/settings")


def _one(conn: psycopg.Connection, query: Any, params: tuple[Any, ...]) -> UUID:
    row = conn.execute(query, params).fetchone()
    assert row is not None
    value: UUID = row[0]
    return value


def _seed(url: str) -> FakePorts:
    now = datetime.now(UTC).replace(second=0, microsecond=0)
    with psycopg.connect(url) as admin:
        tenant = _one(admin, "INSERT INTO tenants (name) VALUES (%s) RETURNING id", ("Демо",))
        add_location = "INSERT INTO locations (tenant_id, name) VALUES (%s, %s) RETURNING id"
        center = _one(admin, add_location, (tenant, "Центр"))
        north = _one(admin, add_location, (tenant, "Север"))
        admin.execute(
            "INSERT INTO phone_numbers (tenant_id, location_id, e164) VALUES (%s, %s, %s)",
            (tenant, center, "+79990000001"),
        )
        add_user = (
            "INSERT INTO users (tenant_id, email, password_hash, role) "
            "VALUES (%s, %s, %s, %s) RETURNING id"
        )
        digest = hash_password(PASSWORD)
        _one(admin, add_user, (tenant, "owner@demo.test", digest, "owner"))
        operator = _one(admin, add_user, (tenant, "op@demo.test", digest, "operator"))
        admin.execute(
            "INSERT INTO user_locations (tenant_id, user_id, location_id) VALUES (%s, %s, %s)",
            (tenant, operator, center),
        )

    ports = FakePorts()
    outcomes = [
        ("booked", None, center, 2),
        ("transferred", "caller_request", center, 25),
        ("request", None, north, 70),
        ("abandoned", None, north, 190),
        ("transferred", "provider_failure", center, 400),
    ]
    voice = make_conninfo(url, user="app_voice")
    for index, (outcome, summary, location, minutes_ago) in enumerate(outcomes):
        call_id = uuid4()
        started = now - timedelta(minutes=minutes_ago)
        ports.add_call(
            tenant,
            CallRecord(
                id=call_id,
                location_id=location,
                started_at=started,
                ended_at=started + timedelta(minutes=3),
                caller=f"+7999000112{index}",
                outcome=outcome,
                transfer_summary=summary,
                has_recording=index == 0,
            ),
        )
        ports.transcripts[call_id] = [
            TranscriptTurn("assistant", "Здравствуйте! Вы говорите с виртуальным администратором."),
            TranscriptTurn("user", "Хочу записаться на приём на завтра."),
            TranscriptTurn("assistant", "Подскажите, какое время вам удобно?"),
        ]
        with psycopg.connect(voice, autocommit=True) as conn, tenant_transaction(conn, tenant):
            record_call_usage(
                conn,
                tenant_id=tenant,
                location_id=location,
                call_id=call_id,
                started_at=started,
                ended_at=started + timedelta(seconds=180),
                transferred_at=started + timedelta(seconds=45) if summary else None,
            )
    requests = [
        ("Запись на приём", "booking_awaiting_reconcile", "unknown", center),
        ("Перенос записи", "booking_open", "none", center),
        ("callback", "after_hours", "none", north),
    ]
    for index, (topic, reason, reconciliation, location) in enumerate(requests):
        ports.add_request(
            tenant,
            RequestRecord(
                id=uuid4(),
                location_id=location,
                call_id=None,
                created_at=now - timedelta(minutes=index * 15 + 3),
                contact=f"+7999000223{index}",
                topic=topic,
                reason=reason,
                status="open",
                reconciliation=reconciliation,
            ),
        )
    ports.packs[center] = [PackField("greeting", "Приветствие", "Здравствуйте!")]
    return ports


def main() -> None:
    if conninfo_to_dict(ADMIN_URL).get("host") != "127.0.0.1":
        raise SystemExit("demo runs only against the loopback test database")
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(DB_NAME))
        )
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(DB_NAME)))
    url = make_conninfo(ADMIN_URL, dbname=DB_NAME)
    migrate(url)
    ports = _seed(url)
    config = ConsoleConfig(
        make_conninfo(url, user="app_api"), secrets.token_urlsafe(32), cookie_secure=False
    )
    app = create_app(config, ports)
    mode = {"value": "normal"}

    @app.middleware("http")
    async def demo_modes(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path == "/__demo/mode":
            mode["value"] = request.query_params.get("m", "normal")
            return JSONResponse(mode)
        if request.url.path.startswith(_DATA_PATHS) and request.method == "GET":
            if mode["value"] == "error":
                return JSONResponse({"detail": "unavailable"}, status_code=503)
            if mode["value"] == "slow":
                await asyncio.sleep(30)
            if mode["value"] == "empty" and request.url.path in ("/api/calls", "/api/requests"):
                return JSONResponse({"items": []})
        return await call_next(request)

    uvicorn.run(app, host="127.0.0.1", port=PORT)


if __name__ == "__main__":
    main()
