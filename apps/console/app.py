"""REST API of the operator console.

Each handler does its work inside ``scoped``, so the transaction, and with it the access
journal entry (SR-5), is committed before any content leaves the process.
"""

import csv
import io
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import APIRouter, Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg_pool import ConnectionPool, PoolTimeout
from pydantic import BaseModel, Field

from apps.console.access import ALL_BRANCH_ROLES, OutOfScope, Permission, Principal
from apps.console.auth import DUMMY_HASH, Identity, issue_token, read_token, verify_password
from apps.console.config import ConsoleConfig
from apps.console.ports import (
    CallRecord,
    ConsolePorts,
    ManualBooking,
    RequestRecord,
    TransferTargetUpdate,
)
from core.db.audit import ReasonRequired, record_access
from core.db.tenant import tenant_transaction
from core.metering.minutes import (
    BILLING_TZ,
    InvalidPeriod,
    LocationUsage,
    period_bounds,
    usage_by_location,
)

logger = logging.getLogger(__name__)

COOKIE = "console_session"
WEB_DIR = Path(__file__).parent / "web"
_E164 = re.compile(r"^\+[1-9][0-9]{6,14}$")
# "none": no booking was attempted. "not_found" and "unresolved": reconciliation is over and
# hands the case to the administrator (M4). Anything else, including a status added later,
# keeps manual booking closed.
MANUAL_BOOKING_ALLOWED = frozenset({"none", "not_found", "unresolved"})
_BLOCK_REASONS = {"unknown": "reconciliation_unknown", "confirmed": "already_booked"}
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self'; media-src blob:; form-action 'self'; base-uri 'none'; "
    "frame-ancestors 'none'"
)


class LoginBody(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=1024)


class AccessBody(BaseModel):
    # Optional here so that the single rule in record_access decides what is missing.
    reason: str | None = Field(default=None, max_length=500)


class TransferTargetBody(BaseModel):
    location_id: UUID
    e164: str = Field(max_length=16)


class UserLocationsBody(BaseModel):
    location_ids: list[UUID] = Field(max_length=500)


class PackBody(BaseModel):
    location_id: UUID
    values: dict[str, Annotated[str, Field(max_length=500)]]


def _mask(number: str) -> str:
    return "•••" + number[-4:]


def _call_json(call: CallRecord) -> dict[str, object]:
    return {
        "id": str(call.id),
        "location_id": str(call.location_id),
        "started_at": call.started_at.isoformat(),
        "ended_at": call.ended_at.isoformat() if call.ended_at else None,
        "caller": _mask(call.caller),
        "outcome": call.outcome,
        "transfer_summary": call.transfer_summary,
        "has_recording": call.has_recording,
    }


def _block_reason(record: RequestRecord) -> str | None:
    if record.status != "open":
        return "closed"
    if record.reconciliation in MANUAL_BOOKING_ALLOWED:
        return None
    return _BLOCK_REASONS.get(record.reconciliation, "reconciliation_pending")


def _request_json(record: RequestRecord) -> dict[str, object]:
    return {
        "id": str(record.id),
        "location_id": str(record.location_id),
        "call_id": str(record.call_id) if record.call_id else None,
        "created_at": record.created_at.isoformat(),
        "contact": record.contact,
        "topic": record.topic,
        "reason": record.reason,
        "status": record.status,
        "reconciliation": record.reconciliation,
        "manual_booking_blocked": _block_reason(record),
    }


def _csv_safe(value: str) -> str:
    """Stop spreadsheet software from running a client-defined name as a formula."""
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


def _location_names(conn: psycopg.Connection) -> dict[UUID, str]:
    rows = conn.execute("SELECT id, name FROM locations ORDER BY name").fetchall()
    return {row[0]: row[1] for row in rows}


def _usage_json(rows: list[LocationUsage], names: dict[UUID, str]) -> list[dict[str, object]]:
    return [
        {
            "location_id": str(row.location_id),
            "location": names.get(row.location_id, ""),
            "calls": row.calls,
            "bot_seconds": row.bot_seconds,
            "billed_minutes": row.billed_minutes,
        }
        for row in rows
    ]


def _current_period() -> str:
    return datetime.now(UTC).astimezone(BILLING_TZ).strftime("%Y-%m")


def _require(principal: Principal, permission: Permission) -> None:
    if not principal.can(permission):
        raise HTTPException(403, "forbidden")


def _load_principal(conn: psycopg.Connection, identity: Identity) -> Principal:
    """Read role and branches on every request, so a change applies to live sessions."""
    row = conn.execute("SELECT role FROM users WHERE id = %s", (identity.user_id,)).fetchone()
    if row is None:
        raise HTTPException(401, "unauthenticated")
    role: str = row[0]
    locations: frozenset[UUID] | None = None
    if role not in ALL_BRANCH_ROLES:
        rows = conn.execute(
            "SELECT location_id FROM user_locations WHERE user_id = %s", (identity.user_id,)
        ).fetchall()
        locations = frozenset(r[0] for r in rows)
    return Principal(identity.user_id, identity.tenant_id, role, locations)


@dataclass(eq=False)
class _Console:
    """What the route groups share: the pool, the ports and the session check.

    ``eq=False`` keeps identity hashing, which FastAPI needs to cache ``identity`` as a
    dependency.
    """

    config: ConsoleConfig
    ports: ConsolePorts
    pool: ConnectionPool[psycopg.Connection]

    def identity(self, token: Annotated[str | None, Cookie(alias=COOKIE)] = None) -> Identity:
        found = read_token(token, self.config.session_secret) if token else None
        if found is None:
            raise HTTPException(401, "unauthenticated")
        return found

    @contextmanager
    def scoped(self, who: Identity) -> Iterator[tuple[psycopg.Connection, Principal]]:
        with self.pool.connection() as conn, tenant_transaction(conn, who.tenant_id):
            yield conn, _load_principal(conn, who)

    def visible_call(
        self, conn: psycopg.Connection, principal: Principal, call_id: UUID
    ) -> CallRecord:
        call = self.ports.get_call(conn, call_id)
        if call is None or not principal.sees(call.location_id):
            raise HTTPException(404, "not_found")
        return call


def _me_json(conn: psycopg.Connection, principal: Principal) -> dict[str, object]:
    names = _location_names(conn)
    return {
        "role": principal.role,
        "permissions": sorted(p.value for p in Permission if principal.can(p)),
        "locations": [
            {"id": str(lid), "name": name} for lid, name in names.items() if principal.sees(lid)
        ],
    }


def _require_location(conn: psycopg.Connection, principal: Principal, location_id: UUID) -> None:
    if not principal.sees(location_id):
        raise OutOfScope
    if conn.execute("SELECT 1 FROM locations WHERE id = %s", (location_id,)).fetchone() is None:
        raise HTTPException(404, "not_found")


def _active_numbers(conn: psycopg.Connection, location_id: UUID | None) -> list[str]:
    rows = conn.execute(
        "SELECT e164 FROM phone_numbers WHERE active "
        "AND (%s::uuid IS NULL OR location_id = %s) ORDER BY e164",
        (location_id, location_id),
    ).fetchall()
    return [row[0] for row in rows]


def _settings_json(
    conn: psycopg.Connection, ports: ConsolePorts, location_id: UUID
) -> dict[str, object]:
    numbers = _active_numbers(conn, location_id)
    target = ports.get_transfer_target(conn, location_id)
    last_call = ports.last_call_at(conn, location_id)
    return {
        "transfer_target": target,
        "pack_fields": [
            {"key": f.key, "label": f.label, "value": f.value}
            for f in ports.pack_fields(conn, location_id)
        ],
        "connection": {
            "numbers": numbers,
            "last_call_at": last_call.isoformat() if last_call else None,
            "checklist": [
                {"id": "number_assigned", "done": bool(numbers)},
                {"id": "transfer_target_set", "done": target is not None},
                {"id": "test_call_received", "done": last_call is not None},
            ],
        },
    }


def _usage_csv(period: str, usage: list[LocationUsage], names: dict[UUID, str]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["period", "location", "calls", "bot_seconds", "billed_minutes"])
    for row in usage:
        writer.writerow(
            [
                period,
                _csv_safe(names.get(row.location_id, "")),
                row.calls,
                row.bot_seconds,
                row.billed_minutes,
            ]
        )
    return out.getvalue()


def _install_security_headers(app: FastAPI) -> None:
    @app.middleware("http")
    async def security_headers(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = _CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ReasonRequired)
    async def reason_required(_: Request, __: ReasonRequired) -> JSONResponse:
        return JSONResponse({"detail": "reason_required"}, status_code=400)

    @app.exception_handler(OutOfScope)
    async def out_of_scope(_: Request, __: OutOfScope) -> JSONResponse:
        return JSONResponse({"detail": "forbidden"}, status_code=403)

    @app.exception_handler(InvalidPeriod)
    async def invalid_period(_: Request, __: InvalidPeriod) -> JSONResponse:
        return JSONResponse({"detail": "invalid_period"}, status_code=422)

    async def database_down(_: Request, exc: Exception) -> JSONResponse:
        logger.error("console.database_unavailable", extra={"error_code": type(exc).__name__[:50]})
        return JSONResponse({"detail": "unavailable"}, status_code=503)

    app.add_exception_handler(psycopg.OperationalError, database_down)
    app.add_exception_handler(PoolTimeout, database_down)


def _session_routes(console: _Console) -> APIRouter:
    router = APIRouter()
    config = console.config
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.post("/api/login")
    def login(body: LoginBody, response: Response) -> dict[str, object]:
        with console.pool.connection() as conn:
            row = conn.execute(
                "SELECT user_id, tenant_id, password_hash FROM login_lookup(%s)", (body.email,)
            ).fetchone()
        valid = verify_password(body.password, row[2] if row else DUMMY_HASH)
        if row is None or not valid:
            logger.info("console.login_failed")
            raise HTTPException(401, "invalid_credentials")
        who = Identity(row[0], row[1])
        response.set_cookie(
            COOKIE,
            issue_token(who, config.session_secret, config.session_ttl_seconds),
            max_age=config.session_ttl_seconds,
            httponly=True,
            secure=config.cookie_secure,
            samesite="strict",
        )
        with console.scoped(who) as (conn, principal):
            return _me_json(conn, principal)

    @router.post("/api/logout", status_code=204)
    def logout(response: Response) -> None:
        response.delete_cookie(COOKIE)

    @router.get("/api/me")
    def me(who: Authenticated) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            return _me_json(conn, principal)

    return router


def _call_routes(console: _Console) -> APIRouter:
    """Call list and card: metadata only, nothing that needs a stated reason."""
    router = APIRouter()
    ports = console.ports
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.get("/api/calls")
    def list_calls(
        who: Authenticated,
        location_id: UUID | None = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        before: datetime | None = None,
    ) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.CALLS)
            calls = ports.list_calls(
                conn, location_ids=principal.narrow(location_id), limit=limit, before=before
            )
            return {"items": [_call_json(call) for call in calls]}

    @router.get("/api/calls/{call_id}")
    def get_call(
        who: Authenticated,
        call_id: UUID,
        reason: Annotated[str | None, Query(max_length=500)] = None,
    ) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.CALLS)
            call = console.visible_call(conn, principal, call_id)
            if call.transfer_summary is not None:
                # The summary quotes the caller. The spec asks a reason only for transcripts
                # and recordings, so here the journal entry alone is mandatory (SR-5).
                record_access(
                    conn,
                    tenant_id=principal.tenant_id,
                    user_id=principal.user_id,
                    action="call.summary.view",
                    call_id=call_id,
                    reason=reason,
                    reason_required=False,
                )
            return _call_json(call)

    return router


def _call_content_routes(console: _Console) -> APIRouter:
    """Transcript and recording: each read is journaled with a reason before it leaves."""
    router = APIRouter()
    ports = console.ports
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.post("/api/calls/{call_id}/transcript")
    def read_transcript(who: Authenticated, call_id: UUID, body: AccessBody) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.CALLS)
            console.visible_call(conn, principal, call_id)
            record_access(
                conn,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                action="call.transcript.view",
                call_id=call_id,
                reason=body.reason,
            )
            turns = ports.get_transcript(conn, call_id)
            if turns is None:
                raise HTTPException(404, "not_found")
            result: dict[str, object] = {
                "turns": [{"speaker": t.speaker, "text": t.text} for t in turns]
            }
        logger.info("console.transcript_viewed", extra={"call_id": call_id})
        return result

    @router.post("/api/calls/{call_id}/recording")
    def read_recording(who: Authenticated, call_id: UUID, body: AccessBody) -> Response:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.CALLS)
            console.visible_call(conn, principal, call_id)
            record_access(
                conn,
                tenant_id=principal.tenant_id,
                user_id=principal.user_id,
                action="call.recording.view",
                call_id=call_id,
                reason=body.reason,
            )
            recording = ports.get_recording(conn, call_id)
            if recording is None:
                raise HTTPException(404, "not_found")
        logger.info("console.recording_viewed", extra={"call_id": call_id})
        return Response(recording.content, media_type=recording.media_type)

    return router


def _request_routes(console: _Console) -> APIRouter:
    router = APIRouter()
    ports = console.ports
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.get("/api/requests")
    def list_requests(
        who: Authenticated,
        location_id: UUID | None = None,
        status: Annotated[str | None, Query(pattern="^(open|done)$")] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 100,
    ) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.REQUESTS)
            records = ports.list_requests(
                conn, location_ids=principal.narrow(location_id), status=status, limit=limit
            )
            return {"items": [_request_json(record) for record in records]}

    @router.post("/api/requests/{request_id}/manual-booking")
    def manual_booking(who: Authenticated, request_id: UUID) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.REQUESTS)
            record = ports.get_request(conn, request_id)
            if record is None or not principal.sees(record.location_id):
                raise HTTPException(404, "not_found")
            outcome = ports.book_manually(
                conn, request_id=request_id, allowed_reconciliation=MANUAL_BOOKING_ALLOWED
            )
            if outcome is ManualBooking.NOT_FOUND:
                raise HTTPException(404, "not_found")
            if outcome is ManualBooking.BLOCKED:
                raise HTTPException(409, _block_reason(record) or "reconciliation_pending")
            return {"status": "done"}

    return router


def _settings_routes(console: _Console) -> APIRouter:
    router = APIRouter()
    ports = console.ports
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.get("/api/settings")
    def get_settings(who: Authenticated, location_id: UUID) -> dict[str, object]:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.SETTINGS)
            _require_location(conn, principal, location_id)
            return _settings_json(conn, ports, location_id)

    @router.put("/api/settings/transfer-target", status_code=204)
    def set_transfer_target(who: Authenticated, body: TransferTargetBody) -> None:
        if _E164.fullmatch(body.e164) is None:
            raise HTTPException(422, "invalid_number")
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.SETTINGS)
            _require_location(conn, principal, body.location_id)
            # Any number the bot answers would loop the call back to the bot.
            if body.e164 in _active_numbers(conn, None):
                raise HTTPException(422, "transfer_target_is_forwarded_number")
            outcome = ports.set_transfer_target(conn, body.location_id, body.e164)
            if outcome is TransferTargetUpdate.SAME_AS_FORWARDED:
                raise HTTPException(422, "transfer_target_is_forwarded_number")
            if outcome is TransferTargetUpdate.NOT_PROVISIONED:
                raise HTTPException(409, "voice_settings_missing")

    @router.put("/api/settings/pack", status_code=204)
    def set_pack(who: Authenticated, body: PackBody) -> None:
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.SETTINGS)
            _require_location(conn, principal, body.location_id)
            allowed = {field.key for field in ports.pack_fields(conn, body.location_id)}
            if not body.values.keys() <= allowed:
                raise HTTPException(422, "field_not_allowed")
            ports.set_pack_fields(conn, body.location_id, body.values)

    return router


def _user_routes(console: _Console) -> APIRouter:
    router = APIRouter()
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.put("/api/users/{user_id}/locations", status_code=204)
    def set_user_locations(who: Authenticated, user_id: UUID, body: UserLocationsBody) -> None:
        """Onboarding step: the branches a location-scoped user may work with (atomic swap)."""
        wanted = set(body.location_ids)
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.SETTINGS)
            for location_id in wanted:
                if not principal.sees(location_id):
                    raise OutOfScope
            if conn.execute("SELECT 1 FROM users WHERE id = %s", (user_id,)).fetchone() is None:
                raise HTTPException(404, "not_found")
            known = {
                row[0]
                for row in conn.execute(
                    "SELECT id FROM locations WHERE id = ANY(%s)", (list(wanted),)
                ).fetchall()
            }
            if known != wanted:
                raise HTTPException(404, "not_found")
            conn.execute("DELETE FROM user_locations WHERE user_id = %s", (user_id,))
            for location_id in wanted:
                conn.execute(
                    "INSERT INTO user_locations (tenant_id, user_id, location_id) "
                    "VALUES (%s, %s, %s)",
                    (principal.tenant_id, user_id, location_id),
                )

    return router


def _usage_routes(console: _Console) -> APIRouter:
    router = APIRouter()
    ports = console.ports
    Authenticated = Annotated[Identity, Depends(console.identity)]

    @router.get("/api/report")
    def report(
        who: Authenticated,
        period: str | None = None,
        location_id: UUID | None = None,
    ) -> dict[str, object]:
        chosen = period or _current_period()
        start, end = period_bounds(chosen)
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.USAGE)
            scope = principal.narrow(location_id)
            usage = usage_by_location(conn, start=start, end=end, location_ids=scope)
            stats = ports.call_stats(conn, start=start, end=end, location_ids=scope)
            return {
                "period": chosen,
                "usage": _usage_json(usage, _location_names(conn)),
                "stats": {
                    "total": stats.total,
                    "transferred": stats.transferred,
                    "requests_created": stats.requests_created,
                },
            }

    @router.get("/api/usage/export")
    def export_usage(who: Authenticated, period: str) -> Response:
        start, end = period_bounds(period)
        with console.scoped(who) as (conn, principal):
            _require(principal, Permission.USAGE_EXPORT)
            # Same scope as the report: a role limited to branches exports only those.
            usage = usage_by_location(
                conn, start=start, end=end, location_ids=principal.narrow(None)
            )
            names = _location_names(conn)
        return Response(
            _usage_csv(period, usage, names),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="usage-{period}.csv"'},
        )

    return router


_ROUTE_GROUPS: tuple[Callable[[_Console], APIRouter], ...] = (
    _session_routes,
    _call_routes,
    _call_content_routes,
    _request_routes,
    _settings_routes,
    _user_routes,
    _usage_routes,
)


def create_app(config: ConsoleConfig, ports: ConsolePorts) -> FastAPI:
    pool: ConnectionPool[psycopg.Connection] = ConnectionPool(
        config.database_url, min_size=1, max_size=8, open=False, kwargs={"autocommit": True}
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        pool.open()
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(
        title="console", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None
    )
    _install_security_headers(app)
    _install_error_handlers(app)
    console = _Console(config, ports, pool)
    for routes in _ROUTE_GROUPS:
        app.include_router(routes(console))
    # Mounted last: it matches every path, so the API routes must come first.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
