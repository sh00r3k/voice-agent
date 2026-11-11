"""Telephony webhooks: call start, end, and the decision how to route the call."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException, Request
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from redis.exceptions import RedisError

from apps.voice.alerts import raise_alert
from apps.voice.state import WorkerRegistry
from apps.voice.store import SettingsMissing, VoiceSettings, load_settings
from core.db.tenant import tenant_transaction
from core.jobs.webhooks import InvalidSignature, accept, verify_signature
from core.normalize import normalize_phone
from core.providers.media import (
    AttemptClaims,
    InvalidMediaToken,
    MediaClaims,
    issue_media_token,
    verify_attempt_token,
)
from core.transfer import Route, TransferReason, is_returning_call, worker_failure_route

logger = logging.getLogger(__name__)

PROVIDER = "telephony"
SIGNATURE_HEADER = "x-telephony-signature"
TOKEN_TTL_SECONDS = 60
# Provider call ids are not UUIDs: this derives a stable one, so retries hit the same row.
_CALL_NAMESPACE = uuid.UUID("c2a4a7e0-5b7a-4f2e-9a9e-6e6f9a3d1b10")


class CallStarted(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    event: Literal["call.started"]
    event_id: str = Field(min_length=1, max_length=200)
    call_id: str = Field(min_length=1, max_length=200)
    to: str
    caller: str | None = Field(default=None, alias="from")
    diversion: bool = False
    started_at: datetime
    # Echoed from dial on a call we placed. Absent on an inbound call.
    call_token: str | None = Field(default=None, min_length=1, max_length=2000)


class CallEnded(BaseModel):
    event: Literal["call.ended", "call.fallback"]
    event_id: str = Field(min_length=1, max_length=200)
    call_id: str = Field(min_length=1, max_length=200)
    to: str
    # Echoed on a call we placed, where `to` is the subscriber and cannot name the tenant.
    call_token: str | None = Field(default=None, min_length=1, max_length=2000)


TelephonyEvent = Annotated[CallStarted | CallEnded, Field(discriminator="event")]
_EVENT = TypeAdapter(TelephonyEvent)


@dataclass
class ApiRuntime:
    secret: bytes
    token_secret: bytes
    pool: ConnectionPool
    registry: WorkerRegistry
    media_url: str


@dataclass(frozen=True)
class StartedCall:
    created: bool
    returning_call: bool
    status: str
    worker: str | None


def call_uuid(provider_call_id: str) -> UUID:
    return uuid.uuid5(_CALL_NAMESPACE, provider_call_id)


def _fallback(settings: VoiceSettings) -> dict[str, str]:
    """What telephony must do by itself if this worker's media connection closes."""
    if worker_failure_route(settings.mode) is Route.TRANSFER_TARGET:
        return {"action": "transfer", "target": settings.transfer_target}
    return {"action": "message"}


def _hangup(reason: str) -> dict[str, Any]:
    return {"action": "hangup", "reason": reason}


def _resolve(pool: ConnectionPool, number: str) -> tuple[UUID, UUID] | None:
    with pool.connection() as conn:
        row = conn.execute("SELECT * FROM resolve_number(%s)", (number,)).fetchone()
    return None if row is None else (row[0], row[1])


def _settings(pool: ConnectionPool, tenant: UUID, location: UUID) -> VoiceSettings:
    with pool.connection() as conn:
        return load_settings(conn, tenant, location)


def _start_call(
    pool: ConnectionPool,
    secret: bytes,
    body: bytes,
    signature: str,
    event: CallStarted,
    tenant: UUID,
    location: UUID,
    worker: str | None,
    *,
    overflow: bool,
    dialed: bool = False,
) -> StartedCall:
    """Record the call and its webhook together. A retried event finds the existing row."""
    call_id = call_uuid(event.call_id)
    # On a call we placed, the subscriber is the one being called.
    subscriber = event.to if dialed else event.caller
    caller = normalize_phone(subscriber) if subscriber else None
    with pool.connection() as conn, tenant_transaction(conn, tenant):
        accept(
            conn,
            secret=secret,
            body=body,
            signature=signature,
            provider=PROVIDER,
            event_id=lambda _payload: event.event_id,
            tenant_id=tenant,
        )
        transferred = conn.execute(
            "SELECT id FROM calls WHERE id = %s AND status = 'transferred'", (call_id,)
        ).fetchall()
        returning = is_returning_call(
            has_diversion=event.diversion,
            call_id=str(call_id),
            transferred_call_ids=frozenset(str(row[0]) for row in transferred),
        )
        customer_id: UUID | None = None
        if caller is not None:
            row = conn.execute(
                "INSERT INTO customers (tenant_id, phone) VALUES (%s, %s) "
                "ON CONFLICT (tenant_id, phone) DO UPDATE SET phone = EXCLUDED.phone "
                "RETURNING id",
                (tenant, caller),
            ).fetchone()
            customer_id = None if row is None else row[0]
        status = "transferred" if overflow else "active"
        ended_at = datetime.now(UTC) if overflow else None
        reason = TransferReason.NO_CAPACITY.value if overflow else None
        created = (
            conn.execute(
                "INSERT INTO calls (id, tenant_id, location_id, customer_id, started_at, status, "
                "worker_id, returning_call, ended_at, transfer_reason) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (id, started_at) DO NOTHING RETURNING 1",
                (
                    call_id,
                    tenant,
                    location,
                    customer_id,
                    event.started_at,
                    status,
                    worker,
                    returning,
                    ended_at,
                    reason,
                ),
            ).fetchone()
            is not None
        )
        current = conn.execute(
            "SELECT status, worker_id, returning_call FROM calls WHERE id = %s AND started_at = %s",
            (call_id, event.started_at),
        ).fetchone()
    assert current is not None
    return StartedCall(created, bool(current[2]), str(current[0]), current[1])


def _mark_ended(
    pool: ConnectionPool, secret: bytes, body: bytes, signature: str, event: CallEnded, tenant: UUID
) -> None:
    with pool.connection() as conn, tenant_transaction(conn, tenant):
        accept(
            conn,
            secret=secret,
            body=body,
            signature=signature,
            provider=PROVIDER,
            event_id=lambda _payload: event.event_id,
            tenant_id=tenant,
        )
        conn.execute(
            "UPDATE calls SET telephony_ended_at = now() "
            "WHERE id = %s AND status = 'active' AND telephony_ended_at IS NULL",
            (call_uuid(event.call_id),),
        )


class _Hangup(Exception):
    """A started call that cannot be served: raise this alert and tell telephony to hang up."""

    def __init__(self, alert: str, reason: str) -> None:
        super().__init__(reason)
        self.alert = alert
        self.reason = reason


async def _reserve(runtime: ApiRuntime, call_id: UUID) -> str | None:
    try:
        return await runtime.registry.reserve(str(call_id))
    except RedisError:
        logger.error("voice.registry_unavailable", extra={"call_id": str(call_id)})
        return None


async def _cancel(runtime: ApiRuntime, worker: str, call_id: UUID) -> None:
    try:
        await runtime.registry.cancel(worker, str(call_id))
    except RedisError:
        logger.warning("voice.release_failed", extra={"error_code": "redis.unavailable"})


async def _locate_started(
    runtime: ApiRuntime, event: CallStarted
) -> tuple[UUID, UUID, AttemptClaims | None]:
    """Name the tenant and location of a started call, and the dial attempt if we placed it."""
    if event.call_token is None:
        number = normalize_phone(event.to) or event.to
        resolved = await asyncio.to_thread(_resolve, runtime.pool, number)
        if resolved is None:
            raise _Hangup("alert.unknown_number", "unknown_number")
        return resolved[0], resolved[1], None
    # `to` is the subscriber's number here, so only the token can name the tenant.
    try:
        attempt = verify_attempt_token(runtime.token_secret, event.call_token)
    except InvalidMediaToken:
        raise _Hangup("alert.invalid_call_token", "invalid_call_token") from None
    return attempt.tenant_id, attempt.location_id, attempt


async def _locate_ended(runtime: ApiRuntime, event: CallEnded) -> tuple[UUID, UUID] | None:
    if event.call_token is None:
        number = normalize_phone(event.to) or event.to
        return await asyncio.to_thread(_resolve, runtime.pool, number)
    try:
        # The call may outlive the dial token; the webhook signature already holds.
        claims = verify_attempt_token(runtime.token_secret, event.call_token, check_expiry=False)
    except InvalidMediaToken:
        raise_alert("alert.invalid_call_token", call_uuid(event.call_id))
        return None
    return claims.tenant_id, claims.location_id


def _connect(
    runtime: ApiRuntime,
    event: CallStarted,
    call: StartedCall,
    *,
    worker: str,  # call.worker, already checked to be set
    tenant: UUID,
    location: UUID,
    attempt: AttemptClaims | None,
    settings: VoiceSettings,
) -> dict[str, Any]:
    """Send telephony to the worker's media endpoint with a short-lived token."""
    call_id = call_uuid(event.call_id)
    token = issue_media_token(
        runtime.token_secret,
        MediaClaims(
            call_id=call_id,
            tenant_id=tenant,
            location_id=location,
            started_at=event.started_at.isoformat(),
            worker_id=worker,
            returning_call=call.returning_call,
            expires_at=time.time() + TOKEN_TTL_SECONDS,
            attempt_id=None if attempt is None else attempt.attempt_id,
        ),
    )
    return {
        "action": "connect",
        "url": runtime.media_url.format(worker=worker),
        "token": token,
        "fallback": _fallback(settings),
        "call_id": str(call_id),
    }


async def _handle_started(
    runtime: ApiRuntime, body: bytes, signature: str, event: CallStarted
) -> dict[str, Any]:
    call_id = call_uuid(event.call_id)
    try:
        tenant, location, attempt = await _locate_started(runtime, event)
        try:
            settings = await asyncio.to_thread(_settings, runtime.pool, tenant, location)
        except SettingsMissing:
            raise _Hangup("alert.settings_missing", "not_configured") from None
    except _Hangup as stop:
        raise_alert(stop.alert, call_id)
        return _hangup(stop.reason)

    worker = await _reserve(runtime, call_id)
    call = await asyncio.to_thread(
        _start_call,
        runtime.pool,
        runtime.secret,
        body,
        signature,
        event,
        tenant,
        location,
        worker,
        overflow=worker is None,
        dialed=attempt is not None,
    )
    if worker is not None and (worker != call.worker or call.status != "active"):
        # A retried event raced the first delivery onto another worker, or the call was
        # already over: the slot reserved for this delivery goes unused.
        await _cancel(runtime, worker, call_id)
    if call.status == "transferred":
        if call.created:
            raise_alert("alert.no_capacity", call_id)
        return {"action": "transfer", "target": settings.transfer_target}
    if call.status != "active" or call.worker is None:
        return _hangup("already_finished")
    return _connect(
        runtime,
        event,
        call,
        worker=call.worker,
        tenant=tenant,
        location=location,
        attempt=attempt,
        settings=settings,
    )


async def _handle_ended(
    runtime: ApiRuntime, body: bytes, signature: str, event: CallEnded
) -> dict[str, Any]:
    resolved = await _locate_ended(runtime, event)
    if resolved is not None:
        await asyncio.to_thread(
            _mark_ended, runtime.pool, runtime.secret, body, signature, event, resolved[0]
        )
    return {"action": "ack"}


def _parse_event(secret: bytes, body: bytes, signature: str) -> CallStarted | CallEnded:
    try:
        verify_signature(secret, body, signature)
    except InvalidSignature as error:
        raise HTTPException(status_code=401, detail="invalid signature") from error
    try:
        return _EVENT.validate_python(json.loads(body))
    except (ValidationError, ValueError) as error:
        raise HTTPException(status_code=400, detail="invalid event") from error


def create_api_app(runtime: ApiRuntime) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/webhooks/telephony")
    async def telephony(
        request: Request, signature: Annotated[str, Header(alias=SIGNATURE_HEADER)] = ""
    ) -> dict[str, Any]:
        body = await request.body()
        event = _parse_event(runtime.secret, body, signature)
        if isinstance(event, CallStarted):
            return await _handle_started(runtime, body, signature, event)
        return await _handle_ended(runtime, body, signature, event)

    return app
