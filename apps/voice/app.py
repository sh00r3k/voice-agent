"""Voice worker process: media endpoint, registry heartbeat, graceful drain."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from types import FrameType
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, status
from redis.exceptions import RedisError

from apps.voice.alerts import raise_alert
from apps.voice.metrics import LoopLagMonitor, percentile
from apps.voice.session import CallSession
from apps.voice.state import WORKER_TTL_SECONDS, WorkerRegistry
from apps.voice.store import CallRef
from core.providers.media import InvalidMediaToken, MediaClaims, verify_media_token

logger = logging.getLogger(__name__)

# A call may run up to this long after the worker is told to stop.
DRAIN_LIMIT_SECONDS = 60 * 60
_HEARTBEAT_SECONDS = WORKER_TTL_SECONDS / 3
_DRAIN_POLL_SECONDS = 1.0
_WS_POLICY_VIOLATION = status.WS_1008_POLICY_VIOLATION
_WS_TRY_LATER = status.WS_1013_TRY_AGAIN_LATER

SessionFactory = Callable[[CallRef, bool], Awaitable[CallSession]]


@dataclass
class VoiceRuntime:
    worker_id: str
    capacity: int
    token_secret: bytes
    registry: WorkerRegistry
    make_session: SessionFactory
    drain_limit: float = DRAIN_LIMIT_SECONDS
    drain_poll: float = _DRAIN_POLL_SECONDS
    active: int = 0
    draining: bool = False
    sessions: set[CallSession] = field(default_factory=set)
    lag: LoopLagMonitor = field(default_factory=LoopLagMonitor)

    async def _beat(self) -> None:
        try:
            live = [str(session.ref.call_id) for session in self.sessions]
            await self.registry.heartbeat(self.worker_id, self.capacity, live=live)
        except RedisError:
            logger.warning("voice.heartbeat_failed", extra={"error_code": "redis.unavailable"})

    async def heartbeat_loop(self) -> None:
        while not self.draining:
            await self._beat()
            await asyncio.sleep(_HEARTBEAT_SECONDS)

    async def _pending(self) -> int:
        try:
            return await self.registry.pending(self.worker_id)
        except RedisError:
            return 0

    async def drain(self) -> None:
        """Stop taking calls and let active ones finish, up to the limit."""
        self.draining = True
        logger.info("voice.drain_started", extra={"count": self.active})
        try:
            await self.registry.withdraw(self.worker_id)
        except RedisError:
            logger.warning("voice.withdraw_failed", extra={"error_code": "redis.unavailable"})
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.drain_limit
        while loop.time() < deadline and (self.active or await self._pending()):
            await asyncio.sleep(self.drain_poll)
        for session in list(self.sessions):
            await session.end_now()
        logger.info("voice.drain_finished", extra={"count": self.active})


def _claims_ref(claims: MediaClaims) -> CallRef:
    return CallRef(
        call_id=claims.call_id,
        tenant_id=claims.tenant_id,
        location_id=claims.location_id,
        started_at=datetime.fromisoformat(claims.started_at),
        attempt_id=claims.attempt_id,
    )


def create_voice_app(runtime: VoiceRuntime) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        heartbeat = asyncio.create_task(runtime.heartbeat_loop())
        lag = asyncio.create_task(runtime.lag.run())
        try:
            yield
        finally:
            for task in (heartbeat, lag):
                task.cancel()
            await asyncio.gather(heartbeat, lag, return_exceptions=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "draining" if runtime.draining else "ok",
            "active": runtime.active,
            "loop_lag_p95_ms": round(percentile(runtime.lag.samples_ms[-1200:], 0.95), 2),
        }

    @app.websocket("/media")
    async def media(websocket: WebSocket, token: str = "") -> None:
        try:
            claims = verify_media_token(runtime.token_secret, token)
        except InvalidMediaToken:
            await websocket.close(code=_WS_POLICY_VIOLATION)
            return
        if claims.worker_id != runtime.worker_id:
            await websocket.close(code=_WS_POLICY_VIOLATION)
            return
        await websocket.accept()
        try:
            session = await runtime.make_session(_claims_ref(claims), claims.returning_call)
        except Exception as error:
            # The telephony provider falls back to the transfer target on this close.
            logger.error(
                "voice.session_failed",
                extra={"call_id": str(claims.call_id), "error_code": type(error).__name__.lower()},
            )
            raise_alert("alert.session_failed", claims.call_id)
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await websocket.close(code=_WS_TRY_LATER)
            return

        runtime.active += 1
        runtime.sessions.add(session)
        try:
            with contextlib.suppress(RedisError):
                await runtime.registry.confirm(runtime.worker_id, str(claims.call_id))
            await session.run(websocket)
        finally:
            runtime.active -= 1
            runtime.sessions.discard(session)
            with contextlib.suppress(RedisError):
                await runtime.registry.release(runtime.worker_id, str(claims.call_id))

    return app


class DrainingServer(uvicorn.Server):
    """SIGTERM drains first: stock uvicorn closes every WebSocket on the signal."""

    def __init__(self, config: uvicorn.Config, runtime: VoiceRuntime) -> None:
        super().__init__(config)
        self.runtime = runtime
        self._drain_task: asyncio.Task[None] | None = None

    async def _drain_and_exit(self) -> None:
        await self.runtime.drain()
        self.should_exit = True

    @contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        loop = asyncio.get_running_loop()

        def on_signal(_signum: int, _frame: FrameType | None) -> None:
            def begin() -> None:
                if self._drain_task is None:
                    self._drain_task = loop.create_task(self._drain_and_exit())
                else:
                    self.should_exit = True  # A second signal skips the wait.

            loop.call_soon_threadsafe(begin)

        original = {
            sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT)
        }
        try:
            yield
        finally:
            for sig, handler in original.items():
                signal.signal(sig, handler)
