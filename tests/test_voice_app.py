"""The voice worker's media endpoint over a real WebSocket, and its drain."""

from __future__ import annotations

import asyncio
import json
import time as clock
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from test_voice_runtime import make_session
from test_voice_state import MemoryRedis

from apps.voice.app import VoiceRuntime, create_voice_app
from apps.voice.state import WorkerRegistry
from apps.voice.store import CallRef
from core.providers.fakes import FakeLLM, FakeMediaProtocol, FakeSTT, FakeTelephony
from core.providers.media import MediaClaims, issue_media_token

SECRET = b"media-secret"
WORKER = "w1"


def token_for(worker: str = WORKER, secret: bytes = SECRET, ttl: float = 60.0) -> str:
    return issue_media_token(
        secret,
        MediaClaims(
            uuid4(), uuid4(), uuid4(), datetime.now(UTC).isoformat(), worker, False,
            clock.time() + ttl,
        ),
    )


@dataclass
class Harness:
    redis: MemoryRedis = field(default_factory=MemoryRedis)
    sessions: list[Any] = field(default_factory=list)

    def runtime(self, **kwargs: Any) -> VoiceRuntime:
        async def factory(ref: CallRef, returning: bool) -> Any:
            telephony = FakeTelephony()
            session = make_session(
                [FakeSTT(connections=[[]])], self.redis, telephony, llm=FakeLLM(tokens=("Да.",))
            )
            self.sessions.append(session)
            return session

        return VoiceRuntime(
            worker_id=WORKER,
            capacity=6,
            token_secret=SECRET,
            registry=WorkerRegistry(self.redis),
            make_session=factory,
            **kwargs,
        )


@pytest.mark.parametrize(
    "bad_token", ["", "not-a-token", "forged"], ids=["empty", "garbage", "wrong-secret"]
)
def test_invalid_token_is_refused(bad_token: str) -> None:
    harness = Harness()
    client = TestClient(create_voice_app(harness.runtime()))
    token = token_for(secret=b"other") if bad_token == "forged" else bad_token

    with pytest.raises(WebSocketDisconnect), client.websocket_connect(f"/media?token={token}"):
        pass


def test_token_for_another_worker_is_refused() -> None:
    harness = Harness()
    client = TestClient(create_voice_app(harness.runtime()))

    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(f"/media?token={token_for(worker='w2')}"),
    ):
        pass


def test_media_connection_greets_and_ends_cleanly_on_hangup() -> None:
    harness = Harness()
    runtime = harness.runtime()
    protocol = FakeMediaProtocol()

    with TestClient(create_voice_app(runtime)) as client:
        with client.websocket_connect(f"/media?token={token_for()}") as websocket:
            websocket.send_text(protocol.encode_audio(b"\x00" * 320))
            message = json.loads(websocket.receive_text())
            assert message["event"] == "media"  # The greeting reached the caller as audio.
            websocket.send_text(json.dumps({"event": "stop"}))
        # The call ended and the slot was returned.
        deadline = clock.monotonic() + 5
        while runtime.active and clock.monotonic() < deadline:
            clock.sleep(0.05)

    assert runtime.active == 0
    session = harness.sessions[0]
    assert session.serializer.stopped
    assert session._outcome() == ("completed", "caller_hangup")


async def test_drain_withdraws_the_worker_and_waits_for_active_calls() -> None:
    harness = Harness()
    runtime = harness.runtime(drain_poll=0.01)
    await runtime.registry.heartbeat(WORKER, 6)
    runtime.active = 1

    drain = asyncio.create_task(runtime.drain())
    await asyncio.sleep(0.05)

    assert await runtime.registry.reserve("c1") is None
    assert not drain.done()
    assert runtime.draining
    runtime.active = 0
    await asyncio.wait_for(drain, 1)


async def test_drain_ends_calls_past_the_limit() -> None:
    harness = Harness()
    runtime = harness.runtime(drain_limit=0.01, drain_poll=0.005)
    ended: list[bool] = []

    class Stuck:
        async def end_now(self) -> None:
            ended.append(True)

    runtime.sessions.add(Stuck())  # type: ignore[arg-type]
    runtime.active = 1

    await asyncio.wait_for(runtime.drain(), 1)

    assert ended == [True]


def test_draining_worker_reports_status() -> None:
    harness = Harness()
    runtime = harness.runtime()
    client = TestClient(create_voice_app(runtime))
    runtime.draining = True

    assert client.get("/healthz").json()["status"] == "draining"
