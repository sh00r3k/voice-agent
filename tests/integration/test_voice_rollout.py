"""SIGTERM against a real voice worker process: an active call keeps running to its end."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
import websockets.sync.client as ws_client
from voice_dialog import permissive_dialog

from apps.voice.state import WorkerRegistry
from core.providers.fakes import FakeLLM, FakeMediaProtocol, FakeSTT, FakeTelephony, FakeTTS
from core.providers.media import MediaClaims, issue_media_token

SECRET = b"media-secret"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _harness(port: int) -> None:
    """Runs the worker with fakes; only the process lifecycle is under test."""
    from datetime import time as day_time

    import uvicorn

    from apps.voice.app import DrainingServer, VoiceRuntime, create_voice_app
    from apps.voice.pipeline import silence_framework_logs
    from apps.voice.session import CallProviders, CallSession
    from apps.voice.store import CallRef, VoiceSettings
    from core.transfer import ForwardingMode

    silence_framework_logs()
    import fakeredis

    # In-process stand-in; the harness only needs a registry that does not fail.
    redis: Any = fakeredis.FakeAsyncRedis(decode_responses=True)

    class NoPool:
        def connection(self) -> Any:
            import psycopg

            raise psycopg.OperationalError("no database in this harness")

    settings = VoiceSettings(
        transfer_target="+79990000002",
        forwarded_number="+79990000001",
        mode=ForwardingMode.BUSY,
        greeting="Здравствуйте.",
        disclosure="Вы говорите с ботом.",
        timezone="UTC",
        work_start=day_time(0, 0),
        work_end=day_time(23, 59),
        whisper_supported=False,
    )

    async def make_session(ref: CallRef, returning: bool) -> CallSession:
        providers = CallProviders(
            llm=FakeLLM(tokens=("Ответ.",)),
            llm_fallback=None,
            tts=FakeTTS(chunk_bytes=800, chunks=4),
            tts_fallback=None,
            stt=[FakeSTT(connections=[[]])],
            telephony=FakeTelephony(),
            protocol=FakeMediaProtocol(),
        )
        return CallSession(
            ref, settings, providers, redis, NoPool(),  # type: ignore[arg-type]
            dialog=permissive_dialog(),
        )

    runtime = VoiceRuntime(
        worker_id="w1",
        capacity=6,
        token_secret=SECRET,
        registry=WorkerRegistry(redis),
        make_session=make_session,
        drain_poll=0.05,
    )
    config = uvicorn.Config(
        create_voice_app(runtime), host="127.0.0.1", port=port, log_config=None, access_log=False
    )
    DrainingServer(config, runtime).run()


def token() -> str:
    return issue_media_token(
        SECRET,
        MediaClaims(
            uuid4(), uuid4(), uuid4(), datetime.now(UTC).isoformat(), "w1", False,
            time.time() + 60,
        ),
    )


def _wait_healthy(port: int) -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise AssertionError("worker did not start")


def _spawn(port: int) -> subprocess.Popen[bytes]:
    root = Path(__file__).parents[2]
    env = dict(os.environ, PYTHONPATH=f"{root}{os.pathsep}{root / 'tests'}")
    return subprocess.Popen(
        [sys.executable, str(Path(__file__)), str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@pytest.mark.integration
def test_sigterm_keeps_the_active_call_until_it_ends() -> None:
    port = _free_port()
    worker = _spawn(port)
    try:
        _wait_healthy(port)
        protocol = FakeMediaProtocol()
        audio = protocol.encode_audio(b"\x00" * 320)

        with ws_client.connect(f"ws://127.0.0.1:{port}/media?token={token()}") as call:
            json.loads(call.recv(timeout=5))  # Greeting audio: the call is live.

            worker.send_signal(signal.SIGTERM)
            time.sleep(0.5)

            health = httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=2).json()
            assert health["status"] == "draining"
            assert health["active"] == 1

            # Still talking through the drain: stock uvicorn closes the socket with 1012 here.
            for _ in range(5):
                call.send(audio)
                time.sleep(0.05)
            assert worker.poll() is None

            call.send(json.dumps({"event": "stop"}))

        assert worker.wait(timeout=15) == 0
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()


if __name__ == "__main__":
    _harness(int(sys.argv[1]))
