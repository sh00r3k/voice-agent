"""Load test on fake providers: concurrent calls through the real Pipecat pipeline.

python -m apps.voice.loadtest --calls 6 --seconds 30 [--vad]

Measures the voice process only: event loop lag and per-turn latency with realistic audio
pacing. It does not measure a real provider's network or a real telephony peer.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from pipecat.audio.vad.silero import SileroVADAnalyzer
from starlette.websockets import WebSocketState

from apps.voice.dialog import CallDialog, build_dialog
from apps.voice.metrics import LoopLagMonitor, TurnTimings, percentile
from apps.voice.pipeline import silence_framework_logs
from apps.voice.session import CallProviders, CallSession
from apps.voice.store import CallRef, VoiceSettings
from core.guardrail.facts import FactSnapshot
from core.packs.loader import load_pack
from core.providers.base import ChatMessage, ToolCall, Transcript
from core.providers.fakes import FakeMediaProtocol, FakeTelephony
from core.transfer import ForwardingMode

SAMPLE_RATE = 8000
FRAME_MS = 20
FRAME_BYTES = SAMPLE_RATE * FRAME_MS // 1000 * 2
SPEECH_FRAMES = 150  # 3 s of caller audio per turn.
WARMUP_SECONDS = 5.0


class LoadRedis:
    """Enough of Redis for one in-process call; durability is not what is measured."""

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}

    async def rpush(self, key: str, *values: str) -> int:
        self.lists.setdefault(key, []).extend(values)
        return len(self.lists[key])

    async def expire(self, key: str, seconds: int) -> bool:
        return True

    async def delete(self, *keys: str) -> int:
        return len(keys)


class LoadSTT:
    """Recognizes one synthetic phrase per stretch of caller audio."""

    async def transcribe(self, audio: AsyncIterator[bytes]) -> AsyncIterator[Transcript]:
        seen = 0
        turn = 0
        async for _chunk in audio:
            seen += 1
            if seen == SPEECH_FRAMES:
                seen = 0
                turn += 1
                yield Transcript(str(turn), "сколько стоит приём", True)


class LoadLLM:
    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str | ToolCall]:
        await asyncio.sleep(0.3)
        yield "Цена приёма сто рублей. "
        await asyncio.sleep(0.05)
        yield "Записать вас?"


class LoadTTS:
    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        await asyncio.sleep(0.08)
        for _ in range(50):
            yield b"\x00" * FRAME_BYTES


class LoadWebSocket:
    """In-process media peer: real-time caller audio until the load window ends."""

    def __init__(self, stop: asyncio.Event, seconds: float) -> None:
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self._stop = stop
        self._protocol = FakeMediaProtocol()
        self._audio = self._protocol.encode_audio(b"\x00" * FRAME_BYTES)
        self._deadline = asyncio.get_running_loop().time() + seconds
        self.headers: dict[str, str] = {}

    async def receive(self) -> dict[str, Any]:
        await asyncio.sleep(FRAME_MS / 1000)
        if self._stop.is_set() or asyncio.get_running_loop().time() >= self._deadline:
            return {"type": "websocket.disconnect"}
        return {"type": "websocket.receive", "text": self._audio}

    async def send_text(self, _data: str) -> None:
        return None

    async def send_bytes(self, _data: bytes) -> None:
        return None

    async def close(self, *_args: Any) -> None:
        self.client_state = WebSocketState.DISCONNECTED
        self.application_state = WebSocketState.DISCONNECTED


class _NullPool:
    def connection(self) -> Any:
        raise OSError("load test has no database")


SETTINGS = VoiceSettings(
    transfer_target="+79990000002",
    forwarded_number="+79990000001",
    mode=ForwardingMode.BUSY,
    greeting="Здравствуйте.",
    disclosure="Вы говорите с ботом.",
    timezone="Europe/Moscow",
    work_start=time(0, 0),
    work_end=time(23, 59),
    whisper_supported=False,
)


def _load_dialog(call_id: uuid.UUID) -> CallDialog:
    manifest = load_pack(Path(__file__).resolve().parents[2] / "packs" / "reference")
    return build_dialog(manifest, call_id, FactSnapshot(), {}, ZoneInfo("Europe/Moscow"))


def _session(
    use_vad: bool, on_turn: Any
) -> CallSession:
    providers = CallProviders(
        llm=LoadLLM(),
        llm_fallback=None,
        tts=LoadTTS(),
        tts_fallback=None,
        stt=[LoadSTT()],
        telephony=FakeTelephony(),
        protocol=FakeMediaProtocol(),
        vad=(lambda: SileroVADAnalyzer(sample_rate=SAMPLE_RATE)) if use_vad else None,
    )
    ref = CallRef(uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), datetime.now(UTC))
    return CallSession(
        ref, SETTINGS, providers, LoadRedis(), _NullPool(),  # type: ignore[arg-type]
        dialog=_load_dialog(ref.call_id), on_turn=on_turn,
    )


async def _call(session: CallSession, websocket: LoadWebSocket) -> None:
    # finalize() has no database here, so it is not part of what the load test covers.
    session.finalize = _no_finalize  # type: ignore[method-assign]
    await session.run(websocket)  # type: ignore[arg-type]


async def _no_finalize() -> None:
    return None


async def run_load(
    calls: int, seconds: float, use_vad: bool, lag_interval: float = 0.05
) -> dict[str, float]:
    silence_framework_logs()
    timings: list[TurnTimings] = []
    stop = asyncio.Event()
    lag = LoopLagMonitor(lag_interval)
    monitor = asyncio.create_task(lag.run())
    tasks = [
        asyncio.create_task(
            _call(_session(use_vad, timings.append), LoadWebSocket(stop, seconds))
        )
        for _ in range(calls)
    ]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=seconds + 30)
    finally:
        stop.set()
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
    totals = [t.total_ms for t in timings]
    # Calls start together at t=0; startup is not steady-state load.
    steady = lag.samples_ms[int(WARMUP_SECONDS / lag_interval) :]
    return {
        "calls": calls,
        "seconds": seconds,
        "turns": len(timings),
        "turn_total_p95_ms": round(percentile(totals, 0.95), 1),
        "loop_lag_p95_ms": round(percentile(steady, 0.95), 2),
        "loop_lag_max_ms": round(max(steady, default=0.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=6)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--vad", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_load(args.calls, args.seconds, args.vad)), ensure_ascii=False))


if __name__ == "__main__":
    main()
