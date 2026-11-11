"""STT service, tools, turn metrics, media serializer and failure scenarios through Pipecat."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, time
from typing import Any
from uuid import uuid4

import pytest
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test
from psycopg import OperationalError
from test_voice_call import PlayingOutput, said
from test_voice_state import MemoryRedis
from voice_dialog import permissive_dialog

from apps.voice.call_transfer import CallTransfer
from apps.voice.media import TelephonyFrameSerializer
from apps.voice.metrics import LoopLagMonitor, TurnMetricsObserver, TurnTimings
from apps.voice.pipeline import build_call_pipeline
from apps.voice.resilient import ResilientLLMService, ResilientTTSService
from apps.voice.session import CallProviders, CallSession
from apps.voice.store import CallRef, VoiceSettings
from apps.voice.stt_service import SupervisedSTTService
from apps.voice.tools import DatabaseUnavailable, ToolRunner, tool_key
from core.dialog.gateway import ToolGateway, ToolResult
from core.packs.schema import ToolSpec
from core.providers.base import ChatMessage, ProviderError, ToolCall, Transcript, TransferStatus
from core.providers.fakes import FakeLLM, FakeMediaProtocol, FakeSTT, FakeTelephony, FakeTTS
from core.providers.media import (
    InvalidMediaToken,
    MediaClaims,
    MediaEventKind,
    issue_media_token,
    verify_media_token,
)
from core.providers.resilience import LlmPolicy
from core.transfer import ForwardingMode, TransferReason

FAST = LlmPolicy(filler_after=0.05, no_answer_after_filler=0.1, stall=0.2)
AUDIO = InputAudioRawFrame(audio=b"\x00" * 320, sample_rate=8000, num_channels=1)
TOOL_CALL = ToolCall("book", {"slot": "завтра 10:00"})


def context_frame() -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=[{"role": "user", "content": "запиши"}]))


class Passthrough(FrameProcessor):
    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


@dataclass
class ScriptedLLM:
    """Each call to stream() plays the next scripted reply."""

    replies: list[tuple[str | ToolCall, ...]] = field(default_factory=list)
    calls: int = 0
    seen: list[list[ChatMessage]] = field(default_factory=list)

    async def stream(self, messages: Sequence[ChatMessage]) -> AsyncIterator[str | ToolCall]:
        script = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        self.seen.append(list(messages))
        for token in script:
            yield token


@dataclass
class SlowTool:
    delay: float = 0.3
    runs: int = 0
    cancelled: int = 0
    keys: list[str] = field(default_factory=list)

    async def __call__(self, call: ToolCall, key: str) -> str:
        self.runs += 1
        self.keys.append(key)
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return "ok"


async def no_op() -> None:
    return None


def llm_with_tool(llm: Any, tool: Any, **kwargs: Any) -> ResilientLLMService:
    return ResilientLLMService(llm, None, no_op, policy=FAST, tools=ToolRunner(tool), **kwargs)


# --- STT service ---------------------------------------------------------------------------


@dataclass
class Outage:
    count: int = 0

    async def __call__(self) -> None:
        self.count += 1


def final(utterance: str, text: str) -> Transcript:
    return Transcript(utterance, text, True)


def frames_of(down: Sequence[Frame], kind: type[Frame]) -> list[Any]:
    return [frame for frame in down if isinstance(frame, kind)]


async def test_stt_service_turns_finals_into_transcription_frames() -> None:
    stt = FakeSTT(connections=[[Transcript("u1", "алл", False), final("u1", "алло")]])
    service = SupervisedSTTService([stt], no_op)

    down, _ = await run_test(service, frames_to_send=[AUDIO, SleepFrame(sleep=0.2)])

    assert [frame.text for frame in frames_of(down, TranscriptionFrame)] == ["алло"]
    assert [frame.text for frame in frames_of(down, InterimTranscriptionFrame)] == ["алл"]


async def test_stt_service_recovers_without_duplicating_the_utterance() -> None:
    stt = FakeSTT(
        connections=[
            [final("u1", "да"), ProviderError("stt.dropped")],
            [final("u1", "да"), final("u2", "завтра")],
        ]
    )
    service = SupervisedSTTService([stt], no_op)

    down, _ = await run_test(service, frames_to_send=[AUDIO, AUDIO, SleepFrame(sleep=0.3)])

    assert [frame.text for frame in frames_of(down, TranscriptionFrame)] == ["да", "завтра"]


async def test_stt_service_reports_when_all_providers_are_down() -> None:
    outage = Outage()
    service = SupervisedSTTService([FakeSTT(), FakeSTT()], outage)

    await run_test(service, frames_to_send=[AUDIO, SleepFrame(sleep=0.2)])

    assert outage.count == 1


# --- Tools that survive a barge-in ---------------------------------------------------------


async def test_tool_survives_interruption_and_is_not_called_again() -> None:
    llm = ScriptedLLM(replies=[(TOOL_CALL,), (TOOL_CALL,), ("Готово.",)])
    tool = SlowTool()
    service = llm_with_tool(llm, tool)

    down, _ = await run_test(
        service,
        frames_to_send=[
            context_frame(),
            SleepFrame(sleep=0.08),
            InterruptionFrame(),
            SleepFrame(sleep=0.4),  # The tool keeps running under the shield.
            context_frame(),
            SleepFrame(sleep=0.3),
        ],
    )

    assert tool.runs == 1
    assert tool.cancelled == 0
    assert [frame.text for frame in frames_of(down, LLMTextFrame)] == ["Готово."]
    assert llm.seen[-1][-1] == ChatMessage("tool", "ok")


async def test_tool_key_is_stable_and_is_the_idempotency_key() -> None:
    tool = SlowTool(delay=0)
    runner = ToolRunner(tool)
    first, second = runner.start(TOOL_CALL), runner.start(TOOL_CALL)

    assert first is second
    assert await first == "ok"
    assert tool.keys == [tool_key(TOOL_CALL)]
    assert tool_key(TOOL_CALL) != tool_key(ToolCall("book", {"slot": "завтра 11:00"}))


async def test_failed_tool_is_forgotten_so_it_can_be_retried() -> None:
    async def failing(_call: ToolCall, _key: str) -> str:
        raise ProviderError("tool.failed")

    runner = ToolRunner(failing)
    first = runner.start(TOOL_CALL)
    await asyncio.gather(first, return_exceptions=True)
    await asyncio.sleep(0)

    assert runner.start(TOOL_CALL) is not first


async def test_database_outage_during_a_tool_hands_the_call_over() -> None:
    down_reasons: list[str] = []

    async def tool(_call: ToolCall, _key: str) -> str:
        raise DatabaseUnavailable

    async def database_down() -> None:
        down_reasons.append("db")

    llm = ScriptedLLM(replies=[(TOOL_CALL,)])
    service = llm_with_tool(llm, tool, on_database_unavailable=database_down)

    down, _ = await run_test(service, frames_to_send=[context_frame(), SleepFrame(sleep=0.2)])

    assert down_reasons == ["db"]
    assert frames_of(down, LLMTextFrame) == []  # Nothing is promised to the caller.


# --- Turn metrics --------------------------------------------------------------------------


async def test_turn_metrics_report_every_link() -> None:
    def slow_guardrail(text: str) -> str:
        import time

        time.sleep(0.02)
        return text

    llm = FakeLLM(tokens=("Да", " всё готово."), first_token_delay=0.05, token_delay=0.03)
    tts = FakeTTS(delay=0.04)
    built = build_call_pipeline(
        llm=ResilientLLMService(llm, None, no_op, policy=FAST),
        tts=ResilientTTSService(tts, None, no_op),
        output=PlayingOutput(),
        dialog=permissive_dialog(slow_guardrail),
        on_transfer=lambda _reason: no_op(),
        system_prompt="s",
        speech_timeout=0.05,
    )
    turns: list[TurnTimings] = []

    await run_test(
        built.pipeline,
        frames_to_send=[
            VADUserStoppedSpeakingFrame(stop_secs=0.2),
            said("сколько стоит"),
            SleepFrame(sleep=0.7),
        ],
        observers=[TurnMetricsObserver("c1", turns.append)],
    )

    assert len(turns) == 1
    turn = turns[0]
    assert turn.vad_ms == pytest.approx(200, abs=1)
    assert turn.stt_ms is not None and turn.stt_ms >= 0
    assert turn.llm_first_token_ms >= 50
    assert turn.llm_first_fragment_ms >= turn.llm_first_token_ms + 25
    assert turn.guardrail_ms >= 20
    assert turn.tts_ms >= 35
    assert turn.total_ms >= turn.llm_first_fragment_ms + turn.tts_ms


async def test_loop_lag_monitor_sees_a_blocked_loop() -> None:
    import time

    monitor = LoopLagMonitor(interval=0.01)
    task = asyncio.create_task(monitor.run())
    await asyncio.sleep(0.03)
    time.sleep(0.05)
    await asyncio.sleep(0.03)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert max(monitor.samples_ms) >= 30


# --- Media serializer and token ------------------------------------------------------------


async def test_serializer_maps_audio_clear_and_hangup() -> None:
    protocol = FakeMediaProtocol()
    serializer = TelephonyFrameSerializer(protocol)

    wire = await serializer.serialize(
        OutputAudioRawFrame(audio=b"\x01\x02", sample_rate=8000, num_channels=1)
    )
    assert wire is not None and protocol.decode(wire).audio == b"\x01\x02"  # type: ignore[union-attr]
    assert json.loads(await serializer.serialize(InterruptionFrame()))["event"] == "clear"  # type: ignore[arg-type]

    frame = await serializer.deserialize(protocol.encode_audio(b"\x03\x04"))
    assert isinstance(frame, InputAudioRawFrame) and frame.audio == b"\x03\x04"
    assert not serializer.stopped

    assert await serializer.deserialize(json.dumps({"event": "stop"})) is None
    assert serializer.stopped
    assert protocol.decode(json.dumps({"event": "stop"})).kind is MediaEventKind.STOP  # type: ignore[union-attr]


def claims() -> MediaClaims:
    return MediaClaims(uuid4(), uuid4(), uuid4(), "2026-11-09T00:00:00+00:00", "w1", False, 2e9)


def test_media_token_rejects_forgery_and_expiry() -> None:
    token = issue_media_token(b"s", claims())
    assert verify_media_token(b"s", token).worker_id == "w1"
    with pytest.raises(InvalidMediaToken):
        verify_media_token(b"other", token)
    forged = token[::-1]
    with pytest.raises(InvalidMediaToken):
        verify_media_token(b"s", forged)
    with pytest.raises(InvalidMediaToken):
        verify_media_token(b"s", token, now=3e9)


# --- Failure scenarios on the whole pipeline ------------------------------------------------


class DeadPool:
    def connection(self) -> Any:
        raise OperationalError("db down")


def voice_settings() -> VoiceSettings:
    return VoiceSettings(
        transfer_target="+79990000002",
        forwarded_number="+79990000001",
        mode=ForwardingMode.BUSY,
        greeting="Здравствуйте.",
        disclosure="Вы говорите с ботом.",
        timezone="UTC",
        work_start=time(0, 0),
        work_end=time(23, 59, 59),
        whisper_supported=False,
    )


def make_session(
    stt: list[FakeSTT], redis: Any, telephony: FakeTelephony, llm: Any = None
) -> CallSession:
    providers = CallProviders(
        llm=llm or FakeLLM(tokens=("Ответ.",)),
        llm_fallback=None,
        tts=FakeTTS(),
        tts_fallback=None,
        stt=stt,
        telephony=telephony,
        protocol=FakeMediaProtocol(),
    )
    ref = CallRef(uuid4(), uuid4(), uuid4(), datetime.now(UTC))
    return CallSession(
        ref, voice_settings(), providers, redis, DeadPool(),  # type: ignore[arg-type]
        dialog=permissive_dialog(),
    )


async def speak_through(session: CallSession) -> None:
    _task, built = session.build(Passthrough(), PlayingOutput())
    await run_test(built.pipeline, frames_to_send=[AUDIO, SleepFrame(sleep=1.5)])


async def test_redis_outage_keeps_the_call_going_and_flags_the_loss() -> None:
    redis = MemoryRedis(failing=True)
    telephony = FakeTelephony()
    stt = FakeSTT(connections=[[final("u1", "сколько стоит")]])
    session = make_session([stt], redis, telephony)

    await speak_through(session)

    assert session.buffer.degraded
    assert any(turn["text"] == "сколько стоит" for turn in session.buffer.turns())
    assert telephony.transfers == []


async def test_all_stt_down_transfers_the_call_to_a_person() -> None:
    telephony = FakeTelephony()
    session = make_session([FakeSTT(), FakeSTT()], MemoryRedis(), telephony)

    await speak_through(session)

    assert session.transfer.reason is TransferReason.PROVIDER_FAILURE
    assert [item[1] for item in telephony.transfers] == ["+79990000002"]


async def test_database_outage_mid_call_promises_nothing_and_transfers() -> None:
    telephony = FakeTelephony()

    async def tool(_call: ToolCall, _key: str) -> str:
        raise DatabaseUnavailable

    llm = ScriptedLLM(replies=[(TOOL_CALL,)])
    session = make_session([FakeSTT(connections=[[final("u1", "запишите меня")]])],
                           MemoryRedis(), telephony, llm=llm)
    session.tools = ToolRunner(tool)

    await speak_through(session)

    assert session.transfer.reason is TransferReason.DATABASE_UNAVAILABLE
    assert telephony.transfers
    # The mandatory disclosure may have played; no reply from the model did.
    spoken = [turn["text"] for turn in session.buffer.turns() if turn["role"] == "assistant"]
    assert all(text == voice_settings().disclosure for text in spoken)


async def test_call_ending_after_handover_is_reported_as_transferred() -> None:
    session = make_session([FakeSTT(), FakeSTT()], MemoryRedis(), FakeTelephony())

    await speak_through(session)

    assert session._outcome() == ("transferred", "transferred")


async def test_transfer_with_postgres_down_tells_caller_and_alerts() -> None:
    alerts: list[str] = []
    telephony = FakeTelephony(transfer_result=TransferStatus.BUSY)

    async def down(_reason: str) -> None:
        raise DatabaseUnavailable

    async def alert(code: str) -> None:
        alerts.append(code)

    transfer = CallTransfer(
        call_id="c1",
        telephony=telephony,
        transfer_target="+79990000002",
        mode=ForwardingMode.BUSY,
        working_hours=lambda: True,
        create_request=down,
        alert=alert,
    )

    await transfer(TransferReason.CALLER_REQUEST)

    assert alerts == ["alert.request_not_saved"]
    assert telephony.played and telephony.played[0][1] == b"busy"


async def test_a_read_runs_again_and_a_write_stays_cached_for_the_call() -> None:
    counts = {"find_slots": 0, "create_booking": 0}

    async def handler_for(name: str) -> Any:
        async def run(_args: Any, _key: str) -> ToolResult:
            counts[name] += 1
            return ToolResult()

        return run

    dialog = permissive_dialog()
    dialog.gateway = ToolGateway(
        [ToolSpec(name="find_slots", description="d"),
         ToolSpec(name="create_booking", description="d", side_effect=True)],
        {name: await handler_for(name) for name in counts},
    )  # fmt: skip
    runner = ToolRunner(dialog.run_tool)
    dialog.bind_tools(runner.forget)

    read = ToolCall("find_slots", {})
    write = ToolCall("create_booking", {})
    for call in (read, read, write, write):
        await runner.start(call)

    assert counts == {"find_slots": 2, "create_booking": 1}


class FailingPool:
    @contextlib.contextmanager
    def connection(self) -> Any:
        yield object()


async def test_failed_hangup_after_a_refusal_alerts_and_ends_the_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = make_session([FakeSTT()], MemoryRedis(), FakeTelephony())
    session.ref = replace(session.ref, attempt_id=uuid4())
    session.pool = FailingPool()  # type: ignore[assignment]
    alerts: list[str] = []
    queued: list[Any] = []

    async def failing(*_args: Any) -> None:
        raise ProviderError("hangup")

    class Task:
        async def queue_frame(self, frame: Any) -> None:
            queued.append(frame)

    monkeypatch.setattr("apps.voice.session.opt_out_during_call", failing)
    monkeypatch.setattr(
        "apps.voice.session.raise_alert", lambda code, _call_id=None: alerts.append(code)
    )
    session._task = Task()  # type: ignore[assignment]

    await session._opt_out()

    assert alerts == ["alert.opt_out_hangup_failed"]
    assert [type(frame) for frame in queued] == [EndFrame]
