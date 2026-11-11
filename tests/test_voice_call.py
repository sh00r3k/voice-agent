"""Whole-call behaviour through Pipecat, with a transport that takes real playback time."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

from loguru import logger as loguru
from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from voice_dialog import permissive_dialog

from apps.voice.pipeline import (
    CallPipeline,
    PlaybackTracker,
    SpeechTracker,
    build_call_pipeline,
    silence_framework_logs,
)
from apps.voice.resilient import ResilientLLMService, ResilientTTSService
from core.dialog.input_guard import strip_data_marks
from core.integrations.tools import BookingCall, BookingDesk, _Pending
from core.providers.fakes import FakeLLM, FakeTTS
from core.transfer import TransferReason


class PlayingOutput(BaseOutputTransport):
    """Holds each chunk for its playback time and records what was written."""

    def __init__(self, seconds_per_chunk: float = 0.0, **kwargs: Any) -> None:
        super().__init__(
            TransportParams(audio_out_enabled=True, audio_out_sample_rate=8000), **kwargs
        )
        self.seconds_per_chunk = seconds_per_chunk
        self.written = 0

    async def start(self, frame: Any) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        await asyncio.sleep(self.seconds_per_chunk)
        self.written += 1
        return True


async def nothing() -> None:
    return None


async def no_transfer(reason: TransferReason) -> None:
    raise AssertionError(reason)


def said(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="caller", timestamp="2026-11-09T00:00:00Z")


def interim(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(
        text=text, user_id="caller", timestamp="2026-11-09T00:00:00Z"
    )


def call(
    llm: FakeLLM, tts: FakeTTS, output: FrameProcessor, *, chunks: int | None = None
) -> CallPipeline:
    if chunks is not None:
        tts.chunks = chunks
    return build_call_pipeline(
        llm=ResilientLLMService(llm, None, nothing),
        tts=ResilientTTSService(tts, None, nothing),
        output=output,
        dialog=permissive_dialog(),
        on_transfer=no_transfer,
        system_prompt="Ты администратор.",
        speech_timeout=0.05,
    )


def plain(text: str) -> str:
    return strip_data_marks(text)


def assistant_text(built: CallPipeline) -> str:
    return " ".join(
        str(message["content"])
        for message in built.context.get_messages()
        if isinstance(message, dict) and message["role"] == "assistant"
    )


def users(built: CallPipeline) -> list[str]:
    return [
        plain(str(message["content"]))
        for message in built.context.get_messages()
        if isinstance(message, dict) and message["role"] == "user"
    ]


async def test_caller_turn_reaches_model_and_played_reply_enters_history() -> None:
    llm, tts = FakeLLM(tokens=("Цена сто рублей.",)), FakeTTS()
    built = call(llm, tts, PlayingOutput())

    frames: list[Frame] = [said("сколько стоит приём"), SleepFrame(sleep=1.5)]
    await run_test(built.pipeline, frames_to_send=frames)

    assert llm.calls == 1
    assert users(built) == ["сколько стоит приём"]
    assert tts.spoken == ["Цена сто рублей."]
    assert "Цена сто рублей" in assistant_text(built)


SLOW_REPLY = ("Первое предложение. ", "Второе предложение. ", "Третье предложение.")


async def test_barge_in_stops_playback_and_keeps_unplayed_text_out_of_history() -> None:
    llm, tts = FakeLLM(tokens=SLOW_REPLY), FakeTTS()
    output = PlayingOutput(seconds_per_chunk=0.3)
    built = call(llm, tts, output, chunks=20)

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("расскажите подробно"),
            SleepFrame(sleep=0.6),
            interim("подождите пожалуйста"),
            SleepFrame(sleep=1.5),
        ],
    )

    assert "Третье" not in assistant_text(built)


async def test_short_agreement_does_not_interrupt() -> None:
    llm, tts = FakeLLM(tokens=SLOW_REPLY), FakeTTS()
    built = call(llm, tts, PlayingOutput(seconds_per_chunk=0.3), chunks=20)

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("расскажите подробно"),
            SleepFrame(sleep=0.6),
            interim("угу"),
            SleepFrame(sleep=2.0),
        ],
    )

    assert "Третье" in assistant_text(built)


async def test_bots_own_voice_does_not_interrupt() -> None:
    llm, tts = FakeLLM(tokens=SLOW_REPLY), FakeTTS()
    built = call(llm, tts, PlayingOutput(seconds_per_chunk=0.3), chunks=20)

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("расскажите подробно"),
            SleepFrame(sleep=0.6),
            interim("первое предложение"),
            SleepFrame(sleep=2.0),
        ],
    )

    assert "Третье" in assistant_text(built)


def with_disclosure(
    llm: FakeLLM, tts: FakeTTS, output: PlayingOutput | None = None, chunks: int | None = None
) -> CallPipeline:
    if chunks is not None:
        tts.chunks = chunks
    return build_call_pipeline(
        llm=ResilientLLMService(llm, None, nothing),
        tts=ResilientTTSService(tts, None, nothing),
        output=output or PlayingOutput(),
        dialog=permissive_dialog(),
        on_transfer=no_transfer,
        system_prompt="Ты администратор.",
        speech_timeout=0.05,
        disclosure="Вы говорите с ботом.",
    )


async def test_disclosure_is_spoken_before_the_first_reply() -> None:
    tts = FakeTTS()
    built = with_disclosure(FakeLLM(tokens=("Ответ.",)), tts)

    await run_test(built.pipeline, frames_to_send=[said("добрый день"), SleepFrame(sleep=1.5)])

    assert tts.spoken == ["Вы говорите с ботом.", "Ответ."]


async def test_played_disclosure_is_not_repeated() -> None:
    tts = FakeTTS()
    built = with_disclosure(FakeLLM(tokens=("Ответ.",)), tts)
    built.context.add_message({"role": "assistant", "content": "Вы говорите с ботом."})

    await run_test(built.pipeline, frames_to_send=[said("добрый день"), SleepFrame(sleep=1.5)])

    assert tts.spoken == ["Ответ."]


DISCLOSURE = "Вы говорите с ботом."


async def test_interrupted_disclosure_is_spoken_again_before_the_reply() -> None:
    tts = FakeTTS(chunk_bytes=800)
    llm = FakeLLM(tokens=("Ответ.",))
    built = with_disclosure(llm, tts, output=PlayingOutput(seconds_per_chunk=0.05), chunks=20)

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("добрый день"),
            SleepFrame(sleep=0.2),
            interim("подождите пожалуйста"),
            SleepFrame(sleep=0.2),
            said("подождите пожалуйста"),
            SleepFrame(sleep=4.0),  # The repeated disclosure now plays through to the end.
            said("так сколько стоит"),
            SleepFrame(sleep=2.5),
        ],
    )

    assert tts.spoken[:4] == [DISCLOSURE, "Ответ.", DISCLOSURE, "Ответ."]
    assert tts.spoken[4:] == ["Ответ."]  # Heard in full once: never repeated again.
    assert DISCLOSURE in assistant_text(built)


async def test_fully_played_disclosure_survives_a_later_interruption() -> None:
    tts = FakeTTS(chunk_bytes=800)
    built = with_disclosure(
        FakeLLM(tokens=("Ответ.",)), tts, output=PlayingOutput(seconds_per_chunk=0.02), chunks=20
    )

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("добрый день"),
            SleepFrame(sleep=2.0),
            interim("подождите пожалуйста"),
            SleepFrame(sleep=0.1),
            said("спасибо большое"),
            SleepFrame(sleep=2.0),
        ],
    )

    assert tts.spoken.count(DISCLOSURE) == 1


def test_framework_logs_are_silenced() -> None:
    sink: list[str] = []
    loguru.add(sink.append)
    silence_framework_logs()

    loguru.debug("транскрипт абонента")

    assert sink == []


def test_tracker_recognizes_only_the_bots_own_words() -> None:
    tracker = SpeechTracker()
    tracker.add("Приём завтра в девять.")

    assert tracker.is_echo("приём завтра в девять")
    assert not tracker.is_echo("подождите пожалуйста")
    tracker.clear()
    assert not tracker.is_echo("приём завтра в девять")


# --- a reply counts as heard only when the transport has played it


READBACK = "Записываю вас на консультацию завтра в десять"


def readback_call(
    *, seconds_per_chunk: float = 0.3, chunks: int = 5
) -> tuple[CallPipeline, Any, list[str]]:
    """A real pipeline and booking desk, with a read-back waiting for the caller's yes."""
    dialog = permissive_dialog()
    disclosed: list[str] = []

    def check(fragment: str) -> str:
        reply = dialog.current()
        reply.spoken.append(fragment)
        reply.disclosures_included.append("recording")
        disclosed.append(fragment)
        return fragment

    dialog.check = staticmethod(check)  # type: ignore[method-assign,assignment]
    desk = BookingDesk(
        BookingCall(
            pool=None, tenant_id=uuid4(), location_id=uuid4(), call_id=uuid4(),  # type: ignore[arg-type]
            provider="fake", adapter=None, timezone=ZoneInfo("Europe/Moscow"),
            caller_phone=None, caller_name="", now=lambda: datetime.now(UTC),
        )
    )  # fmt: skip
    desk._last = _Pending(READBACK, run=lambda _c: None)  # type: ignore[arg-type,return-value]
    dialog.desk = desk
    llm, tts = FakeLLM(tokens=(READBACK,)), FakeTTS()
    tts.chunks = chunks
    tts.chunk_bytes = 320  # One transport chunk each: the audio really takes its playback time.
    built = build_call_pipeline(
        llm=ResilientLLMService(llm, None, nothing),
        tts=ResilientTTSService(tts, None, nothing),
        output=PlayingOutput(seconds_per_chunk=seconds_per_chunk),
        dialog=dialog,
        on_transfer=no_transfer,
        system_prompt="Ты администратор.",
        speech_timeout=0.05,
    )
    return built, desk, disclosed


async def test_interrupted_readback_is_not_heard() -> None:
    built, desk, _ = readback_call()

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("запишите меня завтра"),
            SleepFrame(sleep=0.7),
            interim("подождите пожалуйста"),
            SleepFrame(sleep=1.0),
        ],
    )

    assert not desk._last.heard


async def test_fully_played_readback_is_heard() -> None:
    built, desk, _ = readback_call()

    await run_test(
        built.pipeline, frames_to_send=[said("запишите меня завтра"), SleepFrame(sleep=2.5)]
    )

    assert desk._last.heard


async def test_yes_during_the_readback_does_not_count_as_agreement() -> None:
    built, desk, _ = readback_call()

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("запишите меня завтра"),
            SleepFrame(sleep=0.7),
            said("да"),  # One word: playback goes on, and the caller has not heard it all.
            SleepFrame(sleep=2.5),
        ],
    )

    assert desk._last.heard  # The read-back finished later,
    assert not desk._last.agreed  # but the yes came before it.


async def test_disclosure_in_a_reply_counts_only_after_playback() -> None:
    built, _, _ = readback_call()
    state = _state_of(built)

    await run_test(
        built.pipeline,
        frames_to_send=[
            said("запишите меня завтра"),
            SleepFrame(sleep=0.7),
            interim("подождите пожалуйста"),
            SleepFrame(sleep=1.0),
        ],
    )

    assert "recording" not in state.spoken_disclosures


async def test_disclosure_in_a_fully_played_reply_counts() -> None:
    built, _, _ = readback_call()
    state = _state_of(built)

    await run_test(
        built.pipeline, frames_to_send=[said("запишите меня завтра"), SleepFrame(sleep=2.5)]
    )

    assert "recording" in state.spoken_disclosures


def _state_of(built: CallPipeline) -> Any:
    tracker = next(p for p in built.pipeline.processors if isinstance(p, PlaybackTracker))
    return tracker._dialog.machine.state
