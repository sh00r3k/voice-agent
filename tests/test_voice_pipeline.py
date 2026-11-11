"""Call rules exercised through a real Pipecat PipelineWorker."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test
from voice_dialog import permissive_dialog

from apps.voice.call_transfer import CallTransfer
from apps.voice.processors import FragmentGuardrail, TransferGate
from apps.voice.resilient import ReplyAbortedFrame, ResilientLLMService, ResilientTTSService
from core.providers.base import TransferStatus
from core.providers.fakes import FakeLLM, FakeTelephony, FakeTTS
from core.providers.resilience import LlmPolicy
from core.transfer import ForwardingMode, TransferReason

FAST = LlmPolicy(filler_after=0.05, no_answer_after_filler=0.1, stall=0.1)
TARGET = "+79990000002"


def context() -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=[{"role": "user", "content": "сколько стоит"}]))


def texts(frames: list[Frame]) -> list[str]:
    return [frame.text for frame in frames if isinstance(frame, LLMTextFrame)]


def audio(frames: list[Frame]) -> list[bytes]:
    return [frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame)]


def transcription(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="caller", timestamp="2026-11-09T00:00:00Z")


@dataclass
class Exhausted:
    count: int = 0

    async def __call__(self) -> None:
        self.count += 1


def llm_service(
    primary: FakeLLM, fallback: FakeLLM | None, exhausted: Exhausted
) -> ResilientLLMService:
    return ResilientLLMService(primary, fallback, exhausted, filler=b"filler", policy=FAST)


async def run_llm(service: ResilientLLMService, wait: float = 0.5) -> list[Frame]:
    down, _ = await run_test(service, frames_to_send=[context(), SleepFrame(sleep=wait)])
    return list(down)


async def test_guardrail_releases_checked_sentences_only() -> None:
    down, _ = await run_test(
        FragmentGuardrail(str.upper),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Первое пред"),
            LLMTextFrame("ложение. Второе"),
            LLMFullResponseEndFrame(),
        ],
    )

    assert texts(list(down)) == ["ПЕРВОЕ ПРЕДЛОЖЕНИЕ. ", "ВТОРОЕ "]


@pytest.mark.parametrize("reset", [InterruptionFrame, ReplyAbortedFrame])
async def test_reset_discards_unreleased_text(reset: type[Frame]) -> None:
    down, _ = await run_test(
        FragmentGuardrail(str.upper),
        frames_to_send=[
            LLMTextFrame("Незаконченная реплика"),
            SleepFrame(),
            reset(),
            SleepFrame(),
            LLMFullResponseEndFrame(),
        ],
    )

    assert texts(list(down)) == []


async def test_explicit_request_goes_to_code_and_never_downstream() -> None:
    reasons: list[TransferReason] = []

    async def on_transfer(reason: TransferReason) -> None:
        reasons.append(reason)

    down, _ = await run_test(
        TransferGate(permissive_dialog().plan, on_transfer, playback_limit=0),
        frames_to_send=[transcription("соедините с оператором"), transcription("сколько стоит")],
    )

    assert reasons == [TransferReason.CALLER_REQUEST]
    # After the decision nothing reaches the model, including later utterances.
    assert not [f for f in down if isinstance(f, TranscriptionFrame)]
    spoken = [f.text for f in down if isinstance(f, TTSSpeakFrame)]
    assert spoken == ["Соединяю вас с администратором."]


async def test_fast_model_needs_no_filler() -> None:
    down = await run_llm(llm_service(FakeLLM(tokens=("Да.",)), None, Exhausted()))

    assert texts(down) == ["Да."]
    assert audio(down) == []


async def test_slow_model_gets_filler_and_parallel_fallback() -> None:
    primary = FakeLLM(tokens=("Медленно.",), first_token_delay=1.0)
    fallback = FakeLLM(tokens=("Быстро.",))

    down = await run_llm(llm_service(primary, fallback, Exhausted()))

    assert audio(down) == [b"filler"]
    assert texts(down) == ["Быстро."]
    assert primary.cancelled == 1


async def test_primary_error_is_answered_by_fallback_in_the_same_turn() -> None:
    down = await run_llm(
        llm_service(FakeLLM(fail_after_tokens=0), FakeLLM(tokens=("Запасной.",)), Exhausted())
    )

    assert texts(down) == ["Запасной."]


async def test_no_model_answers_exhausts_to_person() -> None:
    exhausted = Exhausted()

    down = await run_llm(
        llm_service(
            FakeLLM(first_token_delay=2.0), FakeLLM(first_token_delay=2.0), exhausted
        )
    )

    assert exhausted.count == 1
    assert texts(down) == []


async def test_mid_reply_failure_voices_no_partial_and_fallback_continues() -> None:
    primary = FakeLLM(tokens=("Цена сто. ", "Обрыв на сере"), fail_after_tokens=2)
    fallback = FakeLLM(tokens=("Запасной ответ.",))
    tts = FakeTTS()
    pipeline = Pipeline(
        [
            llm_service(primary, fallback, Exhausted()),
            FragmentGuardrail(str),
            ResilientTTSService(tts, None, Exhausted(), canned=b"sorry"),
        ]
    )

    await run_test(pipeline, frames_to_send=[context(), SleepFrame(sleep=0.5)])

    assert tts.spoken == ["Цена сто.", "Запасной ответ."]


async def test_mid_reply_failure_without_fallback_exhausts() -> None:
    exhausted = Exhausted()
    primary = FakeLLM(tokens=("Часть.",), fail_after_tokens=1)

    await run_llm(llm_service(primary, None, exhausted))

    assert exhausted.count == 1


async def test_interruption_cancels_the_model() -> None:
    primary = FakeLLM(tokens=("Раз.", "Два."), first_token_delay=0.3)
    service = llm_service(primary, None, Exhausted())
    service._policy = LlmPolicy(filler_after=5, no_answer_after_filler=5, stall=5)

    await run_test(
        service, frames_to_send=[context(), SleepFrame(sleep=0.1), InterruptionFrame()]
    )

    assert primary.cancelled == 1


async def tts_audio(primary: FakeTTS, fallback: FakeTTS | None, exhausted: Exhausted) -> bytes:
    pipeline = Pipeline(
        [FragmentGuardrail(str), ResilientTTSService(primary, fallback, exhausted, canned=b"sorry")]
    )
    down, _ = await run_test(
        pipeline,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("Ответ."),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.5),
        ],
    )
    # Pipecat aligns PCM to sample boundaries, so compare the joined audio without padding.
    return b"".join(audio(list(down))).rstrip(b"\x00")


async def test_tts_failure_mid_fragment_voices_only_the_fallback() -> None:
    primary = FakeTTS(chunks=3, fail_after_chunks=1)

    result = await tts_audio(primary, FakeTTS(chunks=2), Exhausted())

    assert result == "Ответ.#0Ответ.#1".encode()


async def test_all_tts_down_plays_canned_audio_and_exhausts() -> None:
    exhausted = Exhausted()

    result = await tts_audio(FakeTTS(failing=True), FakeTTS(failing=True), exhausted)

    assert result == b"sorry"
    assert exhausted.count == 1


@dataclass
class Transfer:
    telephony: FakeTelephony = field(default_factory=FakeTelephony)
    requests: list[str] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    console: list[str] = field(default_factory=list)

    def make(self, *, working_hours: bool = True, **options: object) -> CallTransfer:
        async def create_request(reason: str) -> None:
            self.requests.append(reason)

        async def alert(code: str) -> None:
            self.alerts.append(code)

        async def channel(summary: str) -> None:
            self.console.append(summary)

        return CallTransfer(
            call_id="c1",
            telephony=self.telephony,
            transfer_target=TARGET,
            mode=ForwardingMode.BUSY,
            working_hours=lambda: working_hours,
            create_request=create_request,
            alert=alert,
            summary_channel=channel,
            caller_lines=lambda: ["хочу записаться"],
            **options,  # type: ignore[arg-type]
        )

    def played(self) -> list[bytes]:
        return [item[1] for item in self.telephony.played]


async def test_summary_goes_by_sms_and_console_without_whisper() -> None:
    t = Transfer()
    await t.make()(TransferReason.CALLER_REQUEST)

    assert t.telephony.transfers == [("c1", TARGET, None)]
    assert "хочу записаться" in t.telephony.sms[0][1]
    assert t.console == [t.telephony.sms[0][1]]


async def test_completed_transfer_keeps_its_moment_and_summary() -> None:
    t = Transfer()
    transfer = t.make()
    await transfer(TransferReason.CALLER_REQUEST)

    assert transfer.transferred_at is not None
    assert transfer.summary is not None and "хочу записаться" in transfer.summary


async def test_failed_transfer_keeps_no_moment_and_no_summary() -> None:
    t = Transfer()
    t.telephony.transfer_result = TransferStatus.BUSY
    transfer = t.make()
    await transfer(TransferReason.CALLER_REQUEST)

    assert transfer.transferred_at is None
    assert transfer.summary is None


async def test_summary_is_whispered_when_supported() -> None:
    t = Transfer()
    await t.make(whisper_supported=True)(TransferReason.CALLER_REQUEST)

    assert t.telephony.transfers[0][2] is not None
    assert t.telephony.sms == []


async def test_after_hours_creates_callback_without_transfer() -> None:
    t = Transfer()
    await t.make(working_hours=False)(TransferReason.CALLER_REQUEST)

    assert t.requests == ["caller_request"]
    assert t.telephony.transfers == []
    assert t.played() == [b"after-hours"]


@pytest.mark.parametrize("status", [TransferStatus.BUSY, TransferStatus.FAILED])
async def test_failed_transfer_tells_caller_and_creates_callback(status: TransferStatus) -> None:
    t = Transfer()
    t.telephony.transfer_result = status
    await t.make()(TransferReason.CALLER_REQUEST)

    assert t.requests == ["caller_request"]
    assert t.played() == [b"busy"]


async def test_returning_call_is_not_transferred_again() -> None:
    t = Transfer()
    await t.make(returning_call=True)(TransferReason.CALLER_REQUEST)

    assert t.telephony.transfers == []
    assert t.alerts == ["transfer.loop_detected"]
    assert t.requests == ["caller_request"]


async def test_call_is_handed_over_only_once() -> None:
    t = Transfer()
    transfer = t.make()
    await transfer(TransferReason.PROVIDER_FAILURE)
    await transfer(TransferReason.CALLER_REQUEST)

    assert len(t.telephony.transfers) == 1
    assert transfer.reason is TransferReason.PROVIDER_FAILURE
