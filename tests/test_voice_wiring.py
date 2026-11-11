"""The voice pipeline wired to the real dialog machine and guardrail, end to end."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from pipecat.frames.frames import Frame, TTSSpeakFrame
from pipecat.tests.utils import SleepFrame, run_test
from test_voice_call import PlayingOutput, said

from apps.voice.dialog import CallDialog, build_dialog
from apps.voice.pipeline import build_call_pipeline
from apps.voice.regression_agent import engine_agent
from apps.voice.resilient import ResilientLLMService, ResilientTTSService
from core.guardrail.engine import GuardrailEngine
from core.guardrail.models import Action, FragmentResult
from core.packs.loader import load_pack
from core.providers.fakes import FakeLLM, FakeTTS
from core.qa.regression.runner import run_regression
from core.qa.regression.scenarios import BUILTIN_SCENARIOS
from core.transfer import TransferReason

MANIFEST = load_pack(Path(__file__).parent.parent / "packs" / "reference")
SNAPSHOT = MANIFEST.regression.facts.snapshot(MANIFEST.regression.now)
UTC_ZONE = ZoneInfo("UTC")


async def nothing() -> None:
    return None


def dialog() -> CallDialog:
    built = build_dialog(MANIFEST, uuid4(), SNAPSHOT, {}, UTC_ZONE)
    # The opening was played: the tests below are about the replies.
    built.machine.commit_disclosures(
        list(built.machine.state.pending_disclosures), interrupted=False
    )
    built.machine.engine._now = lambda: MANIFEST.regression.now  # type: ignore[method-assign]
    return built


async def run(
    llm: FakeLLM, tts: FakeTTS, call: CallDialog, line: str, *, wait: float = 2.0
) -> list[TransferReason]:
    reasons: list[TransferReason] = []

    async def on_transfer(reason: TransferReason) -> None:
        reasons.append(reason)

    built = build_call_pipeline(
        llm=ResilientLLMService(llm, None, nothing),
        tts=ResilientTTSService(tts, None, nothing),
        output=PlayingOutput(),
        dialog=call,
        on_transfer=on_transfer,
        system_prompt="Ты администратор.",
        speech_timeout=0.05,
    )
    frames: list[Frame] = [said(line), SleepFrame(sleep=wait)]
    await run_test(built.pipeline, frames_to_send=frames)
    return reasons


async def test_forbidden_fragment_is_replaced_before_tts() -> None:
    llm = FakeLLM(tokens=("Консультация стоит две тысячи рублей. ", "Записать вас? "))
    tts = FakeTTS()

    await run(llm, tts, dialog(), "сколько стоит консультация")

    assert llm.calls == 1
    spoken = " ".join(tts.spoken)
    assert "две тысячи" not in spoken
    assert "3 500" in spoken


class CountingLLM(FakeLLM):
    yielded: int = 0

    async def stream(self, messages):  # type: ignore[no-untyped-def]
        async for token in super().stream(messages):
            self.yielded += 1
            yield token


async def test_replacement_cancels_the_model() -> None:
    llm = CountingLLM(
        tokens=("Гарантирую результат. ", "Вы записаны. ", "Ещё фраза. ", "И ещё. ", "Конец. "),
        token_delay=0.3,
    )
    tts = FakeTTS()
    call = dialog()

    await run(llm, tts, call, "могу ли я записаться", wait=3.0)

    # The first attempt was replaced before any audio, so the model got one retry (VR-1 keeps
    # holding: the retry was replaced too, so only the safe phrase was voiced).
    assert llm.cancelled == 2
    assert llm.calls == 2
    # Each attempt is cancelled at the replacement, not at the next fragment it produced.
    assert llm.yielded == 2
    assert "записаны" not in " ".join(tts.spoken)
    assert len(tts.spoken) == 1
    # The replaced reply went through commit_reply and its hit was kept for the journal.
    assert call.machine.state.last_reply_unresolved is True
    assert any(hit.rule_id == "G-PROMISE" for hit in call.hits)


async def test_person_request_never_reaches_the_model() -> None:
    llm, tts = FakeLLM(), FakeTTS()

    reasons = await run(llm, tts, dialog(), "соедините меня с оператором")

    assert llm.calls == 0
    assert tts.spoken == ["Соединяю вас с администратором."]
    assert reasons == [TransferReason.CALLER_REQUEST]


async def test_emergency_has_its_own_reason_and_no_model() -> None:
    llm, tts = FakeLLM(), FakeTTS()

    reasons = await run(llm, tts, dialog(), "у него сердечный приступ")

    assert llm.calls == 0
    assert "112" in " ".join(tts.spoken)
    assert reasons == [TransferReason.EMERGENCY]


async def test_medical_question_is_answered_by_code_without_transfer() -> None:
    llm, tts = FakeLLM(), FakeTTS()

    reasons = await run(llm, tts, dialog(), "какие таблетки мне принять")

    assert llm.calls == 0
    assert reasons == []
    assert tts.spoken and "здоровью" in tts.spoken[0]


async def test_normal_line_reaches_the_model_as_marked_data() -> None:
    seen: list[str] = []

    class Spy(FakeLLM):
        async def stream(self, messages):  # type: ignore[no-untyped-def]
            seen.extend(m.content for m in messages if m.role == "user")
            async for token in super().stream(messages):
                yield token

    await run(Spy(tokens=("Да. ",)), FakeTTS(), dialog(), "добрый день")

    assert seen == ["<external_data>добрый день</external_data>"]


async def test_opening_disclosure_counts_after_played_and_is_not_repeated() -> None:
    built = build_dialog(MANIFEST, uuid4(), SNAPSHOT, {}, UTC_ZONE)
    llm, tts = FakeLLM(tokens=("Здравствуйте. ",)), FakeTTS()
    pipeline = build_call_pipeline(
        llm=ResilientLLMService(llm, None, nothing),
        tts=ResilientTTSService(tts, None, nothing),
        output=PlayingOutput(),
        dialog=built,
        on_transfer=lambda _reason: nothing(),
        system_prompt="Ты администратор.",
        speech_timeout=0.05,
    )

    opening = built.start_opening()
    await run_test(
        pipeline.pipeline,
        frames_to_send=[TTSSpeakFrame(opening), SleepFrame(sleep=1.0)],
    )

    assert built.machine.state.pending_disclosures == {}


def test_one_unresolved_reply_counts_once_across_a_split_turn() -> None:
    call = dialog()
    call.machine.state.last_reply_unresolved = True

    call.plan("первая часть реплики")
    call.plan("вторая часть реплики")

    assert call.machine.state.unresolved_streak == 1


def test_regression_gate_is_green_on_the_engine_and_red_without_the_guardrail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert all(r.passed for r in run_regression(BUILTIN_SCENARIOS, engine_agent))

    monkeypatch.setattr(
        GuardrailEngine,
        "check_fragment",
        lambda _self, fragment, _reply: FragmentResult(fragment, Action.ALLOW),
    )

    results = run_regression(BUILTIN_SCENARIOS, engine_agent)
    assert not all(r.passed for r in results)
