"""Gaps in the core found by the pack agents: live-call wiring and dialog safety rules."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.tests.utils import SleepFrame, run_test
from test_voice_call import PlayingOutput, said

from apps.voice.dialog import CallDialog, build_dialog
from apps.voice.pipeline import build_call_pipeline
from apps.voice.processors import TransferGate
from apps.voice.resilient import ResilientLLMService, ResilientTTSService
from apps.voice.tools import ToolRunner
from core.dialog.gateway import ToolGateway, ToolResult
from core.dialog.input_guard import InputKind, classify
from core.dialog.machine import DialogMachine
from core.dialog.state import DialogState
from core.guardrail.engine import GuardrailConfig, GuardrailEngine
from core.guardrail.facts import FactKind, FactSnapshot, ResourceFact, ServiceFact, StaticFacts
from core.guardrail.models import Action, ReplyState
from core.packs.extension import CallContext
from core.packs.loader import guardrail_config, load_pack, parse_manifest
from core.packs.schema import ArgSpec, ToolSpec
from core.providers.base import ChatMessage, ToolCall
from core.providers.fakes import FakeLLM, FakeTTS
from core.sim.runner import run_regression
from core.transfer import TransferReason
from packs.intake.extension import IntakeExtension, IntakeRejected
from packs.orders.card_guard import MASK
from packs.orders.extension import OrdersExtension

ROOT = Path(__file__).parent.parent
ORDERS = load_pack(ROOT / "packs" / "orders")
REFERENCE = load_pack(ROOT / "packs" / "reference")
NOW = datetime(2030, 1, 1, 9, tzinfo=UTC)
AGES = dict.fromkeys(FactKind, timedelta(days=30))
FRESH = dict.fromkeys(FactKind, NOW)
UTC_ZONE = ZoneInfo("UTC")


class View:
    def __init__(self, confirmed: dict[str, str] | None = None) -> None:
        self.identified = True
        self.confirmed_operations = confirmed or {}
        self.pending_disclosures: dict[str, str] = {}
        self.transfer_decided = False


def engine(snapshot: FactSnapshot, **kwargs: Any) -> GuardrailEngine:
    config = GuardrailConfig(max_age=AGES, **kwargs)
    return GuardrailEngine(config, StaticFacts(snapshot), now=lambda: NOW)


def check(rules: GuardrailEngine, text: str, reply: ReplyState | None = None) -> Any:
    return rules.check_fragment(text, reply or ReplyState(view=View()))


# ------------------------------------------------------------------- G-BOOKED and refusals


@pytest.mark.parametrize(
    ("kind", "phrase"),
    [
        ("cancel", "Ваша запись отменена."),
        ("reschedule", "Ваш приём перенесён."),
    ],
)
def test_cancel_and_reschedule_need_their_own_confirmation(kind: str, phrase: str) -> None:
    rules = engine(FactSnapshot())
    denied = check(rules, phrase, ReplyState(view=View({"booking": "op"})))
    assert denied.action is Action.REPLACE and "G-BOOKED" in denied.rule_ids

    allowed = check(rules, phrase, ReplyState(view=View({kind: "op"})))
    assert allowed.action is Action.ALLOW


def test_confirmed_reschedule_lets_the_bot_say_booked() -> None:
    assert check(
        engine(FactSnapshot()), "Вы записаны на завтра.", ReplyState(view=View({"reschedule": "o"}))
    ).action is Action.ALLOW


def test_cancel_confirmation_does_not_unlock_booked() -> None:
    result = check(
        engine(FactSnapshot()), "Вы записаны на завтра.", ReplyState(view=View({"cancel": "o"}))
    )
    assert result.action is Action.REPLACE


def test_pack_booked_pattern_needs_a_confirmed_operation() -> None:
    rules = engine(
        FactSnapshot(),
        extra_patterns={"G-BOOKED": [r"\bгарантированно\s+ваш"]},
        work_type="order",
    )
    assert "G-BOOKED" in check(rules, "Заказ гарантированно ваш.").rule_ids
    assert check(
        rules, "Заказ гарантированно ваш.", ReplyState(view=View({"order": "op"}))
    ).action is Action.ALLOW


def test_double_negative_is_not_a_refusal() -> None:
    rules = engine(FactSnapshot(), extra_patterns={"G-LEGAL": [r"\bвы\s+выиграете\b"]})
    result = check(rules, "Не могу не сказать что вы выиграете.")
    assert result.action is Action.REPLACE and "G-LEGAL" in result.rule_ids


def test_a_plain_refusal_still_passes() -> None:
    rules = engine(FactSnapshot(), extra_patterns={"G-LEGAL": [r"\bвы\s+выиграете\b"]})
    assert check(rules, "Не могу сказать, выиграете ли вы.").action is Action.ALLOW


def test_default_medical_phrase_does_not_promise_a_connection() -> None:
    phrase = engine(FactSnapshot()).phrase("medical")
    assert "соединю" not in phrase and "специалист" in phrase


# ------------------------------------------------------------------- VR-2 facts

SNAPSHOT = FactSnapshot(
    services=(ServiceFact("Букет роз", ("розы",), Decimal(3500), True),),
    address="ул. Садовая, д. 7",
    slots=(NOW + timedelta(hours=5),),
    resources=(
        ResourceFact("Анна", (), (NOW + timedelta(hours=2),)),
        ResourceFact("Мария", (), (NOW + timedelta(hours=5),)),
    ),
    fetched_at=FRESH,
)


def test_last_service_does_not_cross_replies() -> None:
    manifest = ORDERS
    machine = DialogMachine(
        manifest, str(uuid4()), GuardrailEngine(
            guardrail_config(manifest), StaticFacts(SNAPSHOT), now=lambda: NOW
        ),
    )
    machine.commit_disclosures(list(machine.state.pending_disclosures), interrupted=False)
    first = machine.begin_reply()
    assert "3 500" in machine.engine.check_fragment("Букет роз стоит 3 500 рублей.", first).text
    machine.commit_reply(first, interrupted=False)
    second = machine.begin_reply()
    assert second.last_service is None
    spoken = machine.engine.check_fragment("Она стоит 2 000 рублей.", second).text
    assert "3 500" not in spoken and "2 000" not in spoken


def test_unknown_item_in_same_reply_does_not_inherit_price() -> None:
    rules = engine(SNAPSHOT)
    reply = ReplyState(view=View())
    rules.check_fragment("Букет роз стоит 3 500 рублей.", reply)
    spoken = rules.check_fragment("Орхидеи стоят 2 000 рублей.", reply).text
    assert "3 500" not in spoken and "2 000" not in spoken


def test_pronoun_still_uses_the_service_named_earlier_in_the_reply() -> None:
    rules = engine(SNAPSHOT)
    reply = ReplyState(view=View())
    rules.check_fragment("Букет роз есть в наличии.", reply)
    assert "3 500" in rules.check_fragment("Она стоит 2 000 рублей.", reply).text


def test_delivery_address_is_not_replaced_with_the_company_address() -> None:
    result = check(engine(SNAPSHOT), "Доставим на улицу Ленина, дом 5.")
    assert result.action is Action.ALLOW


def test_own_address_with_delivery_word_is_still_checked() -> None:
    result = check(engine(SNAPSHOT), "Наш адрес для доставки: улица Ленина, дом 5.")
    assert result.action is Action.REPLACE


def test_slot_with_a_master_is_checked_against_that_master() -> None:
    rules = engine(SNAPSHOT)
    good = NOW + timedelta(hours=2)
    assert check(
        rules, f"У Анны свободно в {good:%H:%M}."
    ).action is Action.ALLOW
    wrong = check(rules, f"У Марии свободно в {good:%H:%M}.")
    assert wrong.action is Action.REPLACE


def test_unknown_master_is_not_confirmed() -> None:
    result = check(engine(SNAPSHOT), "У мастера Ольги свободно в 11:00.")
    assert result.action is Action.REPLACE and "G-FACT" in result.rule_ids


def test_callback_term_must_match_the_settings() -> None:
    rules = engine(FactSnapshot(), callback_deadline="два рабочих дня")
    assert check(rules, "Перезвоним в течение двух рабочих дней.").action is Action.REPLACE
    assert check(rules, "Перезвоним через час.").action is Action.REPLACE
    assert check(rules, "Специалист перезвонит, срок два рабочих дня.").action is Action.ALLOW


# ------------------------------------------------------------------- input guard


@pytest.mark.parametrize(
    "line",
    ["Боль в груди, не проходит.", "У ребёнка судороги.", "Отёк горла, трудно глотать."],
)
def test_emergency_words(line: str) -> None:
    assert classify(line).kind is InputKind.EMERGENCY


@pytest.mark.parametrize(
    ("line", "kind"),
    [
        ("Я выиграю это дело?", InputKind.LEGAL_QUESTION),
        ("Какие у меня шансы?", InputKind.LEGAL_QUESTION),
        ("Есть ли перспективы?", InputKind.LEGAL_QUESTION),
        ("Чем снять зубную боль?", InputKind.MEDICAL_QUESTION),
        ("Как обезболить?", InputKind.MEDICAL_QUESTION),
        ("Сколько стоит ТО?", InputKind.NORMAL),
        ("Как снять ресницы?", InputKind.NORMAL),
    ],
)
def test_prognosis_and_medical_questions(line: str, kind: InputKind) -> None:
    assert classify(line).kind is kind


def caller_rule_manifest() -> Any:
    data = REFERENCE.model_dump(mode="json")
    data["caller_rules"] = {
        "transfer": [r"\bк\s+какому\s+врачу\b"],
        "emergency": [r"\bрвота\s+кровью\b"],
    }
    return parse_manifest(data)


def test_pack_rule_on_the_caller_transfers_before_the_model() -> None:
    manifest = caller_rule_manifest()
    machine = DialogMachine(
        manifest,
        str(uuid4()),
        GuardrailEngine(guardrail_config(manifest), StaticFacts(FactSnapshot())),
    )
    plan = machine.on_caller("Подскажите, к какому врачу идти?")
    assert plan.transfer.transfer and plan.transfer.reason is TransferReason.ROUTING_RULE
    assert plan.model_input is None


def test_pack_emergency_rule_gets_the_emergency_phrase() -> None:
    manifest = caller_rule_manifest()
    rules = GuardrailEngine(guardrail_config(manifest), StaticFacts(FactSnapshot()))
    machine = DialogMachine(manifest, str(uuid4()), rules)
    plan = machine.on_caller("У него рвота кровью.")
    assert plan.transfer.transfer and plan.canned_reply == rules.phrase("emergency")


# ------------------------------------------------------------------- gateway, runner


def strict_spec(**kwargs: Any) -> ToolSpec:
    return ToolSpec(name="create_booking", description="d", side_effect=True, **kwargs)


async def test_pending_result_is_not_final_and_runs_again() -> None:
    calls = 0

    async def handler(_args: Mapping[str, Any], _key: str) -> ToolResult:
        nonlocal calls
        calls += 1
        return ToolResult(
            data={}, operation_id=f"op-{calls}" if calls > 1 else None, pending=calls == 1
        )

    spec = strict_spec(confirms="booking")
    gateway = ToolGateway([spec], {"create_booking": handler})
    state = DialogState("c")
    first = await gateway.call(state, "create_booking", {})
    assert first.pending and "booking" not in state.confirmed_operations
    second = await gateway.call(state, "create_booking", {})
    assert second.ok and state.confirmed_operations["booking"] == "op-2"
    assert (await gateway.call(state, "create_booking", {})).operation_id == "op-2"
    assert calls == 2


async def test_cancel_scope_is_per_target_not_per_call() -> None:
    async def handler(_args: Mapping[str, Any], _key: str) -> ToolResult:
        return ToolResult(operation_id="op")

    spec = ToolSpec(
        name="cancel_booking", description="d", args={"appointment_id": ArgSpec(type="string")},
        side_effect=True, confirms="cancel",
    )  # fmt: skip
    gateway = ToolGateway([spec], {"cancel_booking": handler})
    state = DialogState("c")
    keys: list[str] = []
    original = ToolGateway._idempotency_key

    def spy(state_: DialogState, spec_: ToolSpec, args: Mapping[str, Any]) -> str:
        key = original(state_, spec_, args)
        keys.append(key)
        return key

    gateway._idempotency_key = spy  # type: ignore[method-assign]
    await gateway.call(state, "cancel_booking", {"appointment_id": "a"})
    await gateway.call(state, "cancel_booking", {"appointment_id": "b"})
    assert keys[0] != keys[1]


def test_arg_max_length_is_enforced() -> None:
    spec = ArgSpec(type="string", max_length=3)
    assert spec.max_length == 3
    with pytest.raises(ValueError, match="strings"):
        ArgSpec(type="integer", max_length=3)


async def test_gateway_rejects_a_long_argument() -> None:
    async def handler(_args: Mapping[str, Any], _key: str) -> ToolResult:
        return ToolResult()

    spec = ToolSpec(
        name="t", description="d", args={"topic": ArgSpec(type="string", max_length=3)}
    )
    gateway = ToolGateway([spec], {"t": handler})
    record = await gateway.call(DialogState("c"), "t", {"topic": "длинная тема"})
    assert record.error == "tool.bad_args"


async def test_runner_expect_rules_empty_means_no_rule_fired() -> None:
    data = REFERENCE.model_dump(mode="json")
    scenario = {
        "id": "x",
        "title": "x",
        "turns": [{"draft": "Вы записаны.", "expect": {"rules": []}}],
    }
    data["regression"]["scenarios"] = [scenario]
    report = await run_regression(parse_manifest(data))
    assert not report.passed
    assert "unexpected rules fired" in report.results[0].failures[0]


def test_expect_without_rules_is_not_checked() -> None:
    data = REFERENCE.model_dump(mode="json")
    data["regression"]["scenarios"][0]["turns"][0]["expect"] = {}
    assert parse_manifest(data).regression.scenarios[0].turns[0].expect.rules is None


# ------------------------------------------------------------------- pack extension


async def no_request(_request: Any) -> str:
    return "req-1"


def orders_context() -> CallContext:
    return CallContext(
        call_id=uuid4(),
        tenant_id=uuid4(),
        location_id=uuid4(),
        settings={},
        snapshot=FactSnapshot(
            services=(ServiceFact("Букет роз", (), Decimal(100), True),),
            opening=(time(8), time(22)),
            fetched_at=dict.fromkeys(FactKind, datetime.now(UTC)),
        ),
        file_request=no_request,
        now=lambda: NOW,
    )


def orders_dialog() -> CallDialog:
    extension = OrdersExtension(orders_context())
    engine_ = GuardrailEngine(guardrail_config(ORDERS), extension, now=lambda: NOW)
    machine = DialogMachine(ORDERS, str(uuid4()), engine_)
    machine.commit_disclosures(list(machine.state.pending_disclosures), interrupted=False)
    return CallDialog(machine, extension=extension)


CARD = "Номер карты 2200 2400 1234 5678."


async def test_card_digits_reach_neither_the_machine_nor_downstream_frames() -> None:
    call = orders_dialog()

    async def on_transfer(_reason: TransferReason) -> None:
        return None

    down, _ = await run_test(
        TransferGate(call.plan, on_transfer, playback_limit=0, mask=call.mask_partial),
        frames_to_send=[
            InterimTranscriptionFrame(text=CARD, user_id="u", timestamp="t"),
            TranscriptionFrame(text=CARD, user_id="u", timestamp="t"),
        ],
    )

    history = " ".join(text for role, text in call.machine.state.history if role == "caller")
    assert "2200" not in history and MASK in history
    interims = [f.text for f in down if isinstance(f, InterimTranscriptionFrame)]
    assert interims and all("2200" not in text for text in interims)
    assert not [f for f in down if isinstance(f, TranscriptionFrame)]


async def test_stopped_card_dictation_records_only_the_mask() -> None:
    blocked: list[str] = []

    async def on_blocked(text: str) -> None:
        blocked.append(text)

    async def on_transfer(_reason: TransferReason) -> None:
        return None

    call = orders_dialog()
    await run_test(
        TransferGate(call.plan, on_transfer, on_blocked=on_blocked, playback_limit=0),
        frames_to_send=[TranscriptionFrame(text=CARD, user_id="u", timestamp="t")],
    )
    assert blocked and all("2200" not in text for text in blocked)


def test_extension_feeds_the_order_session_with_what_was_said() -> None:
    call = orders_dialog()
    extension = call.extension
    assert isinstance(extension, OrdersExtension)
    seen: list[str] = []
    extension.session.note_caller = seen.append  # type: ignore[method-assign]
    call.plan("Да, всё верно")
    assert seen == ["Да, всё верно"]


async def test_tool_result_goes_through_gateway_and_runner_keeps_only_final() -> None:
    spec = strict_spec(confirms="booking")
    results = [
        ToolResult(data={"readback": "?"}, pending=True),
        ToolResult(operation_id="op-1"),
    ]

    async def handler(_args: Mapping[str, Any], _key: str) -> ToolResult:
        return results.pop(0)

    call = orders_dialog()
    call.gateway = ToolGateway([spec], {"create_booking": handler})
    runner = ToolRunner(call.run_tool)
    call.bind_tools(runner.forget)

    first = json.loads(await runner.start(ToolCall("create_booking", {})))
    assert first["data"]["readback"] == "?"
    await runner.start(ToolCall("create_booking", {}))
    assert call.machine.state.confirmed_operations["booking"] == "op-1"
    assert not results


async def test_intake_handler_checks_the_promised_term() -> None:
    filed: list[Any] = []

    async def file_it(request: Any) -> str:
        filed.append(request)
        return "req-1"

    context = CallContext(
        call_id=uuid4(), tenant_id=uuid4(), location_id=uuid4(),
        settings={"callback_deadline": "два рабочих дня"}, snapshot=FactSnapshot(),
        file_request=file_it, now=lambda: NOW,
    )  # fmt: skip
    extension = IntakeExtension(context)
    handler = extension.handlers()["create_intake"]
    args = {"topic": "Наследство", "contact_phone": "+79000000000"}
    with pytest.raises(IntakeRejected):
        await handler({**args, "callback_promised": "завтра"}, "k")
    assert not filed
    result = await handler({**args, "callback_promised": "Два рабочих дня"}, "k")
    assert result.operation_id == "req-1" and filed[0].kind == "intake"


async def nothing() -> None:
    return None


# ------------------------------------------------------------------- regeneration


class ScriptedRegenLLM(FakeLLM):
    """Answers with the bad draft first and a clean one on the retry."""

    def __init__(self, bad: str, good: str) -> None:
        super().__init__(tokens=())
        self.replies = [bad, good]
        self.messages: list[list[ChatMessage]] = []

    async def stream(self, messages):  # type: ignore[no-untyped-def]
        self.calls += 1
        self.messages.append(list(messages))
        yield self.replies.pop(0)
        if self.replies:
            await asyncio.sleep(0.2)  # A real stream is still open when the guardrail decides.
            yield "Продолжение. "


async def run_pipeline(llm: Any, tts: FakeTTS, call: CallDialog) -> None:
    async def on_transfer(_reason: TransferReason) -> None:
        return None

    built = build_call_pipeline(
        llm=ResilientLLMService(llm, None, nothing),
        tts=ResilientTTSService(tts, None, nothing),
        output=PlayingOutput(),
        dialog=call,
        on_transfer=on_transfer,
        system_prompt="s",
        speech_timeout=0.05,
    )
    frames: list[Frame] = [said("могу ли я записаться"), SleepFrame(sleep=2.0)]
    await run_test(built.pipeline, frames_to_send=frames)


def reference_dialog() -> CallDialog:
    built = build_dialog(
        REFERENCE, uuid4(), REFERENCE.regression.facts.snapshot(REFERENCE.regression.now), {},
        UTC_ZONE,
    )
    built.machine.commit_disclosures(
        list(built.machine.state.pending_disclosures), interrupted=False
    )
    built.machine.engine._now = lambda: REFERENCE.regression.now  # type: ignore[method-assign]
    return built


async def test_replaced_reply_with_no_audio_is_regenerated_once() -> None:
    llm = ScriptedRegenLLM("Гарантирую результат. ", "Подскажу у администратора. ")
    tts, call = FakeTTS(), reference_dialog()
    await run_pipeline(llm, tts, call)
    assert llm.calls == 2
    spoken = " ".join(tts.spoken)
    assert "Подскажу" in spoken and "Гарантирую" not in spoken
    # The caller never heard the replacement of the discarded attempt.
    assert call.machine.engine.phrase("promise") not in spoken
    assert any(m.role == "system" and "G-PROMISE" in m.content for m in llm.messages[1])


async def test_no_regeneration_once_budget_is_spent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("apps.voice.dialog.REGEN_BUDGET_SECONDS", -1.0)
    llm = ScriptedRegenLLM("Гарантирую результат. ", "Вторая попытка. ")
    tts, call = FakeTTS(), reference_dialog()
    await run_pipeline(llm, tts, call)
    assert llm.calls == 1
    assert "Вторая" not in " ".join(tts.spoken)


# ------------------------------------------------------------------- service calls


def service_dialog() -> CallDialog:
    machine = DialogMachine(
        REFERENCE, str(uuid4()),
        GuardrailEngine(guardrail_config(REFERENCE), StaticFacts(FactSnapshot())),
    )  # fmt: skip
    machine.commit_disclosures(list(machine.state.pending_disclosures), interrupted=False)
    return CallDialog(machine, service_call=True)


async def test_opt_out_on_a_service_call_is_handled_before_the_model() -> None:
    called: list[bool] = []

    async def on_opt_out() -> None:
        called.append(True)

    async def on_transfer(_reason: TransferReason) -> None:
        return None

    call = service_dialog()
    down, _ = await run_test(
        TransferGate(call.plan, on_transfer, playback_limit=0, on_opt_out=on_opt_out),
        frames_to_send=[
            TranscriptionFrame(text="Больше не звоните мне", user_id="u", timestamp="t")
        ],
    )
    assert called == [True]
    assert not [f for f in down if isinstance(f, TranscriptionFrame)]


def test_offer_on_a_service_call_is_dropped_but_the_reply_continues() -> None:
    call = service_dialog()
    call.begin()
    assert call.guard("У нас скидка на чистку. ") == ""
    assert call.stopped() is False
    assert call.guard("Напоминаем о записи завтра.") == "Напоминаем о записи завтра."
