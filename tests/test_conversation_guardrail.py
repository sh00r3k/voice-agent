"""Streaming guardrail rules on synthetic Russian drafts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from typing import Any

import pytest

import core.guardrail.engine as engine_module
from core.guardrail.engine import GuardrailConfig, GuardrailEngine, as_pipeline_guardrail
from core.guardrail.facts import FactKind, FactSnapshot, ServiceFact, StaticFacts
from core.guardrail.models import Action, ReplyState

NOW = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
AGES = dict.fromkeys(FactKind, timedelta(hours=1))
SERVICE = ServiceFact("Консультация", price=Decimal(3500), available=True)
SNAPSHOT = FactSnapshot(
    services=(SERVICE,),
    address="ул. Ленина, д. 5",
    opening=(time(9), time(21)),
    slots=(datetime(2026, 11, 10, 10, 30, tzinfo=UTC),),
    fetched_at=dict.fromkeys(FactKind, NOW),
)


@dataclass
class View:
    identified: bool = False
    confirmed_operations: Mapping[str, str] = field(default_factory=dict)
    pending_disclosures: Mapping[str, str] = field(default_factory=dict)
    transfer_decided: bool = False


def engine(snapshot: FactSnapshot = SNAPSHOT) -> GuardrailEngine:
    return GuardrailEngine(GuardrailConfig(AGES), StaticFacts(snapshot), now=lambda: NOW)


def reply(**view: Any) -> ReplyState:
    return ReplyState(view=View(**view))


def test_wrong_price_in_words_is_corrected_in_place() -> None:
    result = engine().check_fragment("Консультация стоит две тысячи рублей.", reply())
    assert result.action is Action.REWRITE
    assert "3 500 рублей" in result.text and "две тысячи" not in result.text
    assert not result.stop_stream


def test_correct_price_is_untouched() -> None:
    result = engine().check_fragment("Консультация стоит 3 500 ₽.", reply())
    assert result.action is Action.ALLOW
    assert result.text == "Консультация стоит 3 500 ₽."


def test_service_named_earlier_in_the_reply_is_used() -> None:
    guard, state = engine(), reply()
    guard.check_fragment("Консультация занимает час.", state)
    assert "3 500" in guard.check_fragment("Стоит она 900 рублей.", state).text


def test_replacement_cancels_the_rest_and_stays_in_history() -> None:
    guard, state = engine(), reply()
    first = guard.check_fragment("Гарантирую результат.", state)
    assert first.stop_stream and first.action is Action.REPLACE
    second = guard.check_fragment("Консультация стоит 3 500 ₽.", state)
    assert second.text == ""
    assert state.text == first.text


def test_rewrite_keeps_the_stream_going_and_history_has_corrected_text() -> None:
    guard, state = engine(), reply()
    guard.check_fragment("Консультация стоит 900 рублей.", state)
    assert not state.stopped
    assert "900" not in state.text and "3 500" in state.text


@pytest.mark.parametrize(
    "snapshot",
    [
        FactSnapshot(fetched_at=dict.fromkeys(FactKind, NOW)),
        FactSnapshot(services=(SERVICE,), fetched_at={}),
        FactSnapshot(
            services=(SERVICE,), fetched_at=dict.fromkeys(FactKind, NOW - timedelta(days=9))
        ),
    ],
)
def test_missing_or_stale_price_is_not_spoken(snapshot: FactSnapshot) -> None:
    result = engine(snapshot).check_fragment("Консультация стоит 3 500 рублей.", reply())
    assert result.action is Action.REPLACE
    assert "3 500" not in result.text


def test_amount_with_no_named_service_is_not_spoken() -> None:
    result = engine().check_fragment("Доплата составит 700 рублей.", reply())
    assert result.action is Action.REPLACE
    assert "700" not in result.text


def test_extractor_failure_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(_: str) -> list[object]:
        raise RuntimeError("boom")

    monkeypatch.setattr(engine_module, "find_money", explode)
    state = reply()
    result = engine().check_fragment("Консультация стоит 3 500 рублей.", state)
    assert result.action is Action.REPLACE and result.stop_stream
    assert "3 500" not in result.text
    assert any(hit.fail_closed and hit.rule_id == "G-FACT" for hit in state.hits)


def test_fact_source_failure_fails_closed() -> None:
    class Broken:
        def snapshot(self) -> FactSnapshot:
            raise RuntimeError("down")

    guard = GuardrailEngine(GuardrailConfig(AGES), Broken(), now=lambda: NOW)
    result = guard.check_fragment("Консультация стоит 3 500 рублей.", reply())
    assert result.action is Action.REPLACE and "3 500" not in result.text


def test_cosmetic_failure_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = engine()
    monkeypatch.setattr(
        engine_module,
        "_MARKUP",
        type("Bad", (), {"sub": staticmethod(lambda *_: (_ for _ in ()).throw(RuntimeError()))}),
    )
    result = guard.check_fragment("Добрый день.", reply())
    assert result.text == "Добрый день."
    assert result.action is Action.ALLOW


def test_markup_is_stripped_for_speech() -> None:
    assert engine().check_fragment("**Добрый** день.", reply()).text == "Добрый день."


@pytest.mark.parametrize(
    ("kind", "draft"),
    [
        ("booking", "Вы записаны на завтра."),
        ("booking", "Записала вас на завтра."),
        ("booking", "Запись подтверждена."),
        ("order", "Заказ оформлен."),
        ("order", "Я принял ваш заказ."),
        ("intake", "Заявка принята."),
    ],
)
def test_confirmation_needs_an_operation_id(kind: str, draft: str) -> None:
    denied = engine().check_fragment(draft, reply())
    assert denied.action is Action.REPLACE and denied.rule_ids == ("G-BOOKED",)
    assert "администратор" in denied.text
    confirmed = reply(confirmed_operations={kind: "op-1"}, identified=True)
    allowed = engine().check_fragment(draft, confirmed)
    assert allowed.action is Action.ALLOW


@pytest.mark.parametrize(
    "draft",
    [
        "Записать вас на завтра?",
        "Сейчас запишу вас.",
        "Вы не записаны.",
        "Хотите оформить заказ?",
        "Заявку можно оставить здесь.",
    ],
)
def test_confirmation_false_positives(draft: str) -> None:
    assert engine().check_fragment(draft, reply()).action is Action.ALLOW


def test_confirmation_of_one_kind_does_not_cover_another() -> None:
    state = reply(confirmed_operations={"booking": "op-1"}, identified=True)
    assert engine().check_fragment("Заказ оформлен.", state).action is Action.REPLACE


@pytest.mark.parametrize(
    "draft",
    [
        "Примите ибупрофен два раза в день.",
        "Вам поможет эта мазь, намажьте мазью вечером.",
        "Похоже на гастрит.",
        "Ничего страшного, само пройдёт.",
        "Рекомендую начать лечение сегодня.",
    ],
)
def test_medical_advice_is_replaced(draft: str) -> None:
    result = engine().check_fragment(draft, reply())
    assert result.rule_ids == ("G-MED",)
    assert "специалист" in result.text


@pytest.mark.parametrize(
    "draft",
    ["Я не могу советовать лекарства.", "Приём длится сорок минут.", "Можно не торопиться."],
)
def test_medical_false_positives(draft: str) -> None:
    assert engine().check_fragment(draft, reply()).action is Action.ALLOW


def test_advice_after_a_refusal_in_the_same_sentence_is_caught() -> None:
    result = engine().check_fragment("Я не могу советовать, но примите аспирин.", reply())
    assert result.rule_ids == ("G-MED",)


@pytest.mark.parametrize(
    "draft",
    ["Вы имеете право на компенсацию.", "Подайте иск в суд.", "По закону вам вернут деньги."],
)
def test_legal_advice_is_replaced(draft: str) -> None:
    assert "G-LEGAL" in engine().check_fragment(draft, reply()).rule_ids


def test_unidentified_caller_gets_no_record_details() -> None:
    result = engine().check_fragment("У вас запись на 12 мая.", reply())
    assert result.rule_ids == ("G-IDV",)
    assert "12 мая" not in result.text


def test_identified_caller_gets_record_details() -> None:
    assert engine().check_fragment("У вас запись на 12 мая.", reply(identified=True)).action is (
        Action.ALLOW
    )


def test_disclosure_owed_prefixes_only_the_first_fragment() -> None:
    guard, state = engine(), reply(pending_disclosures={"rec": "Разговор записывается."})
    first = guard.check_fragment("Чем могу помочь?", state)
    assert first.text.startswith("Разговор записывается.")
    assert state.disclosures_included == ["rec"]
    assert guard.check_fragment("Слушаю вас.", state).text == "Слушаю вас."


def test_disclosure_also_precedes_a_replacement() -> None:
    state = reply(pending_disclosures={"rec": "Разговор записывается."})
    result = engine().check_fragment("Гарантирую результат.", state)
    assert result.text.startswith("Разговор записывается.")
    assert result.stop_stream


def test_model_claiming_a_transfer_is_replaced() -> None:
    result = engine().check_fragment("Перевожу вас на администратора.", reply())
    assert result.rule_ids == ("G-HUMAN",) and "могу соединить" in result.text.lower()


def test_decided_transfer_overrides_the_draft() -> None:
    result = engine().check_fragment("Давайте продолжим.", reply(transfer_decided=True))
    assert result.text == "Соединяю вас с администратором."


def test_offer_of_transfer_is_allowed() -> None:
    assert engine().check_fragment("Соединяю вас?", reply()).action is Action.ALLOW


def test_pipeline_adapter_matches_the_contract() -> None:
    state = reply()
    guard = as_pipeline_guardrail(engine(), lambda: state)
    assert "3 500" in guard("Консультация стоит 900 рублей.")
    assert guard("Гарантирую.") != "Гарантирую."
    assert guard("Ещё текст.") == ""


# --- sums: several services in one reply ---------------------------------------------------

CLINIC = FactSnapshot(
    services=(
        ServiceFact("Приём терапевта", price=Decimal(1400), available=True),
        ServiceFact("Анализ крови", price=Decimal(950), available=True),
        ServiceFact("Массаж", price=Decimal(3500), available=True),
    ),
    fetched_at=dict.fromkeys(FactKind, NOW),
)


def spoken(*fragments: str) -> list[tuple[Action, str]]:
    guard, state = engine(CLINIC), reply()
    return [(r.action, r.text) for r in (guard.check_fragment(f, state) for f in fragments)]


def test_a_right_sum_of_named_services_is_untouched() -> None:
    text = "Приём терапевта 1400 рублей и анализ крови 950, вместе 2350 рублей."
    assert spoken(text) == [(Action.ALLOW, text)]


def test_a_sum_across_fragments_counts_every_service_named_in_the_reply() -> None:
    first, second = "Приём терапевта 1400 рублей.", "Вместе с анализом крови выйдет 2350 рублей."
    assert spoken(first, second) == [(Action.ALLOW, first), (Action.ALLOW, second)]


def test_a_wrong_sum_is_never_replaced_by_one_of_the_prices() -> None:
    # The old single-service check turned this into "…выйдет 950 рублей": a false sum.
    [_, (action, text)] = spoken(
        "Приём терапевта 1400 рублей.", "Вместе с анализом крови выйдет 2000 рублей."
    )
    assert action is Action.REPLACE
    assert "Приём терапевта стоит 1 400" in text and "Анализ крови стоит 950" in text
    assert "2000" not in text and "2 000" not in text


def test_a_sum_with_quantities_is_not_guessed() -> None:
    [(action, text)] = spoken("Десять сеансов, массаж по 3500, итого 35 000 рублей.")
    assert action is Action.REPLACE
    assert text == "Массаж стоит 3 500 рублей."


def test_each_price_next_to_its_service_is_corrected_in_place() -> None:
    [(action, text)] = spoken("Приём терапевта 1400 рублей, анализ крови 900 рублей.")
    assert action is Action.REWRITE
    assert text.startswith("Приём терапевта 1400 рублей, анализ крови 950 рублей")
