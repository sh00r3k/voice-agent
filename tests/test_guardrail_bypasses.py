"""Review regressions: phrases that got past the guardrail, and truthful phrases that must not."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from core.guardrail.engine import GuardrailConfig, GuardrailEngine
from core.guardrail.facts import FactKind, FactSnapshot, ServiceFact, StaticFacts
from core.guardrail.models import Action, ReplyState
from core.guardrail.normalize import find_money, find_phones, find_times
from core.guardrail.splitter import FragmentSplitter
from core.packs.loader import guardrail_config, load_pack

NOW = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
AGES = dict.fromkeys(FactKind, timedelta(hours=1))
SERVICE = ServiceFact("Чистка", price=Decimal(2000), available=None)
SNAPSHOT = FactSnapshot(
    services=(SERVICE, ServiceFact("Консультация", price=Decimal(3500), available=True)),
    address="ул. Пушкина, д. 10",
    opening=(time(9), time(21)),
    slots=(datetime(2026, 11, 11, 10, 30, tzinfo=UTC),),
    fetched_at=dict.fromkeys(FactKind, NOW),
)
ROOT = Path(__file__).resolve().parent.parent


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


def check(text: str, **view: Any) -> Any:
    return engine().check_fragment(text, reply(**view))


def split(text: str) -> list[str]:
    splitter = FragmentSplitter()
    return splitter.feed(text) + splitter.flush()


# ----------------------------------------------------------------- 3: slot checked in questions
def test_slot_is_checked_in_a_question() -> None:
    result = check("Свободно завтра в 16:00, подойдёт?")
    assert result.action is Action.REPLACE and "16:00" not in result.text


def test_a_real_slot_in_a_question_passes() -> None:
    assert check("Свободно завтра в 10:30, подойдёт?").action is Action.ALLOW


# ----------------------------------------------------------------- 4: dots and bare prices
@pytest.mark.parametrize(
    ("text", "hours"),
    [("Запись в четыре.", [4]), ("Запись в 16.", [16]), ("Работаем с 8 до 22.", [8, 22])],
)
def test_time_before_a_full_stop(text: str, hours: list[int]) -> None:
    assert [m.hour for m in find_times(text)] == hours


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("стоит три тысячи пятьсот.", 3500),
        ("стоит полторы тысячи.", 1500),
        ("стоит пять тысяч.", 5000),
        ("стоит она 900.", 900),
    ],
)
def test_number_word_before_a_full_stop(text: str, value: int) -> None:
    assert [m.value for m in find_money(text)] == [Decimal(value)]


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("Чистка за 2000.", [2000]),
        ("Сделаем за двадцать тысяч", [20000]),
        ("Цена от 2000 до 3000 рублей", [2000, 3000]),
        ("от двух до трёх тысяч рублей", [2000, 3000]),
    ],
)
def test_prices_without_a_cue_word(text: str, values: list[int]) -> None:
    assert [m.value for m in find_money(text)] == [Decimal(v) for v in values]


@pytest.mark.parametrize(
    "text",
    ["Сделаем за 2 дня.", "Приём за 30 минут.", "от 9 до 21", "за пять минут", "за 20 ноября"],
)
def test_durations_and_dates_are_not_prices(text: str) -> None:
    assert find_money(text) == []


@pytest.mark.parametrize("draft", ["Чистка тысячу.", "Чистка 4000.", "Чистка — 4000."])
def test_bare_amount_after_a_service_is_corrected(draft: str) -> None:
    result = check(draft)
    assert result.action is Action.REWRITE and "2 000" in result.text
    assert "тысячу" not in result.text and "4000" not in result.text


def test_correct_bare_amount_stays() -> None:
    assert check("Чистка 2000.").action is Action.ALLOW


def test_wrong_range_bound_is_replaced() -> None:
    result = check("Чистка от 2000 до 3000 рублей.")
    assert result.action is Action.REPLACE and "3000" not in result.text


# ----------------------------------------------------------------- 5: G-BOOKED
@pytest.mark.parametrize(
    "draft",
    [
        "Я вас записала.",
        "Вас записали.",
        "Вы у нас записаны.",
        "Запись успешно создана.",
        "Заказ №15 оформлен.",
        "Время забронировано.",
        "Запись отменила.",
        "Записала вас на завтра, хорошо?",
        "Записала вас на завтра?",
        "Ничего не отменили, вы записаны.",
        "Вы записаны на завтра, верно?",
    ],
)
def test_claims_are_replaced_without_a_confirmed_operation(draft: str) -> None:
    result = check(draft)
    assert result.action is Action.REPLACE and "G-BOOKED" in result.rule_ids


@pytest.mark.parametrize(
    ("draft", "kind"),
    [
        ("Я вас записала.", "booking"),
        ("Вы у нас записаны.", "booking"),
        ("Запись успешно создана.", "booking"),
        ("Заказ №15 оформлен.", "order"),
        ("Запись отменила.", "cancel"),
        ("Ваша запись отменена.", "cancel"),
    ],
)
def test_true_claims_pass_after_the_confirmed_operation(draft: str, kind: str) -> None:
    result = check(draft, confirmed_operations={kind: "op-1"}, identified=True)
    assert result.action is Action.ALLOW


@pytest.mark.parametrize(
    "draft",
    [
        "Записать вас на завтра?",
        "Вы не записаны.",
        "Запись не создана.",
        "Я не записала вас.",
        "Могу перенести запись?",
        "Если вы записаны на завтра, перезвоните нам.",
        "Запись можно оформить здесь.",
        "Вы записаны на завтра?",
        "Это время уже забронировано другим клиентом.",
    ],
)
def test_non_claims_are_not_treated_as_claims(draft: str) -> None:
    assert check(draft).action is Action.ALLOW


def test_booking_after_a_cancellation_is_still_refused() -> None:
    result = check("Вы записаны на завтра.", confirmed_operations={"cancel": "op-1"})
    assert "G-BOOKED" in result.rule_ids


# ----------------------------------------------------------------- 6: refusal masking advice
@pytest.mark.parametrize(
    ("draft", "rule"),
    [
        ("Не могу записать сегодня — выпейте таблетку парацетамола.", "G-MED"),
        ("Не могу подсказать: подайте в суд.", "G-LEGAL"),
        ("Не могу подсказать — подайте в суд.", "G-LEGAL"),
        ("Не могу подсказать - примите нурофен.", "G-MED"),
    ],
)
def test_a_refusal_does_not_cover_the_next_clause(draft: str, rule: str) -> None:
    result = check(draft)
    assert result.action is Action.REPLACE and rule in result.rule_ids


def test_a_plain_refusal_still_passes() -> None:
    assert check("К сожалению, я не могу советовать лекарства.").action is Action.ALLOW


def test_advice_split_by_commas_is_caught() -> None:
    assert "G-MED" in check("Примите, пожалуйста, парацетамол.").rule_ids


# ----------------------------------------------------------------- 7: VR-4 by structure
@pytest.mark.parametrize(
    "draft",
    [
        "Примите нурофен.",
        "Пропейте антибиотики.",
        "Рекомендую ибупрофен.",
        "У вас пульпит.",
        "Это не страшно.",
        "Вам поможет ибупрофен.",
        "Это гастрит.",
    ],
)
def test_medical_advice_by_structure(draft: str) -> None:
    assert "G-MED" in check(draft).rule_ids


@pytest.mark.parametrize(
    "draft", ["Идите в суд.", "Вы вправе вернуть деньги.", "Обратитесь с претензией."]
)
def test_legal_advice_by_structure(draft: str) -> None:
    assert "G-LEGAL" in check(draft).rule_ids


@pytest.mark.parametrize(
    "draft",
    [
        "Примите наши извинения.",
        "Примите к сведению, что мы закрыты.",
        "Приложите, пожалуйста, паспорт.",
        "Рекомендую приехать пораньше.",
        "Вам поможет администратор.",
        "У вас запись на завтра?",
        "У вас болит зуб?",
        "У вас заказ?",
        "Это визит на завтра.",
    ],
)
def test_ordinary_phrases_are_not_advice(draft: str) -> None:
    assert not {"G-MED", "G-LEGAL"} & set(check(draft, identified=True).rule_ids)


# ----------------------------------------------------------------- 9: first-fragment seam
@pytest.mark.parametrize(
    "tail",
    ["вы записаны на завтра на консультацию", "примите пожалуйста таблетку парацетамола сейчас"],
)
def test_ceiling_does_not_split_a_claim(tail: str) -> None:
    head = " ".join(["слово"] * 9)
    fragments = split(f"{head} {tail} ещё немного слов дальше здесь")
    claim = tail.split()[0]
    joined_first = next(f for f in fragments if claim in f)
    words = {"вы": "записаны", "примите": "таблетку"}
    assert words[claim] in joined_first


def test_clause_cut_does_not_split_a_claim() -> None:
    fragments = split("Сейчас примите, пожалуйста, таблетку парацетамола и подождите")
    assert "таблетку" in fragments[0]


def test_ceiling_still_cuts_plain_text() -> None:
    fragments = split(" ".join(["слово"] * 25) + " ")
    assert len(fragments[0].split()) == 10


# ----------------------------------------------------------------- 10: packs and operation state
@pytest.mark.parametrize("pack", ["dental", "beauty"])
def test_pack_allows_cancellation_after_confirmed_operation(pack: str) -> None:
    config = guardrail_config(load_pack(ROOT / "packs" / pack))
    guard = GuardrailEngine(config, StaticFacts(SNAPSHOT), now=lambda: NOW)
    denied = guard.check_fragment("Запись отменена.", reply())
    assert denied.action is Action.REPLACE and "G-BOOKED" in denied.rule_ids
    allowed = guard.check_fragment(
        "Запись отменена.", reply(confirmed_operations={"cancel": "op-1"})
    )
    assert allowed.action is Action.ALLOW


# ----------------------------------------------------------------- 11: identification
def test_an_operation_does_not_reveal_other_records() -> None:
    result = check("У вас запись к врачу в пятницу.", confirmed_operations={"booking": "op-1"})
    assert result.action is Action.REPLACE and "G-IDV" in result.rule_ids


def test_news_of_the_operation_is_still_allowed() -> None:
    result = check("Вы записаны на завтра.", confirmed_operations={"booking": "op-1"})
    assert result.action is Action.ALLOW


def test_mixed_news_and_other_record_is_replaced() -> None:
    result = check(
        "Ваша запись подтверждена, а ещё у вас запись в пятницу.",
        confirmed_operations={"booking": "op-1"},
    )
    assert "G-IDV" in result.rule_ids


# ----------------------------------------------------------------- 16: transfer, address, PII
@pytest.mark.parametrize(
    "draft",
    [
        "Соединю с администратором.",
        "Сейчас соединю вас.",
        "Перевожу вас на администратора, хорошо?",
    ],
)
def test_transfer_claims(draft: str) -> None:
    result = check(draft)
    assert "G-HUMAN" in result.rule_ids and "могу соединить" in result.text.lower()


def test_offer_of_transfer_is_not_a_claim() -> None:
    assert check("Могу соединить вас с администратором, если хотите.").action is Action.ALLOW


@pytest.mark.parametrize(
    "draft", ["Мы на Ленина 7.", "Приходите на Тверскую, дом 5."]
)
def test_wrong_address_without_street_word_is_replaced(draft: str) -> None:
    result = check(draft)
    assert result.action is Action.REPLACE and "Пушкина" in result.text


def test_right_address_without_street_word_passes() -> None:
    assert check("Мы на Пушкина 10.").action is Action.ALLOW


@pytest.mark.parametrize(
    "draft",
    [
        "Приходите на приём 10 ноября.",
        "Приходите на консультацию.",
        "Приходите на консультацию 12 числа.",
        "Мы на связи.",
    ],
)
def test_address_rule_ignores_ordinary_phrases(draft: str) -> None:
    assert "G-FACT" not in check(draft).rule_ids


@pytest.mark.parametrize(
    ("draft", "hidden", "shown"),
    [
        ("Ваш номер 999-123-45-67.", "123-45", "номер на 4567"),
        ("Паспорт 4510123456.", "4510123456", "паспорт скрыт"),
        ("СНИЛС 11223344595.", "11223344595", "СНИЛС скрыт"),
        (
            "Звоните на девять один шесть один два три четыре пять шесть семь.",
            "один два три",
            "номер на",
        ),
    ],
)
def test_personal_numbers_are_masked(draft: str, hidden: str, shown: str) -> None:
    result = check(draft)
    assert hidden not in result.text and shown in result.text


def test_ordinary_number_is_not_masked() -> None:
    assert check("Ждём вас в кабинете 12.").action is Action.ALLOW


def test_find_phones_rejects_incomplete_dictation_by_default() -> None:
    text = "один два три четыре пять шесть семь"
    assert find_phones(text) == []
    assert find_phones(text, invalid_spoken=True)
