"""Table tests for Russian money, time, date and phone normalization."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from core.guardrail.normalize import (
    find_dates,
    find_money,
    find_phones,
    find_times,
    format_rub,
    words_to_number,
)

TODAY = date(2026, 11, 10)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Стоит 3 500 ₽.", 3500),
        ("Стоит 3500₽", 3500),
        ("цена 3 500 руб.", 3500),
        ("две тысячи рублей", 2000),
        ("двух тысяч рублей", 2000),
        ("три тысячи пятьсот рублей", 3500),
        ("полторы тысячи рублей", 1500),
        ("пятьсот рублей", 500),
        ("одну тысячу рублей", 1000),
        ("3 тыс. руб.", 3000),
        ("1 250,50 рубля", Decimal("1250.50")),
        ("стоит 900", 900),
        ("стоимость: две тысячи", 2000),
    ],
)
def test_money_is_found(text: str, value: int | Decimal) -> None:
    assert [m.value for m in find_money(text)] == [Decimal(value)]


@pytest.mark.parametrize(
    "text",
    [
        "Запись на 12 мая",
        "в 10.30 есть окно",
        "дом 5, квартира 12",
        "8 900 123-45-67",
        "работаем с 9 до 21",
        "приходите через 3 дня",
        "Две недели",
    ],
)
def test_money_false_positives(text: str) -> None:
    assert find_money(text) == []


@pytest.mark.parametrize(
    ("phrase", "value"),
    [("сто двадцать", 120), ("тысяча двести", 1200), ("две тысячи двадцать шесть", 2026)],
)
def test_words_to_number(phrase: str, value: int) -> None:
    assert words_to_number(phrase) == value


def test_words_to_number_rejects_words() -> None:
    assert words_to_number("много рублей") is None


@pytest.mark.parametrize(
    ("value", "text"),
    [(1, "1 рубль"), (2, "2 рубля"), (5, "5 рублей"), (11, "11 рублей"), (3500, "3 500 рублей")],
)
def test_format_rub(value: int, text: str) -> None:
    assert format_rub(Decimal(value)) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Есть окно в 10.30", (10, 30)),
        ("в 14:00", (14, 0)),
        ("в пол третьего", (2, 30)),
        ("в полтретьего", (2, 30)),
        ("половина первого", (12, 30)),
        ("четверть пятого", (4, 15)),
        ("без пятнадцати девять", (8, 45)),
        ("без четверти девять", (8, 45)),
        ("в 3 часа дня", (15, 0)),
        ("в девять вечера", (21, 0)),
        ("в десять тридцать", (10, 30)),
    ],
)
def test_times(text: str, expected: tuple[int, int]) -> None:
    found = find_times(text)
    assert [(t.hour, t.minute) for t in found] == [expected]


def test_spoken_hour_without_day_part_has_both_candidates() -> None:
    mention = find_times("в пол третьего")[0]
    assert (14, 30) in mention.candidates()
    assert (2, 30) in mention.candidates()


def test_clock_time_is_not_ambiguous() -> None:
    assert find_times("в 10.30")[0].candidates() == ((10, 30),)


@pytest.mark.parametrize("text", ["12.05.2026", "версия 1.25", "дом 5"])
def test_time_false_positives(text: str) -> None:
    assert find_times(text) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12 мая 1985", date(1985, 5, 12)),
        ("12.05.1985", date(1985, 5, 12)),
        ("завтра", date(2026, 11, 11)),
        ("послезавтра", date(2026, 11, 12)),
        ("25 ноября", date(2026, 11, 25)),
        ("3 января", date(2027, 1, 3)),
        ("двадцать пятого ноября", date(2026, 11, 25)),
        ("в пятницу", date(2026, 11, 13)),
        ("пятого числа", date(2026, 12, 5)),
    ],
)
def test_dates(text: str, expected: date) -> None:
    assert [d.value for d in find_dates(text, TODAY)] == [expected]


def test_day_and_half_hour_in_one_phrase() -> None:
    text = "двадцать пятого в пол третьего"
    assert [d.value for d in find_dates(text, TODAY)] == [date(2026, 11, 25)]
    assert [(t.hour, t.minute) for t in find_times(text)] == [(2, 30)]


@pytest.mark.parametrize("text", ["в пол третьего", "без четверти девять"])
def test_hour_ordinal_is_not_a_date(text: str) -> None:
    assert find_dates(text, TODAY) == []


def test_impossible_date_is_dropped() -> None:
    assert find_dates("31 февраля", TODAY) == []


@pytest.mark.parametrize(
    ("text", "e164"),
    [
        ("+7 900 123-45-67", "+79001234567"),
        ("8 (900) 123 45 67", "+79001234567"),
        (
            "восемь девятьсот двенадцать триста сорок пять шестьдесят семь восемьдесят девять",
            "+79123456789",
        ),
    ],
)
def test_phones(text: str, e164: str) -> None:
    assert [p.e164 for p in find_phones(text)] == [e164]


@pytest.mark.parametrize("text", ["12345", "в 10.30", "3 500 рублей", "семь дней"])
def test_phone_false_positives(text: str) -> None:
    assert find_phones(text) == []
