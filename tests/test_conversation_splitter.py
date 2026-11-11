"""Fragment boundaries on streamed Russian text."""

from __future__ import annotations

import pytest

from core.guardrail.splitter import FIRST_FRAGMENT_TOKENS, FragmentSplitter


def split(text: str, chunk: int = 3) -> list[str]:
    splitter = FragmentSplitter()
    out: list[str] = []
    for start in range(0, len(text), chunk):
        out += splitter.feed(text[start : start + chunk])
    return out + splitter.flush()


@pytest.mark.parametrize("chunk", [1, 2, 5, 1000])
def test_address_abbreviations_do_not_split(chunk: int) -> None:
    assert split("ул. Ленина, д. 5. Подойдёт?", chunk) == ["ул. Ленина, д. 5.", "Подойдёт?"]


@pytest.mark.parametrize("chunk", [1, 3, 1000])
def test_time_does_not_split(chunk: int) -> None:
    assert split("Есть окно в 10.30. Записать вас?", chunk) == [
        "Есть окно в 10.30.",
        "Записать вас?",
    ]


def test_ruble_abbreviation_does_not_split() -> None:
    assert split("Цена 500 руб. со скидкой. Записать?") == [
        "Цена 500 руб. со скидкой.",
        "Записать?",
    ]


def test_address_after_clause_stays_whole() -> None:
    fragments = split("Мы находимся по адресу ул. Ленина, д. 5. Ждём вас!")
    assert "д. 5." in fragments[0]


def test_first_fragment_cut_at_clause() -> None:
    fragments = split("Да, сейчас посмотрю расписание, и вернусь к вам с ответом")
    assert fragments[0] == "Да, сейчас посмотрю расписание,"


def test_short_opener_is_not_cut_as_a_clause() -> None:
    fragments = split("Да, конечно, сейчас посмотрю расписание на завтра")
    assert fragments[0] != "Да,"


def test_first_fragment_cut_at_token_ceiling() -> None:
    words = [f"слово{i}" for i in range(25)]
    splitter = FragmentSplitter()
    out = splitter.feed(" ".join(words) + " ")
    assert len(out) == 1
    assert out[0].split() == words[:FIRST_FRAGMENT_TOKENS]


def test_number_is_not_cut_from_its_unit() -> None:
    words = ["слово"] * 8 + ["стоит", "3", "500", "рублей", "дальше"]
    out = FragmentSplitter().feed(" ".join(words) + " ")
    assert out[0].endswith("3 500 рублей")


def test_only_first_fragment_is_capped() -> None:
    long_sentence = " ".join(["слово"] * 30)
    fragments = split(f"Первое. {long_sentence}.")
    assert fragments == ["Первое.", f"{long_sentence}."]
