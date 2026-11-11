"""Deterministic synthetic Russian phrases for the stack spike. Contains no real data.

Run: python -m spikes.stack.phrases OUT.jsonl
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

UNITS = ["ноль", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
TEENS = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать", "пятнадцать",
    "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят",
        "восемьдесят", "девяносто"]
HUNDREDS = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот",
            "восемьсот", "девятьсот"]
NUMBER_WORDS = frozenset(UNITS + TEENS + TENS[2:] + HUNDREDS[1:])

MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
          "сентября", "октября", "ноября", "декабря"]
DAYS = ["первого", "второго", "пятого", "десятого", "двенадцатого", "двадцатого", "тридцатого"]
FIRST = ["Анна", "Мария", "Ольга", "Сергей", "Андрей", "Дмитрий", "Татьяна", "Павел"]
LAST = ["Смирнова", "Кузнецова", "Попова", "Соколов", "Лебедев", "Новиков", "Морозова", "Волков"]
STREETS = ["Ленина", "Гагарина", "Садовая", "Мира", "Советская", "Лесная", "Школьная", "Победы"]
CATEGORIES = ("numbers", "dates", "names", "addresses")


@dataclass(frozen=True)
class Phrase:
    id: str
    category: str
    text: str


def number_words(value: int) -> str:
    """Spell 0..999 in masculine nominative."""
    if value == 0:
        return UNITS[0]
    words = [HUNDREDS[value // 100]]
    rest = value % 100
    if 10 <= rest < 20:
        words.append(TEENS[rest - 10])
    else:
        words.append(TENS[rest // 10])
        words.append(UNITS[rest % 10] if rest % 10 else "")
    return " ".join(word for word in words if word)


def _phone(rng: random.Random) -> str:
    groups = [rng.randint(100, 999), rng.randint(100, 999)]
    groups += [rng.randint(10, 99), rng.randint(10, 99)]
    return "мой номер восемь " + " ".join(number_words(group) for group in groups)


def _date(rng: random.Random) -> str:
    return f"запишите меня на {rng.choice(DAYS)} {rng.choice(MONTHS)}"


def _name(rng: random.Random) -> str:
    return f"меня зовут {rng.choice(FIRST)} {rng.choice(LAST)}"


def _address(rng: random.Random) -> str:
    house = number_words(rng.randint(1, 199))
    flat = number_words(rng.randint(1, 299))
    return f"адрес улица {rng.choice(STREETS)} дом {house} квартира {flat}"


_BUILDERS = {"numbers": _phone, "dates": _date, "names": _name, "addresses": _address}


def generate(per_category: int = 50, seed: int = 20261109) -> list[Phrase]:
    rng = random.Random(seed)
    return [
        Phrase(f"{category}-{index:03d}", category, _BUILDERS[category](rng))
        for category in CATEGORIES
        for index in range(per_category)
    ]


def main() -> None:
    lines = [json.dumps(asdict(phrase), ensure_ascii=False) for phrase in generate()]
    Path(sys.argv[1]).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
