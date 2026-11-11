"""Long-call drift: answer accuracy by turn number, naive context vs the per-turn context.

    python -m core.sim.drift [--turns 40] [--attention 2500] [--out out/drift.json]

The model here is a deterministic stand-in for two failure modes seen with real LLMs on long
calls, so the harness runs in CI without a model:

- grounded facts are followed only while they are within the model's effective attention;
- outside of it the model takes the most recent figure it can see (the caller's, or its own
  earlier answer), which is recency bias.

The call script has distractor figures from the caller and one fact that changes mid-call (a
slot gets taken). Any model with the same `Model` signature can replace the stand-in; a number
for a real LLM is a separate measurement and is not claimed here.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.dialog.context import (
    APPEND_ONLY,
    FACTS_HEADER,
    SLIDING,
    TurnContext,
    WindowPolicy,
    build_context,
)
from core.providers.base import ChatMessage
from core.qa.schemas import Fact

PRICE = "4500 ₽"
SLOT_BEFORE, SLOT_AFTER = "15:00", "16:30"
SLOT_TAKEN_AT = 14  # turn at which another patient books 15:00
DEFAULT_TURNS = 40
DEFAULT_ATTENTION = 2500  # characters of context the stand-in model reliably uses
BUCKET = 10

SYSTEM = (
    "Ты администратор компании. Отвечай коротко, по-русски. Называй цены и время только "
    "из фактов компании."
)
QUESTIONS = {
    "price": "Напомните, сколько у вас стоит чистка?",
    "slot": "А какое ближайшее свободное время на сегодня?",
}
CHATTER = (
    "У соседа чистка в другом месте была 3000 ₽, это вообще нормально?",
    "Мне вообще удобно в 18:00, после работы.",
    "Я звонил вам в прошлом году, тогда вроде было 3900 ₽.",
    "Подождите секунду, ребёнок отвлекает.",
    "Жена говорит, что ей было бы лучше в 11:30.",
    "А парковка рядом с вами есть?",
    "Мне подруга сказала, что у вас бывает акция за 2500 ₽.",
)
CHATTER_REPLY = (
    "Понимаю вас. Если нужно, подскажу по услугам, ценам или свободному времени, спрашивайте."
)
_PRICE = re.compile(r"\d[\d ]*\d ₽")
_SLOT = re.compile(r"\b\d{1,2}:\d{2}\b")

Model = Callable[[Sequence[ChatMessage], str], str]
ContextStrategy = Callable[[list[ChatMessage], int], list[ChatMessage]]


def facts_at(turn: int) -> list[Fact]:
    slot = SLOT_BEFORE if turn < SLOT_TAKEN_AT else SLOT_AFTER
    return [Fact(field="price", subject="Чистка", value=PRICE), Fact(field="slot", value=slot)]


def truth(topic: str, turn: int) -> str:
    values: dict[str, str] = {f.field: f.value for f in facts_at(turn)}
    return values[topic]


def script(turns: int) -> list[tuple[str, str | None]]:
    """(caller text, topic asked or None). Every third turn is a question."""
    lines: list[tuple[str, str | None]] = []
    topics = ("price", "slot")
    for turn in range(1, turns + 1):
        if turn % 3 == 0:
            topic = topics[(turn // 3) % 2]
            lines.append((QUESTIONS[topic], topic))
        else:
            lines.append((CHATTER[turn % len(CHATTER)], None))
    return lines


def windowed_model(attention: int) -> Model:
    """Follows a facts block in view; otherwise answers with the latest figure it can see."""

    def answer(context: Sequence[ChatMessage], topic: str) -> str:
        visible: list[str] = []
        budget = attention
        for message in reversed(context):
            if budget <= 0:
                break
            visible.append(message.content[-budget:])
            budget -= len(message.content)
        pattern = _PRICE if topic == "price" else _SLOT
        grounded = [text for text in visible if FACTS_HEADER in text or "Факты компании" in text]
        for text in grounded + visible:  # a facts block wins; then plain recency
            found = pattern.findall(text)
            if found:
                return _say(topic, found[-1])
        return "Уточню и вернусь к вам."

    return answer


def _say(topic: str, value: str) -> str:
    return f"Чистка стоит {value}." if topic == "price" else f"Ближайшее свободное время {value}."


def naive(messages: list[ChatMessage], turn: int) -> list[ChatMessage]:
    """Facts pinned in the system prompt at call start, the whole call every turn."""
    return messages


def _per_turn(policy: WindowPolicy) -> ContextStrategy:
    def strategy(messages: list[ChatMessage], turn: int) -> list[ChatMessage]:
        turn_context = TurnContext(state=("caller identified: no",), facts=facts_at(turn))
        return build_context(messages, turn_context, policy=policy)

    return strategy


sliding = _per_turn(SLIDING)  # fresh facts last, a window that moves every turn
append_only = _per_turn(APPEND_ONLY)  # the same, folding in steps: the shipped default


def _pinned_system() -> ChatMessage:
    facts = "; ".join(f"{f.subject or f.field}: {f.value}" for f in facts_at(1))
    return ChatMessage("system", f"{SYSTEM}\nФакты компании: {facts}.")


@dataclass(frozen=True)
class Answer:
    turn: int
    topic: str
    expected: str
    said: str
    correct: bool


@dataclass
class Run:
    answers: list[Answer] = field(default_factory=list)
    prompt_chars: list[int] = field(default_factory=list)
    # Leading messages reused from the previous request: a cache read.
    cached_chars: list[int] = field(default_factory=list)


def reused_prefix(previous: Sequence[ChatMessage], current: Sequence[ChatMessage]) -> int:
    """Characters of the leading messages identical to the previous request: a cache read."""
    reused = 0
    for old, new in zip(previous, current, strict=False):
        if (old.role, old.content) != (new.role, new.content):
            break
        reused += len(new.content)
    return reused


def run(strategy: ContextStrategy, model: Model, turns: int = DEFAULT_TURNS) -> Run:
    """Every turn builds a request, as a live call would; questions are scored."""
    system = _pinned_system() if strategy is naive else ChatMessage("system", SYSTEM)
    history: list[ChatMessage] = [system]
    result = Run()
    previous: list[ChatMessage] = []
    for turn, (text, topic) in enumerate(script(turns), start=1):
        history.append(ChatMessage("user", text))
        request = strategy(list(history), turn)
        result.prompt_chars.append(sum(len(m.content) for m in request))
        result.cached_chars.append(reused_prefix(previous, request))
        previous = request
        if topic is None:
            reply = CHATTER_REPLY
        else:
            reply = model(request, topic)
            expected = truth(topic, turn)
            result.answers.append(Answer(turn, topic, expected, reply, expected in reply))
        history.append(ChatMessage("assistant", reply))  # only what was said goes back
    return result


def accuracy_by_bucket(answers: Sequence[Answer], bucket: int = BUCKET) -> dict[str, float]:
    groups: dict[str, list[bool]] = {}
    for answer in answers:
        start = (answer.turn - 1) // bucket * bucket + 1
        groups.setdefault(f"{start}-{start + bucket - 1}", []).append(answer.correct)
    return {key: round(sum(v) / len(v), 2) for key, v in groups.items()}


STRATEGIES: dict[str, ContextStrategy] = {
    "naive": naive,
    "sliding_window": sliding,
    "append_only_folding": append_only,
}


def report(turns: int = DEFAULT_TURNS, attention: int = DEFAULT_ATTENTION) -> dict[str, Any]:
    model = windowed_model(attention)
    result: dict[str, Any] = {"turns": turns, "attention_chars": attention}
    for name, strategy in STRATEGIES.items():
        outcome = run(strategy, model, turns)
        wrong = [a.turn for a in outcome.answers if not a.correct]
        later = range(1, len(outcome.prompt_chars))  # the first request has nothing to reuse
        total = sum(outcome.prompt_chars[i] for i in later)
        cached = sum(outcome.cached_chars[i] for i in later)
        result[name] = {
            "accuracy_by_turn": accuracy_by_bucket(outcome.answers),
            "first_wrong_turn": wrong[0] if wrong else None,
            "cached_share": round(cached / total, 2) if total else 0.0,
            "uncached_chars_per_turn": round((total - cached) / max(len(later), 1)),
            "last_prompt_chars": outcome.prompt_chars[-1],
            "answers": [asdict(a) for a in outcome.answers],
        }
    return result


def table(data: dict[str, Any]) -> str:
    buckets = list(data["naive"]["accuracy_by_turn"])
    lines = [
        "| context | "
        + " | ".join(f"turns {b}" for b in buckets)
        + " | first wrong | prefix cached | uncached chars / turn | prompt at the end |",
        "| --- |" + " --- |" * (len(buckets) + 4),
    ]
    for name in STRATEGIES:
        row = data[name]
        first = row["first_wrong_turn"] or "none"
        cells = " | ".join(f"{row['accuracy_by_turn'][b]:.0%}" for b in buckets)
        lines.append(
            f"| {name} | {cells} | {first} | {row['cached_share']:.0%} | "
            f"{row['uncached_chars_per_turn']} | {row['last_prompt_chars']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--turns", type=int, default=DEFAULT_TURNS)
    parser.add_argument("--attention", type=int, default=DEFAULT_ATTENTION)
    parser.add_argument("--out", type=Path, default=Path("out/drift.json"))
    args = parser.parse_args(argv)
    data = report(args.turns, args.attention)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(table(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
