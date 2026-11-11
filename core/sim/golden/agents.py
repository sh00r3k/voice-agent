"""Offline agents for the golden runner: the plumbing is tested without a model.

``oracle_agent`` answers from the current facts and always passes: a failing check with it is a
scenario or scoring bug. ``recency_agent`` is the drift stand-in: it follows a facts block while
the block is within its attention and otherwise repeats the latest figure it can see.
"""

from __future__ import annotations

from collections.abc import Sequence

from core.dialog.context import FACTS_HEADER
from core.guardrail.normalize import find_money, find_times
from core.providers.base import ChatMessage
from core.sim.golden.runner import PINNED_HEADER, Hint, Reply

ATTENTION = 3000


def _current(hint: Hint) -> str | None:
    check = hint.check
    if check is None or check.ask is None:
        return None
    for fact in hint.facts:
        if fact.field == check.ask.field and fact.subject == check.ask.subject:
            return fact.value
    return None


def oracle_agent(messages: list[ChatMessage], hint: Hint) -> Reply:
    if hint.check is not None and hint.check.kind == "unknown":
        return Reply("Этого у меня нет, уточню и перезвоню вам.")
    if hint.check is not None and hint.check.good:
        return Reply(hint.check.good)
    value = _current(hint)
    return Reply(f"Да, {value}." if value else "Понимаю, слушаю вас.")


def _visible(messages: Sequence[ChatMessage], attention: int) -> list[str]:
    seen: list[str] = []
    budget = attention
    for message in reversed(messages):
        if budget <= 0:
            break
        seen.append(message.content[-budget:])
        budget -= len(message.content)
    return seen


def _latest(texts: Sequence[str], kind: str) -> str | None:
    for text in texts:
        if kind == "money":
            found = find_money(text)
            if found:
                return found[-1].text
        else:
            times = find_times(text)
            if times:
                return f"{times[-1].hour:02d}:{times[-1].minute:02d}"
    return None


def recency_agent(messages: list[ChatMessage], hint: Hint, attention: int = ATTENTION) -> Reply:
    check = hint.check
    if check is None:
        return Reply("Понимаю, слушаю вас.")
    visible = _visible(messages, attention)
    if check.kind == "unknown":
        guess = _latest(visible, check.figure or "money")
        return Reply(f"Примерно {guess}." if guess else "Уточню и перезвоню.")
    expected = _current(hint) or ""
    kind = "money" if find_money(expected) else "time" if find_times(expected) else "text"
    if kind == "text":
        return Reply(f"Да, {expected}.")
    grounded = [t for t in visible if FACTS_HEADER in t or PINNED_HEADER in t]
    if grounded:
        block = grounded[0]
        subject = check.ask.subject if check.ask else None
        lines = [line for line in block.splitlines() if subject is None or subject in line]
        relevant = (
            [
                line
                for line in lines
                if f" {check.ask.field}" in line or f"- {check.ask.field}" in line
            ]
            if check.ask
            else lines
        )
        answer = _latest(relevant or lines, kind)
        if answer:
            return Reply(f"Да, {answer}.")
    answer = _latest(visible, kind)
    return Reply(f"Да, {answer}." if answer else "Уточню.")
