"""Hand rulings on failed checks, published next to the scorer's own verdicts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from core.sim.golden.runner import Conversation


class Ruling(BaseModel):
    """A failed check read by hand: ``real`` keeps the failure, ``artefact`` overturns it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario: str
    strategy: str
    turn: int
    verdict: Literal["real", "artefact"]
    note: str = ""


def adjudicate(conversations: Sequence[Conversation], rulings: Sequence[Ruling]) -> list[str]:
    """Apply rulings to scored turns. Returns the problems: a failure without a ruling, a
    duplicate ruling, a ruling for a check that did not fail. The report needs none of them."""
    problems: list[str] = []
    by_key: dict[tuple[str, str, int], Ruling] = {}
    for ruling in rulings:
        key = (ruling.scenario, ruling.strategy, ruling.turn)
        if key in by_key:
            problems.append(f"duplicate ruling: {ruling.strategy} {ruling.scenario} t{ruling.turn}")
        by_key[key] = ruling
    used: set[tuple[str, str, int]] = set()
    for conversation in conversations:
        for turn in conversation.turns:
            if turn.passed is not False:
                continue
            key = (conversation.scenario, conversation.strategy, turn.turn)
            found = by_key.get(key)
            if found is None:
                problems.append(
                    f"no ruling: {conversation.strategy} {conversation.scenario} t{turn.turn}"
                )
                continue
            used.add(key)
            if found.verdict == "artefact":
                turn.passed = True
                turn.reason = f"scorer: {turn.reason}; overturned by hand: {found.note}"
    problems += [
        f"ruling for a check that did not fail: {s} {sc} t{n}" for sc, s, n in by_key.keys() - used
    ]
    return problems
