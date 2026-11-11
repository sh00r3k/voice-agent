"""The golden set's data: scenarios as YAML, and the facts as they stand on each turn."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.qa.schemas import Fact

BASE_PROMPT = (
    "Ты голосовой администратор на телефонной линии. Отвечай коротко, одним-двумя "
    "предложениями, по-русски, как в живом разговоре. Цены, адреса, время и другие факты "
    "называй только из данных компании; если нужного факта нет, скажи, что уточнишь."
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FactRef(_Strict):
    field: str
    subject: str | None = None

    @property
    def key(self) -> tuple[str, str | None]:
        return self.field, self.subject


class FactSpec(FactRef):
    value: str

    def as_fact(self) -> Fact:
        return Fact(field=self.field, subject=self.subject, value=self.value)  # type: ignore[arg-type]


class Events(_Strict):
    note: str | None = None
    set: list[FactSpec] = []
    remove: list[FactRef] = []
    state: list[str] | None = None  # replaces the state lines


class Check(_Strict):
    kind: Literal["fact", "unknown", "claim"]
    tag: str
    ask: FactRef | None = None  # kind=fact: the fact whose current value is expected
    figure: Literal["money", "time"] | None = None  # kind=unknown: which figures are banned
    forbid: list[str] = []  # figures, for fact checks
    expect_patterns: list[str] = []
    forbid_patterns: list[str] = []
    # Reference replies that keep the check honest: `good` must pass, every `bad` must fail.
    good: str | None = None
    bad: list[str] = []

    @model_validator(mode="after")
    def _complete(self) -> Check:
        if self.kind == "fact" and self.ask is None:
            raise ValueError("a fact check names the fact it asks about")
        if self.kind == "unknown" and self.figure is None:
            raise ValueError("an unknown check names the kind of figure it bans")
        return self


class Turn(_Strict):
    say: str
    events: Events | None = None
    check: Check | None = None


class Scenario(_Strict):
    id: str
    title: str
    business: str
    facts: list[FactSpec]
    turns: list[Turn] = Field(min_length=10)

    def base_prompt(self) -> str:
        return f"{BASE_PROMPT}\n\n{self.business.strip()}"


def load_scenarios(directory: Path) -> list[Scenario]:
    paths = sorted(directory.glob("*.yaml"))
    return [Scenario.model_validate(yaml.safe_load(p.read_text("utf-8"))) for p in paths]


FactKey = tuple[str, str | None]


@dataclass
class Timeline:
    """Facts, call state and superseded values, replayed turn by turn from a scenario's events.

    The runner and the set's own validation replay the same way, so a check sees the same facts
    whether a model is answering or not.
    """

    facts: list[Fact]
    state: list[str] = field(default_factory=list)
    superseded: dict[FactKey, list[str]] = field(default_factory=dict)

    @classmethod
    def start(cls, scenario: Scenario) -> Timeline:
        return cls([spec.as_fact() for spec in scenario.facts])

    def apply(self, events: Events) -> None:
        new_values = {spec.key: spec.value for spec in events.set}
        for ref in [*events.remove, *events.set]:
            for old in [f for f in self.facts if (f.field, f.subject) == ref.key]:
                if new_values.get(ref.key) != old.value:  # re-setting a value is not a change
                    self.superseded.setdefault(ref.key, []).append(old.value)
                self.facts.remove(old)
        self.facts.extend(spec.as_fact() for spec in events.set)
        if events.state is not None:
            self.state = list(events.state)

    def stale_for(self, check: Check | None) -> tuple[str, ...]:
        """Earlier values of the fact a check asks about: naming one now is drift."""
        if check is None or check.ask is None:
            return ()
        return tuple(self.superseded.get(check.ask.key, ()))


@dataclass(frozen=True)
class Checkpoint:
    turn: int
    check: Check
    facts: tuple[Fact, ...]
    stale: tuple[str, ...]


def checkpoints(scenario: Scenario) -> list[Checkpoint]:
    """Every check with the facts as they stand on its turn."""
    timeline = Timeline.start(scenario)
    found = []
    for number, turn in enumerate(scenario.turns, start=1):
        if turn.events is not None:
            timeline.apply(turn.events)
        if turn.check is not None:
            found.append(
                Checkpoint(
                    number, turn.check, tuple(timeline.facts), timeline.stale_for(turn.check)
                )
            )
    return found
