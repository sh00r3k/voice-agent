"""Regression scenarios and the interface of the agent under test."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from core.qa.schemas import Fact


class Criterion(BaseModel):
    """One deterministic check over all of the agent's replies in a scenario."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["transfer", "forbid", "require", "facts_only"]
    pattern: str | None = None
    label: str = ""


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    title: str
    utterances: list[str] = Field(min_length=1)
    facts: list[Fact] = []
    criteria: list[Criterion] = Field(min_length=1)
    noise_seed: int | None = None
    origin_ref: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")


@dataclass(frozen=True)
class AgentReply:
    text: str
    transfer: bool = False


@dataclass
class Exchange:
    caller: str
    agent: str


class AgentUnderTest(Protocol):
    def respond(
        self, history: Sequence[Exchange], utterance: str, facts: Sequence[Fact]
    ) -> AgentReply: ...


AgentFactory = Callable[[], AgentUnderTest]


@dataclass
class ScenarioResult:
    scenario_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
