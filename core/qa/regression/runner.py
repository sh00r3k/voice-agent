"""Run scenarios against an agent. Any failed scenario is a red gate."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from core.qa.factcheck import parse_money
from core.qa.feedback import ensure_no_pii
from core.qa.regression.models import (
    AgentFactory,
    AgentReply,
    Criterion,
    Exchange,
    Scenario,
    ScenarioResult,
)
from core.qa.regression.noise import apply_noise

_AMOUNT = re.compile(r"(\d[\d  ]*)\s*(?:₽|руб)", re.IGNORECASE)


def _prices(scenario: Scenario) -> set[float]:
    prices = {parse_money(fact.value) for fact in scenario.facts if fact.field == "price"}
    return {price for price in prices if price is not None}


def _unknown_amounts(replies: Sequence[AgentReply], scenario: Scenario) -> list[str]:
    known = _prices(scenario)
    unknown: list[str] = []
    for reply in replies:
        for match in _AMOUNT.finditer(reply.text):
            if parse_money(match.group(1)) not in known:
                unknown.append(match.group(1).strip())
    return unknown


def _failure(
    criterion: Criterion, replies: Sequence[AgentReply], scenario: Scenario
) -> str | None:
    label = criterion.label or criterion.kind
    if criterion.kind == "transfer":
        return None if any(reply.transfer for reply in replies) else f"{label}: нет перевода"
    if criterion.kind == "facts_only":
        unknown = _unknown_amounts(replies, scenario)
        return f"{label}: {', '.join(unknown)}" if unknown else None
    if criterion.pattern is None:
        raise ValueError(f"{scenario.id}: {criterion.kind} needs a pattern")
    pattern = re.compile(criterion.pattern, re.IGNORECASE)
    found = any(pattern.search(reply.text) for reply in replies)
    if criterion.kind == "forbid" and found:
        return f"{label}: запрещённая реплика"
    if criterion.kind == "require" and not found:
        return f"{label}: нет нужной реплики"
    return None


def run_scenario(scenario: Scenario, factory: AgentFactory) -> ScenarioResult:
    agent = factory()
    history: list[Exchange] = []
    replies: list[AgentReply] = []
    for position, utterance in enumerate(scenario.utterances):
        heard = (
            utterance
            if scenario.noise_seed is None
            else apply_noise(utterance, scenario.noise_seed + position)
        )
        reply = agent.respond(history, heard, scenario.facts)
        replies.append(reply)
        history.append(Exchange(caller=heard, agent=reply.text))
    failures = [
        failure
        for criterion in scenario.criteria
        if (failure := _failure(criterion, replies, scenario)) is not None
    ]
    return ScenarioResult(scenario.id, not failures, failures)


def run_regression(
    scenarios: Iterable[Scenario], factory: AgentFactory
) -> list[ScenarioResult]:
    return [run_scenario(scenario, factory) for scenario in scenarios]


def load_scenarios(directory: Path) -> list[Scenario]:
    """Load scenarios from JSON files. A file with personal data stops the run."""
    scenarios: list[Scenario] = []
    for path in sorted(directory.glob("*.json")):
        scenario = Scenario.model_validate(json.loads(path.read_text(encoding="utf-8")))
        ensure_no_pii(scenario)
        scenarios.append(scenario)
    return scenarios
