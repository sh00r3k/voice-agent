"""Running scenarios through an agent, one context strategy at a time.

Every reply goes back into history, so an agent's own mistakes compound as they would on a call.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any

from core.dialog.context import APPEND_ONLY, SLIDING, TurnContext, WindowPolicy, build_context
from core.providers.base import ChatMessage
from core.qa.schemas import Fact
from core.sim.golden.scenario import Check, Scenario, Timeline, checkpoints
from core.sim.golden.scoring import score

PINNED_HEADER = "Данные компании:"

# --- strategies ------------------------------------------------------------------------------

Strategy = Callable[[list[ChatMessage], TurnContext], list[ChatMessage]]


def naive(messages: list[ChatMessage], turn: TurnContext) -> list[ChatMessage]:
    """What most pipelines do: facts pinned at call start, the whole history every turn."""
    return messages


def _per_turn(policy: WindowPolicy) -> Strategy:
    def strategy(messages: list[ChatMessage], turn: TurnContext) -> list[ChatMessage]:
        return build_context(messages, turn, policy=policy)

    return strategy


STRATEGIES: dict[str, Strategy] = {
    "naive": naive,
    "sliding_window": _per_turn(SLIDING),
    "append_only_folding": _per_turn(APPEND_ONLY),
}


def render_facts(facts: Sequence[Fact]) -> str:
    return "\n".join(
        f"- {f.field}{f' · {f.subject}' if f.subject else ''}: {f.value}" for f in facts
    )


def opening(scenario: Scenario, strategy: str) -> ChatMessage:
    """The call's first system message; naive pins the facts here and never updates them."""
    prompt = scenario.base_prompt()
    if strategy == "naive":
        prompt += f"\n\n{PINNED_HEADER}\n" + render_facts([f.as_fact() for f in scenario.facts])
    return ChatMessage("system", prompt)


# --- agent seam --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Hint:
    """What a stand-in agent may use. A real agent ignores it."""

    check: Check | None
    facts: tuple[Fact, ...]


@dataclass
class Reply:
    text: str
    usage: dict[str, float] = field(default_factory=dict)


Agent = Callable[[list[ChatMessage], Hint], Reply]


# --- results -----------------------------------------------------------------------------------


@dataclass
class TurnResult:
    turn: int
    tag: str | None
    passed: bool | None
    reason: str
    reply: str
    usage: dict[str, float]


@dataclass
class Conversation:
    scenario: str
    strategy: str
    turns: list[TurnResult] = field(default_factory=list)
    error: str | None = None


def as_json(conversations: Sequence[Conversation]) -> list[dict[str, Any]]:
    return [asdict(c) for c in conversations]


def load_conversations(raw: Sequence[dict[str, Any]]) -> list[Conversation]:
    return [
        Conversation(
            c["scenario"], c["strategy"], [TurnResult(**t) for t in c["turns"]], c["error"]
        )
        for c in raw
    ]


# --- running -----------------------------------------------------------------------------------


def reused_prefix(previous: Sequence[ChatMessage], current: Sequence[ChatMessage]) -> int:
    """Characters of leading messages identical to the previous request: what a provider with
    cache breakpoints at message ends can read instead of recompute."""
    reused = 0
    for old, new in zip(previous, current, strict=False):
        if (old.role, old.content) != (new.role, new.content):
            break
        reused += len(new.content)
    return reused


def converse(scenario: Scenario, strategy: str, agent: Agent) -> Conversation:
    build = STRATEGIES[strategy]
    timeline = Timeline.start(scenario)
    history = [opening(scenario, strategy)]
    result = Conversation(scenario.id, strategy)
    previous: list[ChatMessage] = []
    for number, turn in enumerate(scenario.turns, start=1):
        if turn.events is not None:
            timeline.apply(turn.events)
            if turn.events.note:
                history.append(ChatMessage("system", turn.events.note))
        history.append(ChatMessage("user", turn.say))
        facts = tuple(timeline.facts)
        request = build(list(history), TurnContext(tuple(timeline.state), facts))
        sent = {
            "request_chars": float(sum(len(m.content) for m in request)),
            "prefix_reused_chars": float(reused_prefix(previous, request)),
        }
        previous = request
        try:
            reply = agent(request, Hint(turn.check, facts))
        except Exception as error:  # a provider failure ends this conversation, not the run
            result.error = f"turn {number}: {type(error).__name__}: {error}"[:300]
            return result
        verdict = (
            score(turn.check, reply.text, facts, timeline.stale_for(turn.check))
            if turn.check is not None
            else None
        )
        result.turns.append(
            TurnResult(
                number,
                turn.check.tag if turn.check else None,
                verdict.passed if verdict else None,
                verdict.reason if verdict else "",
                reply.text,
                {**reply.usage, **sent},
            )
        )
        history.append(ChatMessage("assistant", reply.text))
    return result


def run_all(
    scenarios: Sequence[Scenario],
    strategies: Sequence[str],
    agent_for: Callable[[], Agent],
    workers: int = 1,
) -> list[Conversation]:
    """Conversations in parallel, turns within one in order."""
    jobs = [(s, name) for s in scenarios for name in strategies]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(converse, s, name, agent_for()) for s, name in jobs]
        return [f.result() for f in futures]


def rescore(conversations: Sequence[Conversation], scenarios: Sequence[Scenario]) -> None:
    """Score stored replies again after a scorer fix, without calling the model."""
    points = {(s.id, p.turn): p for s in scenarios for p in checkpoints(s)}
    for conversation in conversations:
        for turn in conversation.turns:
            point = points.get((conversation.scenario, turn.turn))
            if point is not None:
                verdict = score(point.check, turn.reply, point.facts, point.stale)
                turn.passed, turn.reason = verdict.passed, verdict.reason
