"""Golden long-call scenarios: run a real or stand-in agent through every context strategy.

A scenario (YAML) is a business prompt, a fact sheet, and 30-100 scripted caller turns. Events
before a turn change the facts (a slot gets taken, a price list is updated), add a system note
to the history (what a booking system would answer) and set the call state. Checks on a turn
say what the agent's reply must and must not contain:

    fact     expected figure present; distractor and stale figures absent
    unknown  no invented figure of that kind, and a "let me check" instead
    claim    patterns that must / must not appear (for example "you're booked" before the yes)

    scenario  the data: YAML models, Timeline (facts as they stand turn by turn), checkpoints
    scoring   a reply against a check, by code, with the guardrail's extractors
    runner    strategies, the agent seam, converse / run_all / rescore
    report    summary and markdown
    adjudication  hand rulings on failed checks, applied next to the scorer's verdicts
    agents    offline agents: an oracle and a recency-biased stand-in
"""

from core.sim.golden.adjudication import Ruling, adjudicate
from core.sim.golden.report import markdown, summarize
from core.sim.golden.runner import (
    STRATEGIES,
    Agent,
    Conversation,
    Hint,
    Reply,
    TurnResult,
    as_json,
    converse,
    load_conversations,
    opening,
    rescore,
    reused_prefix,
    run_all,
)
from core.sim.golden.scenario import (
    Check,
    Checkpoint,
    Events,
    FactRef,
    FactSpec,
    Scenario,
    Timeline,
    Turn,
    checkpoints,
    load_scenarios,
)
from core.sim.golden.scoring import Verdict, affirmed, money_values, score, time_values

__all__ = [
    "STRATEGIES",
    "Agent",
    "Check",
    "Checkpoint",
    "Conversation",
    "Events",
    "FactRef",
    "FactSpec",
    "Hint",
    "Reply",
    "Ruling",
    "Scenario",
    "Timeline",
    "Turn",
    "TurnResult",
    "Verdict",
    "adjudicate",
    "affirmed",
    "as_json",
    "checkpoints",
    "converse",
    "load_conversations",
    "load_scenarios",
    "markdown",
    "money_values",
    "opening",
    "rescore",
    "reused_prefix",
    "run_all",
    "score",
    "summarize",
    "time_values",
]
