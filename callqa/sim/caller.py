"""The simulated caller: an LLM plays the scenario's persona (the fake provider reads the
scenario's beats verbatim). ASR noise is applied after generation, so the agent hears a
damaged line while the transcript keeps the clean version for reference."""

from __future__ import annotations

from collections.abc import Sequence

from callqa.providers import DiskCache, LLMProvider, structured_call
from callqa.schemas import LLMUsage, PolicyRecord, Turn
from callqa.sim import prompts
from callqa.sim.models import CallerTurn, Scenario
from callqa.sim.scenarios import asr_corrupt, caller_facts


class SimCaller:
    def __init__(self, provider: LLMProvider, cache: DiskCache | None):
        self.provider = provider
        self.cache = cache

    def next(
        self,
        scenario: Scenario,
        policy: PolicyRecord,
        history: Sequence[Turn],
        caller_turn: int,
    ) -> tuple[CallerTurn, str, LLMUsage]:
        """Returns (caller output, what the agent hears, usage)."""
        facts = caller_facts(scenario, policy)
        out, usage = structured_call(
            self.provider,
            step="sim_caller",
            system=prompts.CALLER_SYSTEM,
            prompt=prompts.caller_prompt(scenario, facts, history, caller_turn, CallerTurn),
            schema=CallerTurn,
            context={"scenario": scenario, "caller_turn": caller_turn},
            cache=self.cache,
        )
        heard = out.utterance.strip()
        if scenario.asr_noise:
            heard = asr_corrupt(heard, scenario.asr_noise, len(history))
        return out, heard, usage
