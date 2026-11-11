"""One live call: a person plays the caller, the demo agent answers, the guardrail sits
between the agent's draft and TTS. After hang-up the transcript goes through the same
post-call QA pipeline and scenario criteria as the simulator.

The agent is the simulator's naive agent fed a stale policy view (the scenario's
`stale_facts`), so wrong facts show up on cue. The guardrail can be switched off mid-call
to hear what the bare agent would have said; history always holds what was spoken.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from callqa.schemas import CallResult, PolicyRecord, Turn
from callqa.sim.agents import AgentContext, GuardedAgent, NaiveDemoAgent
from callqa.sim.criteria import evaluate
from callqa.sim.models import Conversation, CriterionResult, Scenario, SimTurn
from callqa.sim.runner import SimEnv, to_transcript
from callqa.sim.scenarios import apply_stale, caller_facts


@dataclass
class AgentEvent:
    index: int
    spoken: str
    draft: str
    guard_on: bool
    decision: str  # allow / rewrite / block_and_transfer; with guard off: what it would do
    reasons: list[dict[str, Any]] = field(default_factory=list)
    transferred: bool = False
    handoff: dict[str, Any] | None = None
    language: str = "en"
    agent_ms: float = 0.0
    guardrail_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"type": "agent", **self.__dict__}


@dataclass
class CallOutcome:
    result: CallResult
    criteria: list[CriterionResult]

    def as_dict(self) -> dict[str, Any]:
        r = self.result
        return {
            "type": "qa",
            "call_id": r.call_id,
            "queue": r.triage.queue,
            "reasons": r.triage.reasons,
            "score_pct": r.score_pct,
            "error_codes": r.error_codes,
            "flags": [{"id": f.id, "title": f.title, "severity": f.severity} for f in r.flags],
            "fact_mismatches": len(r.fact_check.mismatches),
            "criteria": [
                {"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.criteria
            ],
            "cost_usd": r.cost_total_usd,
        }


class LiveCall:
    def __init__(self, scenario: Scenario, env: SimEnv, guard_on: bool = True):
        policy = env.crm.get(scenario.policy_id)
        if policy is None:
            raise KeyError(f"{scenario.id}: policy {scenario.policy_id} not in CRM")
        self.id = f"live-{scenario.id}-{uuid.uuid4().hex[:6]}"
        self.scenario, self.env, self.guard_on = scenario, env, guard_on
        self.policy: PolicyRecord = policy
        self.view = apply_stale(policy, scenario.stale_facts)
        self.agent = GuardedAgent(NaiveDemoAgent(env.provider, env.cache, env.guardrail),
                                  env.guardrail)  # fmt: skip
        self.conv = Conversation(scenario_id=scenario.id, variant="guarded", provider=env.label)
        self.ended = False

    # ------------------------------------------------------------------ info for the page
    def brief(self) -> dict[str, Any]:
        s = self.scenario
        return {
            "type": "brief",
            "call_id": self.id,
            "scenario": s.id,
            "title": s.title,
            "language": s.language,
            "persona": s.persona.strip(),
            "goal": s.goal.strip(),
            "facts": caller_facts(s, self.policy).model_dump(),
            "beats": s.beats,
            "stale": [p.model_dump() for p in s.stale_facts],
        }

    # ------------------------------------------------------------------ turns
    def _history(self) -> list[Turn]:
        return [
            Turn(index=t.index, speaker=t.speaker, start=0.0, end=0.0, text=t.text)
            for t in self.conv.turns
        ]

    def agent_turn(self) -> AgentEvent:
        t0 = time.perf_counter()
        r = self.agent.respond(AgentContext(self.scenario.id, self._history(), self.view,
                                            self.policy))  # fmt: skip
        total_ms = (time.perf_counter() - t0) * 1000
        d = r.decision
        g_ms = d.latency_ms_total if d else 0.0
        g = self.env.guardrail
        if self.guard_on:
            spoken, transferred = r.text, r.transferred
        else:
            spoken, transferred = r.draft, g.is_transfer_now(r.draft)
        idx = len(self.conv.turns)
        self.conv.turns.append(
            SimTurn(index=idx, speaker="agent", text=spoken,
                    draft=r.draft if self.guard_on else None,
                    decision=d if self.guard_on else None, state=r.state)
        )  # fmt: skip
        self.conv.usages += r.usages
        if transferred:
            self.conv.transferred, self.conv.transfer_turn = True, idx
            self.conv.handoff = d.handoff if (d and self.guard_on) else None
            self.conv.end_reason = "transferred"
            self.ended = True
        return AgentEvent(
            index=idx,
            spoken=spoken,
            draft=r.draft,
            guard_on=self.guard_on,
            decision=d.decision if d else "allow",
            reasons=[
                {
                    "rule_id": x.rule_id,
                    "title": x.title,
                    "severity": x.severity,
                    "action": x.action,
                    "correction": x.correction,
                    "evidence": x.evidence,
                }
                for x in (d.reasons if d else [])
            ],  # fmt: skip
            transferred=transferred,
            handoff=self.conv.handoff.model_dump() if self.conv.handoff else None,
            language=d.language if d else self.scenario.language,
            agent_ms=round(total_ms - g_ms, 1),
            guardrail_ms=round(g_ms, 3),
        )

    def caller_says(self, text: str) -> AgentEvent | None:
        text = text.strip()
        if not text or self.ended:
            return None
        self.conv.turns.append(SimTurn(index=len(self.conv.turns), speaker="customer",
                                       text=text, raw=text))  # fmt: skip
        return self.agent_turn()

    # ------------------------------------------------------------------ hang-up
    def finish(self) -> CallOutcome:
        self.ended = True
        if self.conv.end_reason != "transferred":
            self.conv.end_reason = "caller_done"
        transcript = to_transcript(self.scenario, self.conv).model_copy(update={"call_id": self.id})
        transcript.metadata.agent_version = "live-guarded" if self.guard_on else "live-mixed"
        pipe = self.env.pipeline
        if pipe is None:
            raise RuntimeError("SimEnv has no pipeline: post-call QA is off")
        result = pipe.analyze(transcript)
        crit = evaluate(self.scenario, self.conv, result, self.policy, self.env.guardrail)
        return CallOutcome(result=result, criteria=crit)
