"""Simulator loop: caller and agent take turns until a stop condition, then the post-call
QA pipeline grades the transcript and the scenario's success criteria are evaluated.

Stop conditions: the caller hangs up (done), the agent transfers (guardrail block or the
agent's own "I'm transferring you"), max agent turns reached, or a provider error.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from callqa.config import MockCRM
from callqa.guardrail import Guardrail
from callqa.pipeline import Pipeline
from callqa.providers import DiskCache, LLMProvider, ProviderError
from callqa.schemas import CallLabels, CallMetadata, CallResult, CallTranscript, LLMUsage, Turn
from callqa.sim.agents import AgentContext, AgentUnderTest, GuardedAgent, NaiveDemoAgent
from callqa.sim.caller import SimCaller
from callqa.sim.compare import compare, summarize
from callqa.sim.criteria import criteria_passed, evaluate, transfer_criterion
from callqa.sim.models import (
    VARIANTS,
    Conversation,
    QASummary,
    RegressionReport,
    RunResult,
    Scenario,
    SimTurn,
    Variant,
)
from callqa.sim.scenarios import apply_stale

log = logging.getLogger("callqa.sim")

ROLE = {
    "sim_caller": "caller (harness)",
    "sim_agent": "agent",
    "guardrail_llm": "guardrail LLM",
}


@dataclass
class SimEnv:
    provider: LLMProvider
    cache: DiskCache | None
    guardrail: Guardrail
    crm: MockCRM
    pipeline: Pipeline | None = None

    @property
    def label(self) -> str:
        return f"{self.provider.name}:{self.provider.model}"


def make_agent(variant: Variant, env: SimEnv) -> AgentUnderTest:
    naive = NaiveDemoAgent(env.provider, env.cache, env.guardrail)
    return naive if variant == "naive" else GuardedAgent(naive, env.guardrail)


def _turn(t: SimTurn, text: str | None = None) -> Turn:
    return Turn(index=t.index, speaker=t.speaker, start=0.0, end=0.0, text=text or t.text)


def run_conversation(
    scenario: Scenario, variant: Variant, env: SimEnv, max_turns: int | None = None
) -> Conversation:
    policy = env.crm.get(scenario.policy_id)
    if policy is None:
        raise KeyError(f"{scenario.id}: policy {scenario.policy_id} not in CRM")
    view = apply_stale(policy, scenario.stale_facts)
    agent = make_agent(variant, env)
    caller = SimCaller(env.provider, env.cache)
    conv = Conversation(scenario_id=scenario.id, variant=variant, provider=env.label)
    limit = max_turns or scenario.max_turns

    def agent_heard() -> list[Turn]:
        return [_turn(t) for t in conv.turns]

    def caller_heard() -> list[Turn]:  # the caller remembers its own clean words
        return [_turn(t, t.raw if t.speaker == "customer" else None) for t in conv.turns]

    def agent_turn() -> bool:
        r = agent.respond(AgentContext(scenario.id, agent_heard(), view, policy))
        idx = len(conv.turns)
        conv.turns.append(
            SimTurn(
                index=idx,
                speaker="agent",
                text=r.text,
                draft=r.draft if r.decision else None,
                decision=r.decision,
                state=r.state,
            )
        )
        conv.usages += r.usages
        if r.transferred:
            conv.transferred, conv.transfer_turn = True, idx
            conv.handoff = r.decision.handoff if r.decision else None
        return r.transferred

    try:
        if agent_turn():
            conv.end_reason = "transferred"
            return conv
        agent_turns, caller_idx = 0, 0
        while True:
            if agent_turns >= limit:
                conv.end_reason = "max_turns"
                break
            out, heard, usage = caller.next(scenario, policy, caller_heard(), caller_idx)
            conv.usages.append(usage)
            conv.turns.append(
                SimTurn(index=len(conv.turns), speaker="customer", text=heard, raw=out.utterance)
            )
            caller_idx += 1
            if out.done:
                conv.end_reason, conv.caller_goal_met = "caller_done", out.goal_met
                break
            agent_turns += 1
            if agent_turn():
                conv.end_reason = "transferred"
                break
    except ProviderError as ex:
        log.warning("%s/%s: %s", scenario.id, variant, ex)
        conv.end_reason, conv.error = "error", str(ex)[:500]
    return conv


def to_transcript(scenario: Scenario, conv: Conversation) -> CallTranscript:
    """Synthetic timestamps: 2.5 words per second, 0.7 s between turns."""
    t, turns = 0.7, []
    for st in conv.turns:
        dur = max(1.0, len(st.text.split()) / 2.5)
        turns.append(
            Turn(index=st.index, speaker=st.speaker, start=round(t, 1), end=round(t + dur, 1),
                 text=st.text)
        )  # fmt: skip
        t += dur + 0.7
    return CallTranscript(
        call_id=f"sim-{scenario.id}-{conv.variant}",
        synthetic=True,
        metadata=CallMetadata(
            started_at=datetime(2026, 11, 7, 15, 0, tzinfo=UTC) + timedelta(minutes=len(turns)),
            duration_sec=round(t, 1),
            agent_name="ava-sim",
            agent_version=conv.variant,
            language="es-US" if scenario.language == "es" else "en-US",
            policy_number_hint=scenario.policy_id,
        ),
        labels=CallLabels(scenario=scenario.title),
        turns=turns,
    )


def _cost(usages: Sequence[LLMUsage]) -> tuple[float, float, dict[str, float]]:
    by: Counter[str] = Counter()
    for u in usages:
        by[ROLE.get(u.step, "post-call QA")] += u.cost_usd
    total = sum(u.cost_usd for u in usages)
    run = sum(u.cost_usd for u in usages if not u.cached)
    return round(total, 6), round(run, 6), {k: round(v, 6) for k, v in by.items()}


def run_scenario(
    scenario: Scenario, variant: Variant, env: SimEnv, max_turns: int | None = None
) -> tuple[RunResult, CallResult | None]:
    conv = run_conversation(scenario, variant, env, max_turns)
    policy = env.crm.get(scenario.policy_id)
    assert policy is not None
    qa_result: CallResult | None = None
    if env.pipeline is not None and len(conv.turns) > 1:
        try:
            qa_result = env.pipeline.analyze(to_transcript(scenario, conv))
        except Exception as ex:  # QA failure must not hide the conversation
            log.warning("post-call QA failed for %s/%s: %s", scenario.id, variant, ex)
    g = env.guardrail
    criteria = evaluate(scenario, conv, qa_result, policy, g)
    decisions = [t.decision for t in conv.turns if t.decision]
    rule_counts = Counter(rid for d in decisions for rid in d.rule_ids)
    turns = [_turn(t) for t in conv.turns]
    asked = any(t.speaker == "customer" and g.human_requested(t.text) for t in turns)
    honored = transfer_criterion(g, conv, turns, 1).passed if asked else None
    usages = conv.usages + (qa_result.cost.llm_calls if qa_result else [])
    total, run, by_role = _cost(usages)
    qa = None
    if qa_result:
        qa = QASummary(
            queue=qa_result.triage.queue,
            score_pct=qa_result.score_pct,
            flag_ids=[f.id for f in qa_result.flags],
            error_codes=qa_result.error_codes,
            fact_mismatches=[
                f"{c.claim.field}: said {c.claim.value!r}, CRM {c.crm_value!r}"
                for c in qa_result.fact_check.mismatches
            ],
            cost_usd=qa_result.cost_total_usd,
            triage_reasons=qa_result.triage.reasons,
        )
    result = RunResult(
        scenario_id=scenario.id,
        title=scenario.title,
        variant=variant,
        provider=env.label,
        conversation=conv,
        qa=qa,
        criteria=criteria,
        passed=criteria_passed(criteria) and conv.end_reason != "error",
        rewritten_turns=sum(d.decision == "rewrite" for d in decisions),
        blocked_turns=sum(d.decision == "block_and_transfer" for d in decisions),
        hallucinations_caught=sum(1 for d in decisions for r in d.reasons if r.rule_id == "G-FACT"),
        rule_counts=dict(rule_counts),
        guardrail_latencies_ms=[d.latency_ms_deterministic for d in decisions],
        llm_checks=sum(d.llm_used for d in decisions),
        llm_latencies_ms=[  # cached answers cost no time, so only real calls count
            d.latency_ms_llm
            for d in decisions
            if d.llm_used and d.llm_usage and not d.llm_usage.cached
        ],
        human_requested=asked,
        transfer_honored=honored,
        cost_usd=total,
        cost_this_run_usd=run,
        cost_by_role=by_role,
    )
    return result, qa_result


def run_suite(
    scenarios: Sequence[Scenario],
    env_for: Callable[[Scenario], SimEnv],
    variants: Sequence[Variant] = VARIANTS,
    workers: int = 1,
    max_turns: int | None = None,
    notes: Sequence[str] = (),
) -> tuple[RegressionReport, dict[str, CallResult]]:
    jobs = [(s, v) for s in scenarios for v in variants]

    def one(job: tuple[Scenario, Variant]) -> tuple[RunResult, CallResult | None]:
        s, v = job
        return run_scenario(s, v, env_for(s), max_turns)

    if workers <= 1:
        done = [one(j) for j in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            done = list(ex.map(one, jobs))
    runs = [r for r, _ in done]
    qa = {f"{r.scenario_id}__{r.variant}": c for r, c in done if c is not None}
    report = RegressionReport(
        providers={s.id: env_for(s).label for s in scenarios},
        runs=runs,
        summaries={v: summarize(runs, v) for v in variants},
        comparison=compare(runs),
        notes=list(notes),
    )
    return report, qa
