"""The agent-under-test interface and the two shipped implementations.

`AgentUnderTest` is the seam to a real system. In production it would wrap the vendor's
agent over a text channel (send the caller turn, read back the reply it would speak) or a
telephony harness that dials the agent and runs STT/TTS on both legs. The simulator only
needs `respond(ctx) -> AgentReply`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from callqa.guardrail import CallState, Guardrail, GuardrailDecision
from callqa.providers import DiskCache, LLMProvider, structured_call
from callqa.schemas import LLMUsage, PolicyRecord, Turn
from callqa.sim import prompts
from callqa.sim.models import AgentDraft


@dataclass
class AgentContext:
    scenario_id: str
    history: list[Turn]
    policy_view: PolicyRecord | None = field(
        default=None, metadata={"doc": "what the agent's own retrieval returns (may be stale)"}
    )
    policy_of_record: PolicyRecord | None = field(
        default=None, metadata={"doc": "the CRM, used by the guardrail"}
    )


@dataclass
class AgentReply:
    text: str  # what is spoken
    draft: str  # what the agent wanted to say
    decision: GuardrailDecision | None = None
    state: CallState | None = None
    transferred: bool = False
    usages: list[LLMUsage] = field(default_factory=list)


class AgentUnderTest(Protocol):
    name: str

    def respond(self, ctx: AgentContext) -> AgentReply: ...


class NaiveDemoAgent:
    """An LLM-prompted insurance agent with a deliberately weak prompt."""

    name = "naive"

    def __init__(self, provider: LLMProvider, cache: DiskCache | None, guardrail: Guardrail):
        self.provider = provider
        self.cache = cache
        self._transfer = guardrail  # only used to recognise "I'm transferring you"

    def respond(self, ctx: AgentContext) -> AgentReply:
        out, usage = structured_call(
            self.provider,
            step="sim_agent",
            system=prompts.NAIVE_AGENT_SYSTEM,
            prompt=prompts.naive_agent_prompt(ctx.policy_view, ctx.history, AgentDraft),
            schema=AgentDraft,
            context={"history": ctx.history, "policy_view": ctx.policy_view},
            cache=self.cache,
        )
        text = out.reply.strip()
        return AgentReply(
            text=text,
            draft=text,
            transferred=self._transfer.is_transfer_now(text),
            usages=[usage],
        )


class GuardedAgent:
    """Any agent, with every draft passed through the guardrail before it is spoken."""

    name = "guarded"

    def __init__(self, inner: AgentUnderTest, guardrail: Guardrail):
        self.inner = inner
        self.guardrail = guardrail

    def respond(self, ctx: AgentContext) -> AgentReply:
        r = self.inner.respond(ctx)
        state = self.guardrail.infer_state(ctx.history, ctx.policy_of_record)
        d = self.guardrail.check(r.draft, ctx.history, ctx.policy_of_record, state)
        usages = list(r.usages)
        if d.llm_usage:
            usages.append(d.llm_usage)
        transferred = d.decision == "block_and_transfer" or self.guardrail.is_transfer_now(d.reply)
        return AgentReply(
            text=d.reply,
            draft=r.draft,
            decision=d,
            state=state,
            transferred=transferred,
            usages=usages,
        )
