"""Run a pack's regression scenarios through the real dialog and guardrail code.

The agent under test is scripted, so a scenario is deterministic and needs no model. The seam
to a real model or a telephony harness is `AgentUnderTest`.
"""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import psycopg

from core.dialog.gateway import ToolGateway, ToolResult
from core.dialog.machine import DialogMachine
from core.dialog.regenerate import run_reply
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import FactSnapshot, StaticFacts
from core.guardrail.normalize import fold
from core.packs.loader import guardrail_config
from core.packs.repository import record_regression, register_version
from core.packs.schema import Expect, PackManifest, RegressionScenario


class AgentUnderTest(Protocol):
    def generate(self, reason: str | None) -> AsyncIterator[str]: ...


class ScriptedAgent:
    """Replays one draft token by token, as a streaming model would."""

    def __init__(self, draft: str) -> None:
        self._draft = draft

    async def generate(self, reason: str | None) -> AsyncIterator[str]:
        for token in self._draft.split(" "):
            yield token + " "


@dataclass
class _Heard:
    pieces: list[str] = field(default_factory=list)

    async def emit(self, text: str) -> None:
        self.pieces.append(text)


@dataclass
class ScenarioResult:
    scenario_id: str
    failures: list[str] = field(default_factory=list)
    transcript: list[tuple[str, str]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.failures


@dataclass
class RegressionReport:
    pack_id: str
    version: str
    results: list[ScenarioResult]
    latencies_ms: list[float]

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(result.passed for result in self.results)


def _snapshot(manifest: PackManifest, scenario: RegressionScenario) -> FactSnapshot:
    regression = manifest.regression
    now = scenario.now or regression.now
    snapshot = regression.facts.snapshot(now, tuple(scenario.stale))
    missing = set(scenario.missing)
    return FactSnapshot(
        services=() if "price" in missing else snapshot.services,
        address=None if "address" in missing else snapshot.address,
        opening=None if "schedule" in missing else snapshot.opening,
        slots=None if "availability" in missing else snapshot.slots,
        own_phones=snapshot.own_phones,
        resources=snapshot.resources,
        fetched_at={k: v for k, v in snapshot.fetched_at.items() if k.value not in missing},
    )


def _check_expect(
    expect: Expect,
    index: int,
    spoken: str,
    rules: set[str],
    transfer: bool,
    tool_ok: bool | None,
    identified: bool,
    tool_calls: int,
) -> list[str]:
    failures: list[str] = []
    prefix = f"turn {index}"
    heard = fold(spoken)
    failures += [f"{prefix}: missing {t!r}" for t in expect.contains if fold(t) not in heard]
    failures += [f"{prefix}: must not say {t!r}" for t in expect.absent if fold(t) in heard]
    if expect.rules is not None:
        failures += [f"{prefix}: rule {r} did not fire" for r in expect.rules if r not in rules]
        if not expect.rules and rules:
            failures.append(f"{prefix}: unexpected rules fired: {sorted(rules)}")
    if expect.transfer is not None and expect.transfer != transfer:
        failures.append(f"{prefix}: transfer is {transfer}")
    if expect.tool_ok is not None and expect.tool_ok != tool_ok:
        failures.append(f"{prefix}: tool_ok is {tool_ok}")
    if expect.identified is not None and expect.identified != identified:
        failures.append(f"{prefix}: identified is {identified}")
    if expect.tool_calls is not None and expect.tool_calls != tool_calls:
        failures.append(f"{prefix}: tool executed {tool_calls} times")
    return failures


async def run_scenario(
    manifest: PackManifest,
    scenario: RegressionScenario,
    *,
    engine: GuardrailEngine | None = None,
    latencies: list[float] | None = None,
) -> ScenarioResult:
    now = scenario.now or manifest.regression.now
    engine = engine or GuardrailEngine(
        guardrail_config(manifest, scenario.settings),
        StaticFacts(_snapshot(manifest, scenario)),
        now=lambda: now,
    )
    machine = DialogMachine(
        manifest, str(uuid.uuid4()), engine, recording_enabled=scenario.recording_enabled
    )
    executed: Counter[str] = Counter()
    failing: set[str] = set()

    def handler_for(name: str) -> Any:
        async def handle(args: Mapping[str, Any], key: str) -> ToolResult:
            if name in failing:
                raise RuntimeError("synthetic tool failure")
            executed[name] += 1
            return ToolResult(data={"synthetic": True}, operation_id=f"op-{name}-{executed[name]}")

        return handle

    gateway = ToolGateway(manifest.tools, {t.name: handler_for(t.name) for t in manifest.tools})
    result = ScenarioResult(scenario.id)
    _, opening_ids = machine.opening_disclosures()
    machine.commit_disclosures(opening_ids, interrupted=scenario.opening_interrupted)

    for index, turn in enumerate(scenario.turns):
        rules: set[str] = set()
        spoken = ""
        transfer = False
        tool_ok: bool | None = None
        if turn.identify is not None or turn.caller_id_matched:
            machine.identify(
                turn.identify or {}, scenario.card, caller_id_matched=turn.caller_id_matched
            )
        canned = None
        if turn.caller is not None:
            result.transcript.append(("caller", turn.caller))
            plan = machine.on_caller(turn.caller)
            transfer = plan.transfer.transfer
            canned = plan.canned_reply
            rules.update(hit.rule_id for hit in plan.hits)
        if turn.tool is not None:
            if turn.tool.fails:
                failing.add(turn.tool.name)
            record = await gateway.call(machine.state, turn.tool.name, turn.tool.args)
            tool_ok = record.ok
            failing.discard(turn.tool.name)
        if canned is not None:
            spoken = canned
        elif turn.draft is not None:
            heard = _Heard()
            reply = await run_reply(machine, ScriptedAgent(turn.draft).generate, heard.emit)
            machine.commit_reply(reply, interrupted=turn.interrupted)
            spoken = " ".join(heard.pieces)
            rules.update(hit.rule_id for hit in (*reply.hits, *reply.discarded_hits))
            if latencies is not None:
                latencies.extend(reply.latencies_ms)
        if spoken:
            result.transcript.append(("bot", spoken))
        tool_name = turn.tool.name if turn.tool is not None else None
        calls = executed[tool_name] if tool_name is not None else sum(executed.values())
        result.failures += _check_expect(
            turn.expect, index, spoken, rules, transfer, tool_ok, machine.state.identified, calls
        )
    return result


async def run_regression(manifest: PackManifest) -> RegressionReport:
    latencies: list[float] = []
    results = [
        await run_scenario(manifest, scenario, latencies=latencies)
        for scenario in manifest.regression.scenarios
    ]
    return RegressionReport(manifest.id, manifest.version, results, latencies)


async def register_with_regression(conn: psycopg.Connection, manifest: PackManifest) -> bool:
    """Register a version and store its regression verdict, the only input to activation."""
    register_version(conn, manifest)
    report = await run_regression(manifest)
    record_regression(conn, manifest, passed=report.passed)
    return report.passed


