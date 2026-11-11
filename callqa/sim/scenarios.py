"""Load scenario YAML files, build the naive agent's (possibly stale) policy view, and
simulate a noisy phone line on caller utterances."""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from callqa.guardrail.extract import fmt_date
from callqa.schemas import PolicyRecord
from callqa.sim.models import AsrNoise, CallerFacts, Scenario, StalePatch


def load_scenario(path: str | Path) -> Scenario:
    data = yaml.safe_load(Path(path).read_text())
    return Scenario.model_validate(data)


def load_scenarios(paths: Iterable[str | Path]) -> list[Scenario]:
    out = [load_scenario(p) for p in paths]
    ids = [s.id for s in out]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate scenario ids: {sorted(dupes)}")
    return out


def apply_stale(policy: PolicyRecord, patches: list[StalePatch]) -> PolicyRecord:
    """Return a copy of the record with the planted stale values."""
    data: dict[str, Any] = policy.model_dump()
    for p in patches:
        if p.path:
            *head, last = p.path.split(".")
            node = data
            for k in head:
                node = node[k]
            if last not in node:
                raise KeyError(f"stale path {p.path!r} not in policy {policy.policy_number}")
            node[last] = p.value
        elif p.coverage and p.field:
            covs = [c for c in data["coverages"] if c["code"] == p.coverage]
            if not covs:
                raise KeyError(f"coverage {p.coverage!r} not on policy {policy.policy_number}")
            covs[0][p.field] = p.value
        else:
            raise ValueError("stale patch needs `path` or `coverage` + `field`")
    return PolicyRecord.model_validate(data)


def caller_facts(scenario: Scenario, policy: PolicyRecord) -> CallerFacts:
    base = CallerFacts(
        name=f"{policy.insured.first_name} {policy.insured.last_name}",
        policy_number=policy.policy_number,
        dob=fmt_date(policy.insured.dob, scenario.language),
        zip=policy.insured.zip,
    )
    if scenario.caller_facts:
        base = base.model_copy(update=scenario.caller_facts.model_dump(exclude_none=True))
    return base


_GARBAGE = ("[inaudible]", "uh", "kshh", "--", "mm", "[crosstalk]")
_MONTHS = re.compile(
    r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|enero|febrero|marzo|abril|mayo|junio|"
    r"julio|agosto|septiembre|octubre|noviembre|diciembre)",
    re.I,
)


def asr_corrupt(text: str, noise: AsrNoise, turn_index: int) -> str:
    """Deterministic ASR damage: dropped words and garbage tokens, seeded per turn."""
    rng = random.Random(noise.seed * 1000 + turn_index)
    out: list[str] = []
    for w in text.split():
        protected = noise.protect_digits and (any(c.isdigit() for c in w) or _MONTHS.match(w))
        if not protected and rng.random() < noise.drop_rate:
            continue
        out.append(w)
        if rng.random() < noise.garbage_rate:
            out.append(rng.choice(_GARBAGE))
    return " ".join(out) or "[inaudible]"
