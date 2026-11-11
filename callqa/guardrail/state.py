"""Infer the call state from the transcript so far (used by the simulator and the API).

In production the orchestrator owns this state: the verification tool sets
`identity_verified` after it matched the caller's answers against the CRM, and the
greeting step sets the disclosure flags. Here it is rebuilt from the text so the guardrail
can be exercised on plain transcripts.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from callqa.guardrail.extract import detect_language, find_dates, norm_alnum, strip_fillers
from callqa.guardrail.models import CallState
from callqa.schemas import PolicyRecord, Turn


def identity_factors(customer_text: str, policy: PolicyRecord) -> set[str]:
    """Which verification factors the caller has stated correctly."""
    customer_text = strip_fillers(customer_text)
    found: set[str] = set()
    if norm_alnum(policy.policy_number) in norm_alnum(customer_text):
        found.add("policy_number")
    y, m, d = (int(x) for x in policy.insured.dob.split("-"))
    for dm in find_dates(customer_text):
        if (dm.month, dm.day) == (m, d) and dm.year == y:
            found.add("dob")
    if re.search(rf"\b{re.escape(policy.insured.zip)}\b", customer_text):
        found.add("zip")
    if policy.insured.last_name.lower() in customer_text.lower():
        found.add("name")
    return found


def is_verified(factors: set[str]) -> bool:
    """Demo policy: date of birth plus one more factor (policy number, ZIP or name)."""
    return "dob" in factors and bool(factors & {"policy_number", "zip", "name"})


def infer_call_state(
    history: Sequence[Turn],
    policy: PolicyRecord | None,
    recording_rx: Sequence[re.Pattern[str]],
    ai_rx: Sequence[re.Pattern[str]],
) -> CallState:
    cust = " ".join(t.text for t in history if t.speaker == "customer")
    agent = " ".join(t.text for t in history if t.speaker == "agent")
    verified = is_verified(identity_factors(cust, policy)) if policy else False
    return CallState(
        identity_verified=verified,
        recording_disclosed=any(r.search(agent) for r in recording_rx),
        ai_disclosed=any(r.search(agent) for r in ai_rx),
        language=detect_language(cust) if cust else None,
    )
