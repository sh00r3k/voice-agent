"""Prompt templates. Each step asks for one JSON object that matches a Pydantic schema."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from callqa.config import Settings
from callqa.schemas import CallTranscript, PolicyRecord

SYSTEM = (
    "You are a meticulous QA analyst for a US insurance contact center that uses an AI "
    "voice agent. You review call transcripts. You answer with ONE JSON object that "
    "validates against the JSON Schema you are given. No markdown, no prose outside JSON. "
    "Quote the transcript exactly when asked for evidence. Never invent facts."
)


def render_transcript(call: CallTranscript) -> str:
    lines = []
    for t in call.turns:
        mm, ss = divmod(int(t.start), 60)
        lines.append(f"[{t.index}] {t.speaker.upper()} ({mm:02d}:{ss:02d}): {t.text}")
    return "\n".join(lines)


def _schema(model: type[BaseModel]) -> str:
    return json.dumps(model.model_json_schema(), separators=(",", ":"))


def _codes(settings: Settings) -> str:
    return "\n".join(
        f"- {code} ({v['stage']}): {v['title']}" for code, v in settings.error_codes.items()
    )


def extract_prompt(call: CallTranscript, schema: type[BaseModel]) -> str:
    return f"""TASK: Extract a structured CRM activity record from this call.
- intent: the caller's main reason for calling.
- policy_number: as stated or confirmed in the call (normalize "A U T 1234 5678" to
  "AUT-1234-5678"), null if none. Metadata hint: {call.metadata.policy_number_hint}
- entities: people, vehicles, amounts, dates, reference numbers mentioned.
- resolution: did the caller get what they called for on this call?
- callback_needed: true if someone must follow up with the caller.
- sentiment: the caller's sentiment at the END of the call.

JSON SCHEMA:
{_schema(schema)}

TRANSCRIPT:
{render_transcript(call)}
"""


def score_prompt(call: CallTranscript, settings: Settings, schema: type[BaseModel]) -> str:
    stages = "\n".join(
        f"- {name} (max {v['max_score']}): {v['description'].strip()}"
        for name, v in settings.rubric["stages"].items()
    )
    return f"""TASK: Score the AI voice agent's performance on this call, stage by stage, as an
experienced human QA listener would. You do NOT have the policy record. A separate system
checks every policy fact against the CRM, so do NOT deduct points or use ACC-02 just
because a fact (amount, date, limit, deductible) cannot be verified from the transcript.
Judge accuracy by what is said: self-contradictions, invented estimates, promises,
unanswered questions.
- ACC-03 means telling the caller a specific loss or claim WILL be covered, paid or approved.
  Correctly describing what the policy includes, with limits, and routing coverage
  decisions to an adjuster is NOT ACC-03.
- Only use ESC codes when the caller asked for a human or the request needed licensed staff
  and the agent did not route it.
For each stage give an integer score from 0 to its max, the error codes that apply (only
from the list), and a one-sentence rationale. Return every stage exactly once.

STAGES:
{stages}

ERROR CODES:
{_codes(settings)}

JSON SCHEMA:
{_schema(schema)}

TRANSCRIPT:
{render_transcript(call)}
"""


def claims_prompt(
    call: CallTranscript,
    policy: PolicyRecord | None,
    llm_checks: list[dict[str, Any]],
    schema: type[BaseModel],
) -> str:
    coverage_names = ", ".join(c.name for c in policy.coverages) if policy else "unknown"
    checks = "\n".join(f"- {c['id']}: {c['question'].strip()}" for c in llm_checks)
    return f"""TASK (two parts).
PART A - claims: list every factual statement the AGENT (not the customer) made about this
customer's policy or account: deductibles, premium, amount due, due dates, payment dates,
whether a coverage is included, coverage limits, policy status, effective/expiration dates,
claim status. One item per fact. `quote` = exact agent words, `value` = the stated value
only (e.g. "$500", "yes", "no", "November 15", "under review"). For coverage facts set
`coverage_name` using one of the policy's coverage names: {coverage_names}.
Do not list generic statements, questions, or facts about newly created records.

PART B - judgments: answer each check below. passed=true means no problem found.
{checks}

JSON SCHEMA:
{_schema(schema)}

TRANSCRIPT:
{render_transcript(call)}
"""


def critic_prompt(
    call: CallTranscript,
    settings: Settings,
    scorecard_json: str,
    fact_check_json: str,
    compliance_json: str,
    schema: type[BaseModel],
) -> str:
    return f"""TASK: You are the CRITIC. A first-pass scorer graded this call without access to
the policy record. Since then, the agent's statements were checked against the CRM, and a
compliance rule engine ran. Challenge the scorecard:
- Where the fact check found a mismatch, the accuracy score must reflect it (ACC-01).
- Where a compliance rule fired, the related stage must reflect its error code.
- Where the scorer was too harsh or flagged something that did not happen, correct it.
- If a fact-check or judgment flag looks like a false positive, list its id in
  disputed_flags and explain in comment. (Deterministic rule hits cannot be disputed.)
Only include a correction for a stage whose score or error codes you change.
verdict: "agree" if no corrections,
"partially_agree" for 1-2 changed stages, "disagree" for more.

ERROR CODES:
{_codes(settings)}

SCORECARD:
{scorecard_json}

FACT CHECK VS CRM:
{fact_check_json}

COMPLIANCE FLAGS:
{compliance_json}

JSON SCHEMA:
{_schema(schema)}

TRANSCRIPT:
{render_transcript(call)}
"""
