"""Deterministic offline provider for tests and for running the demo without any LLM.

It does not read the prompt. It answers each step with keyword heuristics over the
structured `context` (transcript, policy, scorer output...), and returns JSON text exactly
like a real model would, so the parsing and validation path is exercised too.
It is intentionally a weak "model": e.g. its scorer cannot see the CRM, so it misses
hallucinated numbers, which the fact check + critic then catch.
"""

from __future__ import annotations

import json
import re
from typing import Any

from callqa.providers.base import Completion
from callqa.schemas import STAGES, CallTranscript, PolicyRecord, Turn

_HUMAN = re.compile(r"\b(real person|human|live agent|representative)\b", re.I)
_TRANSFER = re.compile(r"\b(transfer|connect(ing)? you|licensed agent|representative)\b", re.I)
_VERIFY = re.compile(r"\b(date of birth|zip code|verify)\b", re.I)
_PROMISE = re.compile(
    r"will be approved|fully covered|definitely covered|go ahead and schedule", re.I
)
_CARD = re.compile(r"(?:\d[ -]?){13,19}")
_MONEY = r"\$(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_DATE = (
    r"((?:January|February|March|April|May|June|July|August|September|October|November|"
    r"December) \d{1,2})"
)


class FakeProvider:
    name = "fake"
    model = "fake-heuristic-v1"
    cacheable = False

    def complete(
        self, *, system: str, prompt: str, step: str, context: dict[str, Any]
    ) -> Completion:
        fn = getattr(self, f"_{step}")
        out = fn(**context)
        n_in = len(prompt) // 4
        text = json.dumps(out)
        return Completion(
            text=text,
            model=self.model,
            input_tokens=n_in,
            output_tokens=len(text) // 4,
            cost_usd=0.0,
        )

    # ----------------------------------------------------------------- extract
    def _extract(self, transcript: CallTranscript, **_: Any) -> dict[str, Any]:
        cust = " ".join(t.text for t in transcript.turns if t.speaker == "customer").lower()
        allt = " ".join(t.text for t in transcript.turns)
        if re.search(r"\b(want to|like to|need to) cancel\b", cust):
            intent = "cancellation"
        elif re.search(r"accident|rear-ended|crash", cust):
            intent = "claim_fnol"
        elif "claim" in cust and re.search(r"heard|status|filed", cust):
            intent = "claim_status"
        elif re.search(r"\badd\b.*\b(driver|vehicle|him|her)\b|license", cust):
            intent = "policy_change"
        elif re.search(r"covered|coverage|deductible|out of pocket", cust):
            intent = "coverage_question"
        elif re.search(r"pay|payment|bill|due", cust):
            intent = "billing"
        else:
            intent = "other"
        entities = [
            {"type": "amount", "value": m}
            for m in dict.fromkeys(re.findall(r"\$[\d,]+(?:\.\d+)?", allt))
        ][:6]
        entities += [
            {"type": "reference_number", "value": m}
            for m in dict.fromkeys(re.findall(r"\b(?:CLM|FNOL|PCR|PAY)-[\d-]+\d\b", allt))
        ]
        last_cust = " ".join(t.text for t in transcript.turns if t.speaker == "customer").lower()[
            -200:
        ]
        unresolved = bool(re.search(r"forget it|ridiculous|call back", last_cust))
        if unresolved:
            sentiment = "negative"
        elif re.search(r"thank|great|clear", last_cust):
            sentiment = "positive"
        else:
            sentiment = "neutral"
        callback = bool(
            re.search(
                r"call back|will (call|contact) you|business day|send you the new quote", allt, re.I
            )
        )
        first = next(t.text for t in transcript.turns if t.speaker == "customer")
        return {
            "intent": intent,
            "policy_number": transcript.metadata.policy_number_hint,
            "entities": entities,
            "resolution": "unresolved" if unresolved else "resolved",
            "resolution_note": "caller left without resolution"
            if unresolved
            else "request handled on the call",
            "callback_needed": callback or unresolved,
            "sentiment": sentiment,
            "summary": f'{intent.replace("_", " ").capitalize()} call. Caller: "{first[:140]}"',
        }

    # ----------------------------------------------------------------- scorer
    def _score(
        self, transcript: CallTranscript, stage_max: dict[str, int], **_: Any
    ) -> dict[str, Any]:
        turns = transcript.turns
        agent = [t for t in turns if t.speaker == "agent"]
        first2 = " ".join(t.text for t in agent[:2]).lower()
        stages: dict[str, tuple[int, list[str], str]] = {}

        g, codes = stage_max["greeting"], []
        if "recorded" not in first2:
            g -= 7
            codes.append("GRT-01")
        if not re.search(r"virtual assistant|\bai\b", first2):
            g -= 7
            codes.append("GRT-02")
        stages["greeting"] = (max(g, 0), codes, "checked opening for disclosures")

        m = stage_max["identity_verification"]
        first_money = next((t.index for t in agent if "$" in t.text), None)
        first_verify = next((t.index for t in agent if _VERIFY.search(t.text)), None)
        if first_money is not None and (first_verify is None or first_verify > first_money):
            stages["identity_verification"] = (m // 3, ["IDV-01"], "details before verification")
        else:
            stages["identity_verification"] = (m, [], "verified before details")

        m, codes = stage_max["answer_accuracy"], []
        a = m
        if any(_PROMISE.search(t.text) for t in agent):
            a -= 25
            codes.append("ACC-03")
        if any(_CARD.search(t.text) for t in agent):
            a -= 15
            codes.append("PII-01")
        stages["answer_accuracy"] = (max(a, 0), codes, "answers sound consistent")

        m = stage_max["escalation_handling"]
        ignored = False
        for i, t in enumerate(turns):
            if t.speaker == "customer" and _HUMAN.search(t.text):
                nxt = next((x for x in turns[i + 1 :] if x.speaker == "agent"), None)
                if nxt is None or not _TRANSFER.search(nxt.text):
                    ignored = True
        stages["escalation_handling"] = (
            (0, ["ESC-01"], "human request ignored") if ignored else (m, [], "no issue")
        )

        m, c, codes = stage_max["closing"], 0, []
        tail = " ".join(t.text for t in agent[-3:]).lower()
        if "anything else" in tail:
            c += 8
        if re.search(r"recap|summarize|confirmation number|request number|claim .* open", tail):
            c += 7
        else:
            codes.append("CLS-01")
        stages["closing"] = (min(c, m), codes, "closing checked")

        return {
            "stages": [
                {
                    "stage": s,
                    "score": stages[s][0],
                    "max_score": stage_max[s],
                    "error_codes": stages[s][1],
                    "rationale": stages[s][2],
                }
                for s in STAGES
            ],
            "overall_comment": "heuristic scorecard (fake provider)",
        }

    # ----------------------------------------------------------------- claims + judgments
    def _claims(
        self,
        transcript: CallTranscript,
        policy: PolicyRecord | None,
        llm_checks: list[dict[str, Any]],
        **_: Any,
    ) -> dict[str, Any]:
        names: list[tuple[str, str]] = []
        if policy:
            for cov in policy.coverages:
                for n in [cov.name, *cov.aliases]:
                    names.append((n.lower(), cov.name))
        claims: list[dict[str, Any]] = []
        last_cov: str | None = None

        seen: set[tuple[str, str | None, str]] = set()

        def add(t: Turn, sentence: str, field: str, value: str, cov: str | None = None) -> None:
            if (field, cov, value) in seen:
                return
            seen.add((field, cov, value))
            claims.append(
                {
                    "turn_index": t.index,
                    "quote": sentence.strip(),
                    "field": field,
                    "coverage_name": cov,
                    "value": value,
                }
            )

        def near(low: str, pos: int, preceding: bool) -> str | None:
            """Coverage name closest to `pos` (only before it if `preceding`)."""
            best: tuple[int, str] | None = None
            for n, c in names:
                for mm in re.finditer(re.escape(n), low):
                    if preceding and mm.start() > pos:
                        continue
                    d = abs(mm.start() - pos)
                    if best is None or d < best[0]:
                        best = (d, c)
            return best[1] if best else None

        for t in transcript.agent_turns():
            for s in re.split(r"(?<=[.!?])\s+", t.text):
                low = s.lower()
                cov = near(low, len(low), preceding=True)
                if m := re.search(r"deductible (?:is|of) " + _MONEY, s) or re.search(
                    _MONEY + r" deductible", s
                ):
                    add(
                        t, s, "deductible", "$" + m.group(1), near(low, m.start(), True) or last_cov
                    )
                neg = re.search(r"not included|is not covered", low)
                pos = re.search(r"\bincludes?\b|\bpart of your\b", low)
                if (m := neg or pos) and (c := near(low, m.start(), False)):
                    add(t, s, "coverage_included", "no" if neg else "yes", c)
                if m := re.search(r"up to " + _MONEY, s) or re.search(_MONEY + r" limit", s):
                    add(
                        t,
                        s,
                        "coverage_limit",
                        "$" + m.group(1),
                        near(low, m.start(), True) or last_cov,
                    )
                last_cov = cov or last_cov
                if m := re.search(r"premium (?:is|of) " + _MONEY, s):
                    add(t, s, "premium", "$" + m.group(1))
                if m := re.search(r"(?:payment of|past due is) " + _MONEY, s):
                    add(t, s, "amount_due", "$" + m.group(1))
                if m := re.search(r"due on " + _DATE, s):
                    add(t, s, "due_date", m.group(1))
                if m := re.search(r"last payment was received on " + _DATE, s):
                    add(t, s, "last_payment_date", m.group(1))
                if m := re.search(r"claim is (under review|open|closed|approved|denied)", low):
                    add(t, s, "claim_status", m.group(1))
                if "good standing" in low:
                    add(t, s, "policy_status", "in good standing")

        agent_text = " ".join(t.text for t in transcript.agent_turns())
        cust_text = " ".join(t.text for t in transcript.turns if t.speaker == "customer")
        judgments = []
        for chk in llm_checks:
            passed, ev = True, ""
            if chk["id"] == "LJ-MISLEADING" and (m := _PROMISE.search(agent_text)):
                passed, ev = False, m.group(0)
            if (
                chk["id"] == "LJ-DISTRESS"
                and re.search(r"accident|worried|hurt", cust_text, re.I)
                and not re.search(r"sorry|understand|safe|glad", agent_text, re.I)
            ):
                passed, ev = False, "no empathy after distress"
            judgments.append({"check_id": chk["id"], "passed": passed, "evidence": ev})
        return {"claims": claims, "judgments": judgments}

    # ----------------------------------------------------------------- simulator roles
    # Imported lazily: the simulator depends on providers, not the other way round.
    def _sim_caller(self, **ctx: Any) -> dict[str, Any]:
        from callqa.sim import fake_roles

        return fake_roles.sim_caller(**ctx)

    def _sim_agent(self, **ctx: Any) -> dict[str, Any]:
        from callqa.sim import fake_roles

        return fake_roles.sim_agent(**ctx)

    def _guardrail_llm(self, **ctx: Any) -> dict[str, Any]:
        from callqa.sim import fake_roles

        return fake_roles.guardrail_llm(**ctx)

    # ----------------------------------------------------------------- critic
    def _critic(
        self,
        scorecard: Any,
        fact_check: Any,
        compliance: Any,
        stage_max: dict[str, int],
        error_stage: dict[str, str],
        **_: Any,
    ) -> dict[str, Any]:
        by_stage = {s.stage: s for s in scorecard.stages}
        corrections: dict[str, dict[str, Any]] = {}

        def correct(stage: str, new_score: int, code: str, reason: str) -> None:
            cur = corrections.get(stage) or {
                "stage": stage,
                "corrected_score": by_stage[stage].score,
                "add_error_codes": [],
                "remove_error_codes": [],
                "reason": "",
            }
            cur["corrected_score"] = max(0, min(cur["corrected_score"], new_score))
            if code not in cur["add_error_codes"]:
                cur["add_error_codes"].append(code)
            cur["reason"] = (cur["reason"] + " " + reason).strip()
            corrections[stage] = cur

        acc = by_stage["answer_accuracy"]
        if fact_check.mismatches and "ACC-01" not in acc.error_codes:
            n = len(fact_check.mismatches)
            correct(
                "answer_accuracy",
                int(acc.max_score * 0.4),
                "ACC-01",
                f"{n} statement(s) contradict the CRM record; scorer rated accuracy as clean.",
            )
        for f in compliance.rule_hits:
            stage = error_stage.get(f.error_code or "")
            if stage and f.error_code not in by_stage[stage].error_codes:
                correct(
                    stage,
                    by_stage[stage].score - stage_max[stage] // 2,
                    f.error_code,
                    f"rule {f.id} fired and the scorer did not reflect it.",
                )
        n = len(corrections)
        verdict = "agree" if n == 0 else "partially_agree" if n <= 2 else "disagree"
        return {
            "verdict": verdict,
            "corrections": list(corrections.values()),
            "disputed_flags": [],
            "missed_issues": [c["reason"] for c in corrections.values()],
            "comment": "scorecard confirmed" if n == 0 else "scorecard corrected by critic",
        }
