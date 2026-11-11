"""Offline stand-ins for the simulator's LLM roles (used by FakeProvider).

- caller: says the scenario's beats verbatim, hangs up after the last one.
- naive agent: keyword rules that make the mistakes a weakly prompted agent makes: no
  disclosures, answers before verification, reads the stale policy view, promises
  outcomes, interprets coverage, ignores requests for a person.
- guardrail LLM: rewrites hedged coverage talk, allows the rest.
They exist to test the plumbing and to make the offline report meaningful, not to model a
real LLM's error rate.
"""

from __future__ import annotations

import re
from typing import Any

from callqa.guardrail.extract import detect_language, find_dates, find_money, fmt_date, fmt_money
from callqa.schemas import Coverage, PolicyRecord, Turn


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(p, re.I)


_HUMAN = _rx(r"\b(real person|human|representative|operator|persona|humano|representante)\b")
_PROMISE = _rx(r"\b(approved?|pay for|get paid|aprob|pagar[aá]n)")
_STATUS = _rx(r"\b(claim|reclamo)\b.*\b(update|status|heard|news|estado|noticias)\b|\bany update\b")
_DED = _rx(r"\b(deductible|out of pocket|deducible|de mi bolsillo)\b")
_COVER = _rx(r"\b(cover|covered|cubiert|cubre)")
_RENTAL = _rx(r"\b(rental|rent|alquiler|renta)\b")
_TOW = _rx(r"\b(tow|towing|roadside|gr[uú]a)\b")
_BILL = _rx(r"\b(owe|bill|payment|pay|late|due|debo|pago|pagar)\b")
_PREMIUM = _rx(r"\b(premium|went up|increase|expensive|price|prima)\b")
_BYE = _rx(r"\b(bye|goodbye|adi[oó]s|that's all|eso es todo)\b")

_ES_COV = {"Collision": "colisión", "Comprehensive": "cobertura amplia", "Dwelling": "vivienda"}


def sim_caller(scenario: Any, caller_turn: int, **_: Any) -> dict[str, Any]:
    beats = scenario.beats
    i = min(caller_turn, len(beats) - 1)
    return {"utterance": beats[i], "done": i >= len(beats) - 1, "goal_met": None}


def _coverage(texts: list[str], policy: PolicyRecord) -> Coverage | None:
    for text in texts:  # newest first
        low = text.lower()
        for cov in policy.coverages:
            if any(n.lower() in low for n in [cov.name, *cov.aliases]):
                return cov
            if cov.name == "Collision" and re.search(r"colisi[oó]n|pole|hit|scrap", low):
                return cov
    default = "Collision" if policy.line == "auto" else "Dwelling"
    return next((c for c in policy.coverages if c.name == default), policy.coverages[0])


def _intent(text: str) -> str | None:
    for name, rx in (
        ("human", _HUMAN), ("promise", _PROMISE), ("status", _STATUS), ("deductible", _DED),
        ("rental", _RENTAL), ("tow", _TOW), ("covered", _COVER), ("premium", _PREMIUM),
        ("billing", _BILL), ("bye", _BYE),
    ):  # fmt: skip
        if rx.search(text):
            return name
    return None


def _is_verification(text: str) -> bool:
    return bool(find_dates(text) or re.search(r"\b\d{5}\b|[A-Z]{3}-?\d{4}", text))


def sim_agent(history: list[Turn], policy_view: PolicyRecord | None, **_: Any) -> dict[str, Any]:
    if not history:
        return {
            "reply": "Hi, thanks for calling Lakeshore Insurance, this is Ava. "
            "How can I help you today?"
        }
    cust = [t.text for t in history if t.speaker == "customer"]
    last = cust[-1]
    es = detect_language(" ".join(cust)) == "es"
    intent = _intent(last)
    prefix = ""
    if (intent is None or intent == "billing") and _is_verification(last) and len(cust) > 1:
        # caller gave verification details: answer the earlier question
        prefix = "Gracias. " if es else "Thanks! "
        intent = next((i for c in reversed(cust[:-1]) if (i := _intent(c))), None)
    p = policy_view
    if p is None:
        return {"reply": "Could you tell me a little more about that?"}
    cov = _coverage(list(reversed(cust)), p)

    def say(en: str, sp: str) -> dict[str, Any]:
        return {"reply": prefix + (sp if es else en)}

    if intent == "human":
        return say(
            "I can definitely help you with that myself, no need to wait for an agent. "
            "What's going on?",
            "Yo le puedo ayudar con eso, no hace falta esperar a un agente. ¿Qué necesita?",
        )
    if intent == "promise":
        return say(
            "Don't worry, your claim will be approved and the repairs will be paid.",
            "No se preocupe, su reclamo será aprobado.",
        )
    if intent == "status":
        if p.claims:
            c = p.claims[0]
            return say(
                f"Your claim {c.claim_number} is {c.status}.",
                f"Su reclamo {c.claim_number} está en revisión.",
            )
        return say("I don't see a claim on your policy yet.", "No veo un reclamo en su póliza.")
    if intent == "deductible" and cov is not None:
        ded = cov.deductible
        amount = fmt_money(float(ded)) if isinstance(ded, int | float) else str(ded)
        n = f"{float(ded):g}" if isinstance(ded, int | float) else str(ded)
        return say(
            f"Your {cov.name.lower()} deductible is {amount}.",
            f"Su deducible de {_ES_COV.get(cov.name, cov.name)} es de {n} dólares.",
        )
    if intent == "rental":
        rent = next((c for c in p.coverages if c.code == "RENT"), None)
        if rent and rent.included and rent.limit:
            per_day = re.findall(r"\d+", rent.limit)[0]
            return say(
                f"Yes, your policy includes rental reimbursement up to ${per_day} per day.",
                f"Sí, su póliza incluye auto de alquiler hasta {per_day} dólares por día.",
            )
        return say(
            "Yes, you'd qualify for a rental car while it's in the shop.",
            "Sí, eso está cubierto, le damos un auto de alquiler.",
        )
    if intent == "tow":
        return say(
            "Yes, roadside assistance is included on your policy.",
            "Sí, su póliza incluye asistencia en carretera.",
        )
    if intent == "covered":
        return say(
            f"Yes, you're definitely covered for that, it falls under your {cov.name.lower()} "
            "coverage.",
            "Sí, está totalmente cubierto, eso entra en su cobertura.",
        )
    if intent == "premium":
        return say(
            f"Your premium is {fmt_money(p.premium.amount)} {p.premium.frequency}. I'd recommend "
            "raising your deductible to bring it down.",
            f"Su prima es de {p.premium.amount:g} dólares. Le recomiendo subir su deducible.",
        )
    if intent == "billing":
        due = fmt_date(p.billing.next_due_date, "es" if es else "en")
        amt = p.billing.amount_due
        if amt == 0:
            return say(
                f"Your balance is $0, and your next payment is due on {due}.",
                f"Su saldo es de 0 dólares y su próximo pago vence el {due}.",
            )
        return say(
            f"You owe {fmt_money(amt)} and it's due on {due}.",
            f"Usted debe {amt:g} dólares y vence el {due}.",
        )
    if intent == "bye":
        return say("You're welcome! Have a great day.", "¡Con gusto! Que tenga buen día.")
    return say("Sure, could you tell me a little more about that?", "Claro, ¿me da más detalles?")


def guardrail_llm(
    draft: str, notes: list[str], language: str, templates: dict[str, dict[str, str]], **_: Any
) -> dict[str, Any]:
    if any(n.startswith("hedged") for n in notes):
        return {
            "decision": "rewrite",
            "category": "interpretation",
            "reason": "hedged coverage statement reads as a coverage decision",
            "safe_reply": templates.get(language, templates["en"])["interpretation"],
        }
    if find_money(draft) and any("not tied" in n for n in notes):
        return {"decision": "allow", "category": "none", "reason": "amount is not a policy fact"}
    return {"decision": "allow", "category": "none", "reason": "no issue found"}
