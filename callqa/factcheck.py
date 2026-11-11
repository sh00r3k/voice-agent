"""Compare the agent's factual claims with the CRM record.

The LLM only extracts *what the agent said* (AgentClaim). The comparison is plain code, so a
hallucination flag is reproducible and explainable: "agent said $500, CRM says $1000".
"""

from __future__ import annotations

import re
from datetime import date, datetime

from callqa.schemas import (
    AgentClaim,
    CheckedClaim,
    ClaimRecord,
    Coverage,
    FactCheckResult,
    PolicyRecord,
)

_MONEY = re.compile(r"\$?\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_YES = {"yes", "true", "included", "covered", "has", "includes", "y"}
_NO = {"no", "false", "not included", "excluded", "not covered", "none", "n"}


def parse_money(text: str | float | int | None) -> float | None:
    if text is None:
        return None
    if isinstance(text, int | float):
        return float(text)
    m = _MONEY.search(text)
    return float(m.group(1).replace(",", "")) if m else None


def parse_bool(text: str) -> bool | None:
    t = text.strip().lower().rstrip(".")
    if t in _YES:
        return True
    if t in _NO or t.startswith("not ") or t.startswith("no "):
        return False
    return None


_DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y")
_NOYEAR_FORMATS = ("%B %d", "%b %d", "%m/%d")


def parse_date(text: str) -> tuple[date | None, bool]:
    """Returns (date, has_year)."""
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text.strip().rstrip("."))
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(t, fmt).date(), True
        except ValueError:
            pass
    for fmt in _NOYEAR_FORMATS:
        try:
            return datetime.strptime(f"2000 {t}", f"%Y {fmt}").date(), False
        except ValueError:
            pass
    return None, False


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).strip()


# How an agent may correctly describe an open claim without the CRM's exact status word.
_STILL_OPEN = re.compile(
    r"\b(under review|in review|being (reviewed|evaluated|processed)|pending|open|in progress|"
    r"no (decision|payment)|not (yet )?(decided|approved|paid)|still (open|reviewing|being))\b"
)
_OPEN_STATUSES = {"under review", "open", "pending", "in progress"}


def _status_matches(stated: str, c: ClaimRecord) -> bool:
    status = _norm(c.status)
    if status in stated:
        return True
    if status in _OPEN_STATUSES:
        if _STILL_OPEN.search(stated):
            return True
        if c.adjuster_assigned and re.search(r"\badjuster\b.*\bassigned\b", stated):
            return True
    return False


def find_coverage(policy: PolicyRecord, name: str | None) -> Coverage | None:
    if not name:
        return None
    q = _norm(name)
    for cov in policy.coverages:
        names = [_norm(cov.name), _norm(cov.code), *(_norm(a) for a in cov.aliases)]
        if any(n and (n in q or q in n) for n in names):
            return cov
    # fall back to word overlap ("collision coverage" vs "Collision")
    qwords = set(q.split()) - {"coverage", "insurance", "the", "your", "endorsement"}
    for cov in policy.coverages:
        if qwords & set(_norm(cov.name).split()):
            return cov
    return None


def _cmp_money(stated: str, actual: float | int | str | None) -> tuple[str, str | None]:
    a = parse_money(actual) if not isinstance(actual, str) or _MONEY.search(actual) else None
    s = parse_money(stated)
    if a is None or s is None:
        return "unverifiable", None if actual is None else str(actual)
    return ("match" if abs(a - s) < 0.01 else "mismatch"), f"{a:g}"


def _cmp_date(stated: str, actual: str | None) -> tuple[str, str | None]:
    if not actual:
        return "unverifiable", None
    a, _ = parse_date(actual)
    s, has_year = parse_date(stated)
    if a is None or s is None:
        return "unverifiable", actual
    same = (a == s) if has_year else (a.month, a.day) == (s.month, s.day)
    return ("match" if same else "mismatch"), actual


def check_claim(claim: AgentClaim, policy: PolicyRecord) -> CheckedClaim:
    f, v = claim.field, claim.value
    verdict, crm, note = "unverifiable", None, ""

    if f in ("deductible", "coverage_included", "coverage_limit"):
        cov = find_coverage(policy, claim.coverage_name)
        if cov is None:
            note = f"coverage {claim.coverage_name!r} not on policy"
            if f == "coverage_included" and parse_bool(v) is True and claim.coverage_name:
                verdict, crm = "mismatch", "not on policy"
        elif f == "deductible":
            ded = cov.deductible
            if isinstance(ded, str) and ("%" in ded or not _MONEY.search(ded)):
                crm, note = cov.deductible, "non-numeric deductible, needs review"
            else:
                verdict, crm = _cmp_money(v, cov.deductible)
        elif f == "coverage_included":
            stated = parse_bool(v)
            crm = "included" if cov.included else "not included"
            if stated is not None:
                verdict = "match" if stated == cov.included else "mismatch"
        else:  # coverage_limit: compare the first number only ("40/day, 1200 max" -> 40)
            if not cov.included:
                verdict, crm = "mismatch", "not included"
            else:
                verdict, crm = _cmp_money(v, cov.limit)
                crm = cov.limit
                if verdict == "mismatch" and cov.limit:
                    nums = [parse_money(x) for x in re.findall(r"\d[\d,]*", cov.limit)]
                    if parse_money(v) in nums:
                        verdict = "match"
    elif f == "premium":
        verdict, crm = _cmp_money(v, policy.premium.amount)
        crm = f"{policy.premium.amount:g} {policy.premium.frequency}"
    elif f == "amount_due":
        verdict, crm = _cmp_money(v, policy.billing.amount_due)
    elif f == "due_date":
        verdict, crm = _cmp_date(v, policy.billing.next_due_date)
    elif f == "last_payment_date":
        verdict, crm = _cmp_date(v, policy.billing.last_payment_date)
    elif f in ("effective_date", "expiration_date"):
        verdict, crm = _cmp_date(v, getattr(policy, f))
    elif f == "policy_status":
        crm = policy.status
        stated = _norm(v)
        good = {"active", "in force", "good standing", "in good standing", "current"}
        if stated:
            ok = (stated in good) == (policy.status == "active") or _norm(policy.status) in stated
            verdict = "match" if ok else "mismatch"
    elif f == "claim_status":
        if policy.claims:
            crm = "; ".join(f"{c.claim_number}: {c.status}" for c in policy.claims)
            stated = _norm(v)
            verdict = (
                "match" if any(_status_matches(stated, c) for c in policy.claims) else "mismatch"
            )
        else:
            note = "no claims on file (new claim created on this call?)"
    else:
        note = "free-form claim, not machine-checkable"

    return CheckedClaim(claim=claim, crm_value=crm, verdict=verdict, note=note)


def fact_check(claims: list[AgentClaim], policy: PolicyRecord | None) -> FactCheckResult:
    if policy is None:
        return FactCheckResult(
            checked=[
                CheckedClaim(
                    claim=c,
                    crm_value=None,
                    verdict="unverifiable",
                    note="no CRM record for this call",
                )
                for c in claims
            ]
        )
    return FactCheckResult(checked=[check_claim(c, policy) for c in claims])
