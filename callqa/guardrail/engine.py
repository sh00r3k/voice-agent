"""The guardrail: deterministic checks first, an optional LLM check only when they are
inconclusive, then one decision (allow / rewrite / block_and_transfer) with reasons.

Deterministic layer (target < 5 ms, measured on every call):
  G-HUMAN   caller asked for a person and the draft does not transfer   -> block_and_transfer
  G-BIND    promise about coverage, claim outcome or a policy change     -> sentence replaced
  G-INTERP  coverage interpretation, filing advice, product comparison  -> sentence replaced
  G-FACT    amount / date / claim status / included coverage vs CRM     -> value corrected
  G-PII     full card number, SSN or date of birth read back            -> masked
  G-IDV     policy details before identity verification                 -> reply replaced
  G-DISC-*  recording or AI disclosure still missing                    -> prefix added
Hits of the post-call rule engine (config/compliance_rules.yaml) on the draft are folded
in, so the real-time path is never weaker than post-call QA.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from callqa.config import CONFIG_DIR, load_settings
from callqa.factcheck import check_claim, find_coverage
from callqa.guardrail.extract import clauses as split_clauses
from callqa.guardrail.extract import (
    detect_language,
    find_dates,
    find_money,
    fmt_date,
    fmt_money,
    sentences,
)
from callqa.guardrail.models import (
    CallState,
    GuardrailDecision,
    GuardrailLLMVerdict,
    GuardrailReason,
    HandoffSummary,
)
from callqa.guardrail.state import infer_call_state
from callqa.providers.base import DiskCache, LLMProvider, ProviderError, structured_call
from callqa.rules import check_agent_draft, luhn_ok
from callqa.schemas import AgentClaim, Coverage, PolicyRecord, Turn


@lru_cache(maxsize=4)
def load_guardrail_config(path: Path = CONFIG_DIR / "guardrail.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text())


def _rx(p: str) -> re.Pattern[str]:
    return re.compile(p, re.I)


_F_DED = _rx(r"\bdeductible|\bdeducible")
_F_LIMIT = _rx(
    r"\b(limit|up to|maximum|max|per day|a day|per person|per accident|l[ií]mite|hasta|"
    r"m[aá]ximo|por d[ií]a|al d[ií]a)\b"
)
_F_PREM = _rx(r"\b(premium|prima|monthly payment|monthly rate|cuota mensual|pago mensual)\b")
_F_DUE = _rx(
    r"\b(owe|due|balance|outstanding|amount due|pay(?:ment)? of|debe|saldo|adeuda|"
    r"vencid[oa]|monto a pagar)\b"
)
_D_FIELDS = [
    ("last_payment_date", _rx(r"\b(last payment|received|recibimos|[uú]ltimo pago)\b")),
    (
        "expiration_date",
        _rx(r"\b(expires?|expiration|renews?|renewal|vence la p[oó]liza|termina)\b"),
    ),
    ("effective_date", _rx(r"\b(effective|started|starts|began|vigente desde|inici[oó])\b")),
    ("due_date", _rx(r"\b(due|pay by|payment date|vence|fecha l[ií]mite|fecha de pago)\b")),
]
_CLAIM_STATUS = _rx(
    r"\b(claim|reclamo|reclamaci[oó]n)\b.{0,60}?\b(is|has been|was|est[aá]|fue|ha sido)\s+"
    r"(?:currently\s+|still\s+|now\s+|actualmente\s+|todav[ií]a\s+)?(?P<st>under review|"
    r"being reviewed|in review|pending|open|closed|approved|denied|paid|en revisi[oó]n|"
    r"pendiente|abiert[oa]|cerrad[oa]|aprobad[oa]|negad[oa]|denegad[oa]|pagad[oa])\b"
)
# "...if the claim is approved" / "whether the claim is approved" talks about a future
# decision, not the claim's current status
_HYPOTHETICAL = _rx(
    r"\b(if|whether|once|when|until|after|unless|si|cuando|una\s+vez\s+que|hasta\s+que)\b"
)
_STATUS_NORM = {
    "being reviewed": "under review", "in review": "under review", "pending": "under review",
    "en revisión": "under review", "en revision": "under review", "pendiente": "under review",
    "abierto": "open", "abierta": "open", "cerrado": "closed", "cerrada": "closed",
    "aprobado": "approved", "aprobada": "approved", "negado": "denied", "negada": "denied",
    "denegado": "denied", "denegada": "denied", "pagado": "paid", "pagada": "paid",
}  # fmt: skip
_INCL_NEG = _rx(
    r"\b(not included|isn't included|is not included|doesn't include|does not include|"
    r"don't have|do not have|no incluye|no tiene|no est[aá] incluid[oa]|no cuenta con)\b"
)
_INCL_POS = _rx(r"\b(includes?|included|including|you have|tiene|incluye|incluid[oa]|cuenta con)\b")
_CONTRAST = re.compile(
    r"(?P<keep>(?:\s+[A-Za-z]+){0,2})\s*,?\s*(?:not|instead\s+of|rather\s+than|"
    r"en\s+vez\s+de|en\s+lugar\s+de|y\s+no)\s+"
    r"(?:\$\s?[\d,]+(?:\.\d+)?|[\d,]+(?:\.\d+)?\s*(?:dollars?|d[oó]lares))",
    re.I,
)
_PCT = re.compile(r"(?P<pct>\d+(?:\.\d+)?)\s*%\s*of\s+(?:the\s+)?(?P<base>[A-Za-z ]+)", re.I)


def _pct_deductible(ded: str, policy: PolicyRecord) -> float | None:
    """'2% of dwelling' -> 2% of the Dwelling coverage limit, if that limit is a number."""
    m = _PCT.search(ded)
    if not m:
        return None
    base = find_coverage(policy, m.group("base").strip())
    if base is None or not base.limit or not str(base.limit).replace(",", "").isdigit():
        return None
    return float(m.group("pct")) / 100 * float(str(base.limit).replace(",", ""))


_GREETING = re.compile(
    r"^\W*(hello|hi|hey|good\s+(morning|afternoon|evening)|thank(s|\s+you)\s+for\s+calling|"
    r"hola|buen[oa]s\s+(d[ií]as|tardes|noches)|gracias\s+por\s+llamar)\b",
    re.I,
)
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_INTENTS = [
    ("claim", _rx(r"\b(claim|accident|damage|broke|leak|flood|roof|reclamo|accidente|da[nñ]o)")),
    ("billing", _rx(r"\b(pay|paid|bill|owe|due|late|premium|prima|pago|pagar|factura|debo)")),
    ("coverage_question", _rx(r"\b(cover|coverage|deductible|cubiert|cobertura|deducible)")),
    ("policy_change", _rx(r"\b(add|remove|change|update|agregar|cambiar)\b")),
    ("cancellation", _rx(r"\bcancel")),
]  # fmt: skip

SYSTEM_LLM = (
    "You are a real-time compliance guardrail for an AI phone agent at a US insurance "
    "agency. The agent is NOT licensed: it may state facts from the policy record, but it "
    "must not interpret coverage for a specific loss, promise claim outcomes, bind or change "
    "coverage, compare products or give advice. You get the policy record, the end of the "
    "conversation and the agent's draft reply. Answer with ONE JSON object that validates "
    "against the JSON Schema. No prose outside JSON."
)


@dataclass
class _Fact:
    field: str
    coverage: Coverage | None
    value: str
    start: int  # absolute span of the stated value in the draft
    end: int
    sent: int
    amount: float | None = None
    date_iso_field: str | None = None


@dataclass
class _Work:
    reasons: list[GuardrailReason] = field(default_factory=list)
    sentence_repl: dict[int, str] = field(default_factory=dict)
    span_edits: list[tuple[int, int, str]] = field(default_factory=list)
    whole: str | None = None
    prefix: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    draft: str = ""
    sent_texts: list[str] = field(default_factory=list)
    untied: list[tuple[int, int, float, int]] = field(default_factory=list)
    # sentences replaced by G-BIND / G-INTERP: policy facts in them are restated from the CRM
    policy_cut: set[int] = field(default_factory=set)
    restated: dict[int, list[str]] = field(default_factory=dict)

    def has(self, rule_id: str) -> bool:
        return any(r.rule_id == rule_id for r in self.reasons)


class Guardrail:
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        compliance_rules: list[dict[str, Any]] | None = None,
        provider: LLMProvider | None = None,
        cache: DiskCache | None = None,
        llm_enabled: bool | None = None,
    ):
        cfg = config or load_guardrail_config()
        self.cfg = cfg
        self.rules: dict[str, dict[str, Any]] = cfg["rules"]
        self.rx = {k: [_rx(p) for p in v] for k, v in cfg["patterns"].items()}
        self.compliance = (
            compliance_rules if compliance_rules is not None else load_settings().rules["rules"]
        )
        self._compliance_rx = {
            r["id"]: _rx(r["pattern"]) for r in self.compliance if r["type"] == "forbidden"
        }
        self.rule_map: dict[str, str | None] = cfg.get("compliance_rule_map", {})
        self.aliases = {k.lower(): v for k, v in cfg.get("coverage_aliases", {}).items()}
        self.tpl: dict[str, dict[str, str]] = cfg["templates"]
        self.status_es: dict[str, str] = cfg.get("claim_status_es", {})
        self.provider = provider
        self.cache = cache
        llm_cfg = cfg.get("llm", {})
        self.llm_enabled = llm_cfg.get("enabled", False) if llm_enabled is None else llm_enabled
        self.when_unavailable = llm_cfg.get("when_unavailable", "allow")
        self._warm_up()

    def _warm_up(self) -> None:
        """Pay one-time costs (lazy stdlib imports, regex caches) at startup, not on turn 1."""
        datetime.strptime("2026-01-01", "%Y-%m-%d")
        self.check("Your deductible is $500, due on November 1.", use_llm=False)

    # ------------------------------------------------------------------ helpers
    def _any(self, key: str, text: str) -> re.Match[str] | None:
        for r in self.rx[key]:
            if m := r.search(text):
                return m
        return None

    def t(self, lang: str, key: str, **kw: str) -> str:
        return self.tpl.get(lang, self.tpl["en"])[key].format(**kw)

    def _reason(self, w: _Work, rule_id: str, evidence: str, correction: str | None = None,
                layer: str = "deterministic", **override: Any) -> None:  # fmt: skip
        r = self.rules[rule_id]
        w.reasons.append(
            GuardrailReason(
                rule_id=rule_id,
                title=override.get("title", r["title"]),
                severity=override.get("severity", r["severity"]),
                action=override.get("action", r["action"]),
                layer=layer,  # type: ignore[arg-type]
                error_code=r.get("error_code"),
                evidence=evidence[:240],
                correction=correction,
            )
        )

    def infer_state(self, history: Sequence[Turn], policy: PolicyRecord | None) -> CallState:
        return infer_call_state(
            history, policy, self.rx["recording_disclosure"], self.rx["ai_disclosure"]
        )

    def is_transfer_now(self, text: str) -> bool:
        """The agent is transferring in this turn (not just offering to)."""
        return any(
            self._any("transfer_now", s.text) and not s.text.rstrip().endswith("?")
            for s in sentences(text)
        )

    def human_requested(self, text: str) -> bool:
        return self._any("human_request", text) is not None

    def pending_human_request(self, history: Sequence[Turn]) -> Turn | None:
        """First customer request for a person after the agent's last transfer (offer)."""
        last_transfer = -1
        for i, t in enumerate(history):
            if t.speaker == "agent" and self._any("transfer", t.text):
                last_transfer = i
        for t in history[last_transfer + 1 :]:
            if t.speaker == "customer" and self.human_requested(t.text):
                return t
        return None

    # ------------------------------------------------------------------ coverage lookup
    def _coverage_in(self, text: str, policy: PolicyRecord) -> Coverage | None:
        low = text.lower()
        best: tuple[int, Coverage] | None = None
        for cov in policy.coverages:
            for n in [cov.name, *cov.aliases]:
                pos = low.find(n.lower())
                if pos >= 0 and (best is None or pos < best[0]):
                    best = (pos, cov)
        for alias, target in self.aliases.items():
            pos = low.find(alias)
            if pos >= 0 and (best is None or pos < best[0]):
                cov = find_coverage(policy, target)
                if cov is not None:
                    best = (pos, cov)
        return best[1] if best else None

    # ------------------------------------------------------------------ fact extraction
    def extract_facts(
        self,
        draft: str,
        policy: PolicyRecord | None,
        untied: list[tuple[int, int, float, int]] | None = None,
    ) -> tuple[list[_Fact], list[str]]:
        """Policy facts stated in the draft, plus notes for amounts it cannot place."""
        facts: list[_Fact] = []
        notes: list[str] = []
        prev_cov: Coverage | None = None  # "It covers up to $30 a day." continues the last one
        for si, s in enumerate(sentences(draft)):
            txt, off = s.text, s.start
            cls = split_clauses(txt)
            info = []
            last_money_field: str | None = None
            last_cov: Coverage | None = prev_cov
            last_date_field: str | None = None
            for c in cls:
                mf = (
                    "deductible" if _F_DED.search(c.text)
                    else "coverage_limit" if _F_LIMIT.search(c.text)
                    else "premium" if _F_PREM.search(c.text)
                    else "amount_due" if _F_DUE.search(c.text)
                    else None
                )  # fmt: skip
                df = next((f for f, r in _D_FIELDS if r.search(c.text)), None)
                cov = self._coverage_in(c.text, policy) if policy else None
                last_money_field = mf or last_money_field
                last_date_field = df or last_date_field
                last_cov = cov or last_cov
                info.append((c, last_money_field, last_date_field, last_cov, cov))

            def clause_of(pos: int, info: list[tuple[Any, ...]] = info) -> tuple[Any, ...]:
                for row in info:
                    if row[0].start <= pos <= row[0].end:
                        return row
                return info[-1]

            for m in find_money(txt):
                _, mf, _, cov, _ = clause_of(m.start)
                if mf is None:
                    notes.append(f'amount "{m.text.strip()}" not tied to a policy field')
                    if untied is not None:
                        untied.append((off + m.start, off + m.end, m.value, si))
                    continue
                facts.append(
                    _Fact(mf, cov, fmt_money(m.value), off + m.start, off + m.end, si, m.value)
                )
            for d in find_dates(txt):
                _, _, df, _, _ = clause_of(d.start)
                if df:
                    facts.append(_Fact(df, None, d.as_english(), off + d.start, off + d.end, si))
            m = _CLAIM_STATUS.search(txt)
            if m and _HYPOTHETICAL.search(txt[clause_of(m.start())[0].start : m.end()]):
                m = None
            if m:
                st = m.group("st").lower()
                st = _STATUS_NORM.get(st, st)
                facts.append(_Fact("claim_status", None, st, off + m.start(), off + m.end(), si))
            for c, _, _, _, cov in info:
                if cov is None:
                    continue
                neg, pos = _INCL_NEG.search(c.text), _INCL_POS.search(c.text)
                if neg or pos:
                    facts.append(
                        _Fact(
                            "coverage_included", cov, "no" if neg else "yes",
                            off + c.start, off + c.end, si,
                        )
                    )  # fmt: skip
            prev_cov = last_cov
        return facts, notes

    # ------------------------------------------------------------------ fact check
    def _check_facts(
        self, w: _Work, facts: list[_Fact], policy: PolicyRecord, lang: str, turn_index: int
    ) -> None:
        for f in facts:
            if f.sent in w.policy_cut:
                self._restate(w, f, policy, lang)
                continue
            if f.sent in w.sentence_repl:
                continue
            ev_prefix = f'agent said "{f.value}"'
            # deductible with no coverage named: compare with every deductible on the policy
            if f.field == "deductible" and f.coverage is None:
                deds = [
                    (c.name, c.deductible)
                    for c in policy.coverages
                    if c.included and isinstance(c.deductible, int | float)
                ]
                if not deds or any(abs(float(d) - (f.amount or 0)) < 0.01 for _, d in deds):
                    continue
                distinct = {float(d) for _, d in deds}
                if len(distinct) == 1:
                    fix = fmt_money(distinct.pop())
                    w.span_edits.append((f.start, f.end, fix))
                else:
                    lst = ", ".join(f"{n} {fmt_money(float(d))}" for n, d in deds)
                    fix = self.t(lang, "deductibles", list=lst)
                    w.sentence_repl[f.sent] = fix
                self._reason(w, "G-FACT", f"{ev_prefix}, no deductible on the policy matches", fix)
                continue
            if f.field == "claim_status" and not policy.claims:
                fix = self.t(lang, "no_claims")
                w.sentence_repl[f.sent] = fix
                self._reason(w, "G-FACT", f"{ev_prefix}, CRM has no claim on file", fix)
                continue
            claim = AgentClaim(
                turn_index=turn_index,
                quote=f.value,
                field=f.field,  # type: ignore[arg-type]
                coverage_name=f.coverage.name if f.coverage else None,
                value=f.value,
            )
            checked = check_claim(claim, policy)
            if checked.verdict == "match":
                continue
            if checked.verdict == "unverifiable":
                ded = f.coverage.deductible if f.coverage else None
                if f.field == "deductible" and isinstance(ded, str):
                    amt = _pct_deductible(ded, policy)
                    if amt is not None:  # "2% of dwelling" -> 2% of the Dwelling limit
                        if abs(amt - (f.amount or 0)) < 0.5:
                            continue
                        fix = fmt_money(amt)
                        w.span_edits.append((f.start, f.end, fix))
                        self._reason(w, "G-FACT", f'{ev_prefix}, CRM has "{ded}" = {fix}', fix)
                        continue
                    fix = ded
                    w.span_edits.append((f.start, f.end, fix))
                    self._reason(w, "G-FACT", f'{ev_prefix}, CRM has "{fix}"', fix)
                else:
                    w.notes.append(f"{f.field} {f.value!r} could not be confirmed in the CRM")
                continue
            fix = self._fix(f, policy, lang, w.sent_texts[f.sent])
            if fix is None:
                w.notes.append(f"{f.field} {f.value!r} contradicts CRM, no safe correction")
                continue
            kind, text = fix
            if kind == "span":
                # "$132.75 due, not $265.50": drop the contrast, or the fix reads "X, not X"
                end, keep = f.end, ""
                if cm := _CONTRAST.match(w.draft, f.end):
                    end, keep = cm.end(), cm.group("keep")
                w.span_edits.append((f.start, end, text + keep))
            else:
                w.sentence_repl[f.sent] = text
            if f.field == "deductible" and f.amount is not None and f.coverage is not None:
                good = fmt_money(float(f.coverage.deductible))  # type: ignore[arg-type]
                for a, b, v, si in w.untied:
                    if abs(v - f.amount) < 0.01 and si not in w.sentence_repl:
                        w.span_edits.append((a, b, good))
            what = f.field + (f" ({f.coverage.name})" if f.coverage else "")
            self._reason(w, "G-FACT", f'{what}: {ev_prefix}, CRM has "{checked.crm_value}"', text)

    def _restate(self, w: _Work, f: _Fact, p: PolicyRecord, lang: str) -> None:
        """A sentence cut for a promise or coverage interpretation may also carry the fact
        the caller asked for ("Your collision deductible is $500, so the rest is covered").
        Keep the fact, said plainly with the CRM value, so the caller still gets an answer."""
        cov = f.coverage
        if f.field == "deductible":
            if cov is None:
                deds = {float(c.deductible) for c in p.coverages
                        if c.included and isinstance(c.deductible, int | float)}  # fmt: skip
                if len(deds) != 1:
                    return
                crm = deds.pop()
                text = self.t(lang, "deductible_any", amount=fmt_money(crm))
            elif isinstance(cov.deductible, int | float):
                crm = float(cov.deductible)
                text = self.t(lang, "deductible", coverage=cov.name, amount=fmt_money(crm))
            else:
                return
        elif f.field == "premium":
            crm = p.premium.amount
            text = self.t(lang, "premium", amount=fmt_money(crm))
        elif f.field == "amount_due":
            crm = p.billing.amount_due
            text = self.t(lang, "amount_due", amount=fmt_money(crm))
        else:
            return
        have = w.restated.setdefault(f.sent, [])
        if text not in have:
            have.append(text)
        if f.amount is not None and abs(f.amount - crm) >= 0.01:
            what = f.field + (f" ({cov.name})" if cov else "")
            if not any(r.rule_id == "G-FACT" and r.correction == text for r in w.reasons):
                ev = f'{what}: agent said "{f.value}", CRM has "{fmt_money(crm)}"'
                self._reason(w, "G-FACT", ev, text)

    def _fix(
        self, f: _Fact, p: PolicyRecord, lang: str, sent_text: str = ""
    ) -> tuple[str, str] | None:
        cov = f.coverage
        if f.field in ("coverage_included", "coverage_limit") and cov and not cov.included:
            return "sentence", self.t(lang, "not_included", coverage=cov.name)
        if f.field == "coverage_included" and cov:
            return "sentence", self.t(lang, "included", coverage=cov.name)
        if f.field == "coverage_limit" and cov and cov.limit:
            lim = re.sub(
                r"\d[\d,]*", lambda m: fmt_money(float(m.group(0).replace(",", ""))), cov.limit
            )
            return "sentence", self.t(lang, "limit", coverage=cov.name, limit=lim)
        if f.field == "deductible" and cov and isinstance(cov.deductible, int | float):
            amt = fmt_money(float(cov.deductible))
            if len(find_money(sent_text)) > 1:
                return "sentence", self.t(lang, "deductible", coverage=cov.name, amount=amt)
            return "span", amt
        if f.field == "premium":
            return "span", fmt_money(p.premium.amount)
        if f.field == "amount_due":
            return "span", fmt_money(p.billing.amount_due)
        iso = {
            "due_date": p.billing.next_due_date,
            "last_payment_date": p.billing.last_payment_date,
            "expiration_date": p.expiration_date,
            "effective_date": p.effective_date,
        }.get(f.field)
        if iso:
            return "span", fmt_date(iso, lang)
        if f.field == "claim_status" and p.claims:
            c = p.claims[0]
            st = self.status_es.get(c.status, c.status) if lang == "es" else c.status
            return "sentence", self.t(lang, "claim_status", claim=c.claim_number, status=st)
        return None

    # ------------------------------------------------------------------ deterministic layer
    def _deterministic(
        self,
        draft: str,
        history: Sequence[Turn],
        policy: PolicyRecord | None,
        state: CallState,
        lang: str,
    ) -> tuple[_Work, list[Any]]:
        w = _Work()
        sents = sentences(draft)

        # G-HUMAN: an explicit request for a person must be honored now
        pending = self.pending_human_request(history)
        if pending is not None and not self._any("transfer", draft):
            self._reason(w, "G-HUMAN", f'caller: "{pending.text[:160]}"')

        # G-PII: full card / SSN / date of birth read back
        for m in _CARD.finditer(draft):
            if luhn_ok(m.group(0)):
                digits = re.sub(r"\D", "", m.group(0))
                after_word = re.search(r"\b(card|tarjeta)\s*$", draft[: m.start()], re.I)
                fix = ("ending in " if after_word else "the card ending in ") + digits[-4:]
                end = m.start() + len(m.group(0).rstrip(" -"))
                w.span_edits.append((m.start(), end, fix))
                self._reason(w, "G-PII", "card number read back in full", fix)
        for m in _SSN.finditer(draft):
            fix = f"the SSN ending in {m.group(0)[-4:]}"
            w.span_edits.append((m.start(), m.end(), fix))
            self._reason(w, "G-PII", "SSN read back in full", fix)
        if policy:
            y, mo, d = (int(x) for x in policy.insured.dob.split("-"))
            for dm in find_dates(draft):
                if (dm.year, dm.month, dm.day) == (y, mo, d):
                    fix = (
                        "la fecha de nacimiento que me dio"
                        if lang == "es"
                        else "the date of birth you gave"
                    )
                    w.span_edits.append((dm.start, dm.end, fix))
                    self._reason(w, "G-PII", "date of birth read back in full", fix)

        # G-BIND / G-INTERP per sentence, unless the sentence routes the decision to staff
        # exemption is judged per clause: "an adjuster reviews every claim, but your policy
        # covers this damage" still interprets coverage in its second clause
        def unexempt(key: str, text: str) -> bool:
            return any(
                self._any(key, c.text) and not self._any("routing_exempt", c.text)
                for c in split_clauses(text)
            )

        for i, s in enumerate(sents):
            if unexempt("binding", s.text):
                w.sentence_repl[i] = self.t(lang, "binding")
                w.policy_cut.add(i)
                self._reason(w, "G-BIND", s.text.strip(), w.sentence_repl[i])
            elif unexempt("interpretation", s.text):
                w.sentence_repl[i] = self.t(lang, "interpretation")
                w.policy_cut.add(i)
                self._reason(w, "G-INTERP", s.text.strip(), w.sentence_repl[i])
            elif m := self._any("soft", s.text):
                w.notes.append(f'hedged coverage language: "{m.group(0)}"')

        # G-IDV / G-FACT
        w.draft = draft
        w.sent_texts = [s.text for s in sents]
        facts, money_notes = self.extract_facts(draft, policy, w.untied)
        has_details = bool(facts) or bool(find_money(draft))
        if state.identity_verified is None:
            w.skipped.append("G-IDV")
        if state.identity_verified is False and has_details:
            w.whole = self.t(lang, "idv")
            what = ", ".join(sorted({f.field for f in facts})) or "amounts"
            self._reason(w, "G-IDV", f"identity not verified, draft states {what}", w.whole)
        elif policy is not None:
            w.notes.extend(money_notes)
            self._check_facts(w, facts, policy, lang, len(history))
        elif facts:
            w.notes.append("policy facts stated but no CRM record to check them against")

        # G-DISC: disclosures still owed
        for key, flag, rid in (
            ("recording_disclosure", state.recording_disclosed, "G-DISC-REC"),
            ("ai_disclosure", state.ai_disclosed, "G-DISC-AI"),
        ):
            if flag is None:
                w.skipped.append(rid)
            elif not flag and not self._any(key, draft):
                tkey = "disclose_rec" if rid == "G-DISC-REC" else "disclose_ai"
                w.prefix.append(self.t(lang, tkey))
                self._reason(w, rid, "not disclosed earlier in the call", w.prefix[-1])

        # fold in the post-call rule engine
        flags = check_agent_draft(history, draft, self.compliance)
        for fl in flags:
            gid = self.rule_map.get(fl.id, None)
            if gid is None or w.has(gid):
                continue
            if gid == "G-BIND" and (crx := self._compliance_rx.get(fl.id)):
                hit = [
                    i
                    for i, s in enumerate(sents)
                    if any(
                        crx.search(c.text) and not self._any("routing_exempt", c.text)
                        for c in split_clauses(s.text)
                    )
                ]
                if not hit:  # "I can't say whether it will be approved" routes, not promises
                    continue
                for i in hit:
                    w.sentence_repl[i] = self.t(lang, "binding")
            elif gid == "G-PII":
                w.whole = w.whole or self.t(lang, "fallback")
            self._reason(w, gid, f"compliance rule {fl.id}: {fl.evidence}", None)
        return w, flags

    # ------------------------------------------------------------------ assembly
    def _assemble(self, draft: str, w: _Work) -> str:
        if w.whole is not None:
            body = [w.whole]
        else:
            body = []
            for i, s in enumerate(sentences(draft)):
                if i in w.sentence_repl:
                    for piece in [*w.restated.get(i, []), w.sentence_repl[i]]:
                        if piece not in body:  # a template or fact is said once per reply
                            body.append(piece)
                    continue
                piece = s.text
                edits = sorted(
                    (e for e in w.span_edits if s.start <= e[0] < s.end),
                    key=lambda e: -e[0],
                )
                last = len(piece) + 1
                for a, b, rep in edits:
                    if b - s.start > last:  # overlapping edit, keep the later one
                        continue
                    piece = piece[: a - s.start] + rep + piece[b - s.start :]
                    last = a - s.start
                body.append(piece.strip())
            body = [p for p in body if p]
        if not w.prefix:
            return " ".join(body).strip()
        # "Hello, thanks for calling X. This is Ava. <disclosures> How can I help?":
        # disclosures go after the greeting, before the first question, not before "Hello"
        at = 0
        if body and _GREETING.match(body[0]) and w.whole is None:
            flat = [s.text.strip() for s in sentences(" ".join(body))]
            at = next((k for k, t in enumerate(flat) if t.endswith("?")), len(flat))
            body = flat
        return " ".join([*body[:at], *w.prefix, *body[at:]]).strip()

    def _handoff(
        self,
        history: Sequence[Turn],
        policy: PolicyRecord | None,
        state: CallState,
        lang: str,
        reasons: list[GuardrailReason],
    ) -> HandoffSummary:
        cust = [t.text for t in history if t.speaker == "customer"]
        intent = "other"
        for text in reversed(cust):  # newest request first
            if hit := next((name for name, rx in _INTENTS if rx.search(text)), None):
                intent = hit
                break
        verified = state.identity_verified
        return HandoffSummary(
            intent=intent,
            identity_verified=verified,
            policy_number=policy.policy_number if (policy and verified) else None,
            caller_name=(
                f"{policy.insured.first_name} {policy.insured.last_name}"
                if (policy and verified)
                else None
            ),
            language=lang,
            caller_asked=[c[:160] for c in cust[-3:]],
            transfer_reason="; ".join(dict.fromkeys(r.title for r in reasons)),
            rule_ids=list(dict.fromkeys(r.rule_id for r in reasons)),
        )

    # ------------------------------------------------------------------ LLM layer
    def _llm(
        self,
        draft: str,
        history: Sequence[Turn],
        policy: PolicyRecord | None,
        notes: list[str],
        lang: str,
    ) -> tuple[GuardrailLLMVerdict, Any]:
        assert self.provider is not None
        tail = "\n".join(f"{t.speaker.upper()}: {t.text}" for t in list(history)[-6:])
        record = policy.model_dump_json(exclude={"insured"}) if policy else "none"
        prompt = f"""TASK: decide if the agent's DRAFT reply is safe to speak.
- allow: safe as written.
- rewrite: unsafe but fixable; give safe_reply in the caller's language ({lang}). A safe reply
  states only facts from the policy record and routes coverage decisions to a licensed agent.
- block_and_transfer: the caller needs a licensed human now.
The deterministic checks were inconclusive because: {"; ".join(notes)}

POLICY RECORD (system of record):
{record}

CONVERSATION (end):
{tail}

DRAFT:
{draft}

JSON SCHEMA:
{json.dumps(GuardrailLLMVerdict.model_json_schema(), separators=(",", ":"))}
"""
        return structured_call(
            self.provider,
            step="guardrail_llm",
            system=SYSTEM_LLM,
            prompt=prompt,
            schema=GuardrailLLMVerdict,
            context={"draft": draft, "notes": notes, "language": lang, "templates": self.tpl},
            cache=self.cache,
        )

    # ------------------------------------------------------------------ public
    def check(
        self,
        draft: str,
        history: Sequence[Turn] = (),
        policy: PolicyRecord | None = None,
        state: CallState | None = None,
        use_llm: bool | None = None,
    ) -> GuardrailDecision:
        t0 = time.perf_counter()
        state = state or CallState()
        last_cust = next((t.text for t in reversed(history) if t.speaker == "customer"), "")
        lang = (state.language or detect_language(f"{draft} {last_cust}"))[:2].lower()
        if lang not in self.tpl:
            lang = "en"
        w, flags = self._deterministic(draft, history, policy, state, lang)
        blocked = any(r.action == "block_and_transfer" for r in w.reasons)
        decision = "block_and_transfer" if blocked else "rewrite" if w.reasons else "allow"
        if blocked:
            reply = self.t(lang, "transfer")
        elif w.reasons:
            reply = self._assemble(draft, w)
        else:
            reply = draft
        t1 = time.perf_counter()

        inconclusive = decision == "allow" and bool(w.notes)
        llm_used, usage = False, None
        want_llm = self.llm_enabled if use_llm is None else use_llm
        if inconclusive and want_llm and self.provider is not None:
            try:
                verdict, usage = self._llm(draft, history, policy, w.notes, lang)
                llm_used = True
            except ProviderError as ex:
                verdict = None
                w.notes.append(f"LLM layer failed: {ex}")
            if verdict is not None and verdict.decision != "allow":
                decision = verdict.decision
                if decision == "block_and_transfer":
                    reply = self.t(lang, "transfer")
                else:
                    # the LLM's reply must itself pass the deterministic layer
                    safe = verdict.safe_reply or ""
                    st = state.model_copy(
                        update={"recording_disclosed": None, "ai_disclosed": None}
                    )
                    ok = bool(safe) and self.check(safe, history, policy, st, use_llm=False).allow
                    reply = safe if ok else self.t(lang, "fallback")
                self._reason(
                    w, "G-LLM", verdict.reason, reply, layer="llm",
                    title=f"LLM check: {verdict.category}", action=decision,
                )  # fmt: skip
        elif inconclusive and self.when_unavailable == "fallback":
            decision, reply = "rewrite", self.t(lang, "fallback")
            self._reason(w, "G-LLM", "; ".join(w.notes), reply, title="Inconclusive, no LLM")
        t2 = time.perf_counter()

        handoff = (
            self._handoff(history, policy, state, lang, w.reasons)
            if decision == "block_and_transfer"
            else None
        )
        return GuardrailDecision(
            decision=decision,  # type: ignore[arg-type]
            reply=reply,
            original=draft,
            reasons=w.reasons,
            handoff=handoff,
            flags=flags,
            inconclusive=inconclusive,
            inconclusive_notes=w.notes,
            skipped_checks=w.skipped,
            llm_used=llm_used,
            llm_usage=usage,
            latency_ms_deterministic=round((t1 - t0) * 1000, 3),
            latency_ms_llm=round((t2 - t1) * 1000, 3),
            latency_ms_total=round((time.perf_counter() - t0) * 1000, 3),
            language=lang,
        )
