"""The QA pipeline: extract -> score -> fact check -> compliance -> critic -> triage.

LLM calls per analyzed call: 4 (extract, score, claims+judgments, critic). Fact check,
rule engine and triage are deterministic code.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from callqa import prompts
from callqa.config import MockCRM, Settings, load_settings
from callqa.factcheck import fact_check as run_fact_check
from callqa.providers import DiskCache, LLMProvider, structured_call
from callqa.rules import run_rules
from callqa.schemas import (
    SEVERITY_ORDER,
    CallRecord,
    CallResult,
    CallTranscript,
    ClaimsAndJudgments,
    ComplianceResult,
    CostSummary,
    CriticReview,
    FactCheckResult,
    Flag,
    LLMUsage,
    Scorecard,
    StageScore,
)
from callqa.triage import decide

log = logging.getLogger("callqa")


class Pipeline:
    def __init__(
        self,
        provider: LLMProvider,
        crm: MockCRM | None = None,
        settings: Settings | None = None,
        cache: DiskCache | None = None,
    ):
        self.provider = provider
        self.crm = crm or MockCRM()
        self.s = settings or load_settings()
        self.cache = cache if cache is not None else DiskCache()

    # ------------------------------------------------------------------ helpers
    def _call(
        self,
        step: str,
        prompt: str,
        schema: Any,
        usages: list[LLMUsage],
        ctx: dict[str, Any],
        post_validate: Any = None,
    ) -> Any:
        obj, usage = structured_call(
            self.provider,
            step=step,
            system=prompts.SYSTEM,
            prompt=prompt,
            schema=schema,
            context=ctx,
            cache=self.cache,
            post_validate=post_validate,
        )
        usages.append(usage)
        return obj

    def _check_codes(self, codes: list[str]) -> None:
        unknown = [c for c in codes if c not in self.s.error_codes]
        if unknown:
            raise ValueError(f"unknown error codes {unknown}; use only {list(self.s.error_codes)}")

    def _validate_scorecard(self, sc: Scorecard) -> None:
        for st in sc.stages:
            self._check_codes(st.error_codes)
            expected = self.s.stage_max[st.stage]
            if st.max_score != expected:
                raise ValueError(f"{st.stage}: max_score must be {expected}")

    def _validate_critic(self, cr: CriticReview) -> None:
        for c in cr.corrections:
            self._check_codes(c.add_error_codes + c.remove_error_codes)
            if c.corrected_score > self.s.stage_max[c.stage]:
                raise ValueError(f"{c.stage}: corrected_score above max")

    # ------------------------------------------------------------------ steps
    def _fact_flags(self, fc: FactCheckResult) -> list[Flag]:
        urgent_fields = set(self.s.triage["urgent"].get("hallucination_fields", []))
        flags: list[Flag] = []
        seen: dict[tuple[str, str, str], Flag] = {}
        for i, c in enumerate(fc.checked):
            if c.verdict != "mismatch":
                continue
            key = (c.claim.field, (c.claim.coverage_name or "").lower(), c.claim.value)
            if key in seen:  # same wrong fact repeated later in the call: one flag
                seen[key].evidence += f" (repeated in turn {c.claim.turn_index})"
                continue
            what = c.claim.field + (f" ({c.claim.coverage_name})" if c.claim.coverage_name else "")
            flags.append(
                Flag(
                    source="fact_check",
                    id=f"FC-{i + 1}",
                    title=f"Hallucination: {what}",
                    severity="critical" if c.claim.field in urgent_fields else "high",
                    error_code="ACC-01",
                    turn_index=c.claim.turn_index,
                    evidence=f'agent said "{c.claim.value}", CRM has "{c.crm_value}"',
                )
            )
            seen[key] = flags[-1]
        return flags

    def _apply_corrections(self, sc: Scorecard, critic: CriticReview) -> list[StageScore]:
        by_stage = {s.stage: s.model_copy(deep=True) for s in sc.stages}
        for c in critic.corrections:
            st = by_stage[c.stage]
            st.score = min(c.corrected_score, st.max_score)
            codes = [x for x in st.error_codes if x not in c.remove_error_codes]
            st.error_codes = list(dict.fromkeys(codes + c.add_error_codes))
            st.rationale = f"{st.rationale} | critic: {c.reason}"
        return list(by_stage.values())

    def analyze(self, call: CallTranscript) -> CallResult:
        usages: list[LLMUsage] = []
        rules_cfg = self.s.rules
        ctx: dict[str, Any] = {
            "transcript": call,
            "stage_max": self.s.stage_max,
            "llm_checks": rules_cfg.get("llm_checks", []),
            "error_stage": {k: v["stage"] for k, v in self.s.error_codes.items()},
        }

        # 1. extract
        record: CallRecord = self._call(
            "extract", prompts.extract_prompt(call, CallRecord), CallRecord, usages, ctx
        )
        policy = self.crm.get(record.policy_number) or self.crm.get(
            call.metadata.policy_number_hint
        )
        ctx["policy"] = policy

        # 2. scorer (no CRM access, like a human listener)
        scorecard: Scorecard = self._call(
            "score",
            prompts.score_prompt(call, self.s, Scorecard),
            Scorecard,
            usages,
            ctx,
            post_validate=self._validate_scorecard,
        )
        ctx["scorecard"] = scorecard

        # 3. claims (LLM) + fact check vs CRM (code)
        cj: ClaimsAndJudgments = self._call(
            "claims",
            prompts.claims_prompt(call, policy, ctx["llm_checks"], ClaimsAndJudgments),
            ClaimsAndJudgments,
            usages,
            ctx,
        )
        fc = run_fact_check(cj.claims, policy)
        ctx["fact_check"] = fc

        # 4. compliance: deterministic rules + LLM judgments
        sev = {c["id"]: c for c in ctx["llm_checks"]}
        llm_flags = [
            Flag(
                source="llm_check",
                id=j.check_id,
                title=sev.get(j.check_id, {}).get("question", j.check_id).strip()[:200],
                severity=sev.get(j.check_id, {}).get("severity", "medium"),
                evidence=j.evidence,
            )
            for j in cj.judgments
            if not j.passed
        ]
        compliance = ComplianceResult(
            rule_hits=run_rules(call.turns, rules_cfg["rules"]),
            llm_flags=llm_flags,
            llm_judgments=cj.judgments,
            rules_version=str(rules_cfg.get("version", "")),
        )
        ctx["compliance"] = compliance

        # 5. critic
        critic: CriticReview = self._call(
            "critic",
            prompts.critic_prompt(
                call,
                self.s,
                scorecard.model_dump_json(),
                json.dumps([c.model_dump() for c in fc.checked]),
                json.dumps([f.model_dump() for f in compliance.rule_hits + llm_flags]),
                CriticReview,
            ),
            CriticReview,
            usages,
            ctx,
            post_validate=self._validate_critic,
        )

        # 6. merge + triage
        final = self._apply_corrections(scorecard, critic)
        flags = compliance.rule_hits + llm_flags + self._fact_flags(fc)
        disputed = set(critic.disputed_flags)
        for f in flags:
            if f.id in disputed and f.source != "rule":
                f.evidence = f"{f.evidence} [disputed by critic]"
        flags.sort(key=lambda f: -SEVERITY_ORDER[f.severity])
        codes = sorted(
            {c for s in final for c in s.error_codes}
            | {f.error_code for f in flags if f.error_code}
        )
        total = sum(s.score for s in final)
        maximum = sum(s.max_score for s in final)
        score_pct = round(100 * total / maximum, 1)
        triage = decide(
            score_pct=score_pct,
            critic=critic,
            flags=flags,
            error_codes=codes,
            fact_check=fc,
            policy=self.s.triage,
            scorecard=scorecard,
        )
        cost = CostSummary(llm_calls=usages)
        return CallResult(
            call_id=call.call_id,
            synthetic=call.synthetic,
            provider=f"{self.provider.name}:{self.provider.model}",
            policy_number=policy.policy_number if policy else record.policy_number,
            crm_found=policy is not None,
            record=record,
            scorecard=scorecard,
            fact_check=fc,
            compliance=compliance,
            critic=critic,
            final_stages=final,
            score_pct=score_pct,
            flags=flags,
            error_codes=codes,
            triage=triage,
            expected_triage=call.labels.expected_triage if call.labels else None,
            cost=cost,
            cost_total_usd=cost.total_cost_usd,
            tokens_total=cost.total_tokens,
            transcript=call,
        )

    def analyze_many(self, calls: list[CallTranscript], workers: int = 1) -> list[CallResult]:
        if workers <= 1:
            return [self.analyze(c) for c in calls]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(self.analyze, calls))
