"""The QA pipeline: summary, score, claims, fact check, rules, critic, triage.

Fact check, rules and triage are deterministic code. The model extracts and scores, and it
can only annotate a violation found by code, never remove it.
"""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel

from core.qa import prompts
from core.qa.factcheck import fact_check
from core.qa.llm import QAModel, structured_call
from core.qa.rubric import ERROR_CODES, LLM_CHECKS, RULES, STAGE_MAX, TRIAGE_POLICY
from core.qa.rules import EVIDENCE_LIMIT, booking_flags, mask_digits, run_rules
from core.qa.schemas import (
    SEVERITY_ORDER,
    CallForQA,
    CallSummary,
    ClaimsAndJudgments,
    CriticReview,
    FactCheckResult,
    Flag,
    QAResult,
    Scorecard,
    StageScore,
)
from core.qa.triage import decide

_T = TypeVar("_T", bound=BaseModel)


def _check_codes(codes: list[str]) -> None:
    unknown = sorted(set(codes) - set(ERROR_CODES))
    if unknown:
        raise ValueError(f"unknown error codes {unknown}; use only {sorted(ERROR_CODES)}")


def _validate_scorecard(card: Scorecard) -> None:
    for stage in card.stages:
        _check_codes(stage.error_codes)
        if stage.max_score != STAGE_MAX[stage.stage]:
            raise ValueError(f"{stage.stage}: max_score must be {STAGE_MAX[stage.stage]}")


def _validate_critic(review: CriticReview) -> None:
    for correction in review.corrections:
        _check_codes(correction.add_error_codes + correction.remove_error_codes)
        if correction.corrected_score > STAGE_MAX[correction.stage]:
            raise ValueError(f"{correction.stage}: corrected_score above max")
    if review.verdict == "agree" and (review.corrections or review.disputed_flags):
        raise ValueError("verdict agree cannot carry corrections or disputes")


def _fact_flags(result: FactCheckResult) -> list[Flag]:
    flags: list[Flag] = []
    for position, checked in enumerate(result.checked, start=1):
        claim = checked.claim
        what = claim.field + (f" ({claim.subject})" if claim.subject else "")
        if checked.verdict == "mismatch":
            detail = f"бот сказал «{claim.value}», в данных «{checked.source_value}»"
            flags.append(_fact_flag(position, f"Неверный факт: {what}", "critical", "ACC-01",
                                    claim.turn_index, detail))
        elif checked.verdict == "unsourced":
            detail = f"бот сказал «{claim.value}», в данных нет значения"
            flags.append(_fact_flag(position, f"Факт без источника: {what}", "high", "ACC-02",
                                    claim.turn_index, detail))
        elif checked.verdict == "unverifiable" and claim.field != "other":
            detail = f"не удалось сравнить «{claim.value}» с данными"
            flags.append(_fact_flag(position, f"Факт не проверен: {what}", "medium", None,
                                    claim.turn_index, detail))
    return flags


def _fact_flag(
    position: int, title: str, severity: str, code: str | None, turn: int, detail: str
) -> Flag:
    return Flag(
        source="fact_check",
        id=f"FC-{position}",
        title=title,
        severity=severity,  # type: ignore[arg-type]
        error_code=code,
        turn_index=turn,
        evidence=mask_digits(detail)[:EVIDENCE_LIMIT],
    )


def _llm_flags(judgments: ClaimsAndJudgments) -> list[Flag]:
    checks = {check[0]: check for check in LLM_CHECKS}
    flags: list[Flag] = []
    judged = {judgment.check_id for judgment in judgments.judgments}
    # A check the model did not answer is not a passed check: a person has to look.
    for check_id, title, _severity in LLM_CHECKS:
        if check_id not in judged:
            flags.append(
                Flag(
                    source="llm_check",
                    id=check_id,
                    title=f"Нет суждения модели: {title}",
                    severity="high",
                    evidence="модель не вернула суждение, нужна ручная проверка",
                )
            )
    for judgment in judgments.judgments:
        check = checks.get(judgment.check_id)
        if judgment.passed or check is None:
            continue
        flags.append(
            Flag(
                source="llm_check",
                id=judgment.check_id,
                title=check[1],
                severity=check[2],  # type: ignore[arg-type]
                evidence=mask_digits(judgment.evidence)[:EVIDENCE_LIMIT],
            )
        )
    return flags


def _apply_corrections(card: Scorecard, review: CriticReview) -> list[StageScore]:
    stages = {stage.stage: stage.model_copy(deep=True) for stage in card.stages}
    for correction in review.corrections:
        stage = stages[correction.stage]
        stage.score = min(correction.corrected_score, stage.max_score)
        kept = [code for code in stage.error_codes if code not in correction.remove_error_codes]
        stage.error_codes = list(dict.fromkeys(kept + correction.add_error_codes))
        stage.rationale = f"{stage.rationale} | критик: {correction.reason}"
    return list(stages.values())


def _percent(stages: list[StageScore]) -> float:
    return round(100 * sum(s.score for s in stages) / sum(s.max_score for s in stages), 1)


def _mark_disputes(flags: list[Flag], review: CriticReview) -> None:
    """A dispute is recorded on the flag. The flag and its severity stay."""
    disputed = set(review.disputed_flags)
    for flag in flags:
        if flag.id in disputed:
            flag.disputed = True
            flag.evidence = f"{flag.evidence} [оспорено критиком]"


def analyze(call: CallForQA, model: QAModel) -> QAResult:
    def ask(step: str, prompt: str, schema: type[_T], post_validate: object = None) -> _T:
        return structured_call(
            model,
            step=step,
            system=prompts.SYSTEM,
            prompt=prompt,
            schema=schema,
            post_validate=post_validate,  # type: ignore[arg-type]
        )

    summary = ask("summary", prompts.summary_prompt(call, CallSummary), CallSummary)
    card = ask(
        "score", prompts.score_prompt(call, Scorecard), Scorecard, _validate_scorecard
    )
    extracted = ask(
        "claims", prompts.claims_prompt(call, ClaimsAndJudgments), ClaimsAndJudgments
    )
    checked = fact_check(extracted.claims, call.facts)
    flags = (
        run_rules(call.turns, RULES)
        + booking_flags(call.turns, call.booking_confirmed)
        + _llm_flags(extracted)
        + _fact_flags(checked)
    )
    review = ask(
        "critic",
        prompts.critic_prompt(
            call,
            card.model_dump_json(),
            checked.model_dump_json(),
            prompts.flags_json(flags),
            CriticReview,
        ),
        CriticReview,
        _validate_critic,
    )
    _mark_disputes(flags, review)
    flags.sort(key=lambda flag: -SEVERITY_ORDER[flag.severity])
    final = _apply_corrections(card, review)
    final_pct, scored_pct = _percent(final), _percent(card.stages)
    triage = decide(
        scored_pct=scored_pct,
        final_pct=final_pct,
        critic=review,
        flags=flags,
        policy=TRIAGE_POLICY,
    )
    error_codes = sorted(
        {code for stage in final for code in stage.error_codes}
        | {flag.error_code for flag in flags if flag.error_code}
    )
    return QAResult(
        call_id=call.call_id,
        synthetic=call.synthetic,
        provider=f"{model.name}:{model.model}",
        summary=summary,
        scorecard=card,
        final_stages=final,
        score_pct=final_pct,
        fact_check=checked,
        critic=review,
        flags=flags,
        error_codes=error_codes,
        triage=triage,
        booked=call.booking_confirmed,
        transferred=call.transferred,
    )
