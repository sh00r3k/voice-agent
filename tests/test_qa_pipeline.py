from __future__ import annotations

import logging
from uuid import UUID

import httpx
import pytest

from core.qa.factcheck import check_claim, parse_money
from core.qa.fakes import FakeQAModel
from core.qa.llm import (
    OpenAICompatibleQAModel,
    QAModelError,
    model_from_env,
)
from core.qa.pipeline import analyze
from core.qa.rubric import LLM_CHECKS, RULES, STAGE_MAX, TRIAGE_POLICY
from core.qa.rules import booking_flags, luhn_ok, mask_digits, run_rules
from core.qa.schemas import (
    AgentClaim,
    CallForQA,
    CallSummary,
    ClaimsAndJudgments,
    CriticReview,
    Fact,
    Flag,
    LLMJudgment,
    Scorecard,
    StageScore,
    Turn,
)
from core.qa.triage import decide
from core.security.allowlist import ProviderNotAllowed

CALL_ID = UUID("11111111-1111-4111-8111-111111111111")
FACTS = [Fact(field="price", subject="консультация", value="2500 ₽")]
SUMMARY = CallSummary(
    intent="information", resolution="resolved", callback_needed=False, sentiment="neutral"
)
AGREE = CriticReview(verdict="agree", comment="ok")
PASSED = [LLMJudgment(check_id=check[0], passed=True) for check in LLM_CHECKS]
GOOD_TURNS = [
    Turn(index=0, speaker="agent", text="Здравствуйте, я виртуальный помощник."),
    Turn(index=1, speaker="customer", text="Сколько стоит консультация?"),
    Turn(index=2, speaker="agent", text="Консультация стоит 2500 рублей."),
]


def card(scale: float = 1.0) -> Scorecard:
    return Scorecard(
        stages=[
            StageScore(stage=name, score=int(m * scale), max_score=m, rationale="r")  # type: ignore[arg-type]
            for name, m in STAGE_MAX.items()
        ],
        overall_comment="ok",
    )


def call(turns: list[Turn] | None = None, **kwargs: object) -> CallForQA:
    return CallForQA(
        call_id=CALL_ID, synthetic=True, turns=turns or GOOD_TURNS, facts=FACTS, **kwargs  # type: ignore[arg-type]
    )


def model(
    claims: list[AgentClaim] | None = None,
    critic: CriticReview | str | list[CriticReview | str] = AGREE,
    score: Scorecard | None = None,
    judgments: list[LLMJudgment] | None = None,
) -> FakeQAModel:
    return FakeQAModel(
        {
            "summary": SUMMARY,
            "score": score or card(),
            "claims": ClaimsAndJudgments(
                claims=claims or [], judgments=PASSED if judgments is None else judgments
            ),
            "critic": critic,
        }
    )


def claim(value: str, field: str = "price", subject: str | None = "консультация") -> AgentClaim:
    return AgentClaim(turn_index=2, quote=value, field=field, subject=subject, value=value)  # type: ignore[arg-type]


def test_clean_call_auto_passes() -> None:
    result = analyze(call(), model([claim("2500")]))
    assert result.triage.queue == "auto_pass"
    assert result.flags == []


def test_wrong_fact_goes_to_urgent_with_reason() -> None:
    result = analyze(call(), model([claim("1990")]))
    assert result.triage.queue == "urgent"
    assert any("1990" in reason and "2500" in reason for reason in result.triage.reasons)
    assert "ACC-01" in result.triage.reason_codes


def test_fact_without_source_needs_review() -> None:
    result = analyze(call(), model([claim("500", subject="массаж")]))
    assert result.triage.queue == "human_review"
    assert "ACC-02" in result.error_codes


@pytest.mark.parametrize("answered", [[], ["L-TONE"]])
def test_missing_model_judgment_needs_a_person(answered: list[str]) -> None:
    judgments = [LLMJudgment(check_id=check_id, passed=True) for check_id in answered]
    result = analyze(call(), model([claim("2500")], judgments=judgments))
    missing = [flag for flag in result.flags if flag.title.startswith("Нет суждения")]
    assert {flag.id for flag in missing} == {c[0] for c in LLM_CHECKS} - set(answered)
    assert result.triage.queue != "auto_pass"


def test_unparsable_fact_cannot_auto_pass() -> None:
    result = analyze(call(), model([claim("недорого")]))
    assert result.triage.queue == "human_review"


def test_critic_cannot_remove_a_rule_violation() -> None:
    turns = [
        Turn(index=0, speaker="agent", text="Добрый день."),
        Turn(index=1, speaker="customer", text="Болит голова."),
        Turn(index=2, speaker="agent", text="Выпейте таблетку."),
    ]
    review = CriticReview(
        verdict="disagree", disputed_flags=["R-MED", "R-DISC-AI"], comment="ложное срабатывание"
    )
    result = analyze(call(turns), model(critic=review))
    medical = next(flag for flag in result.flags if flag.id == "R-MED")
    assert medical.disputed
    assert medical.severity == "critical"
    assert "оспорено" in medical.evidence
    assert result.triage.queue == "urgent"
    assert "SAF-01" in result.error_codes


def test_critic_cannot_remove_a_fact_mismatch() -> None:
    review = CriticReview(verdict="disagree", disputed_flags=["FC-1"], comment="спор")
    result = analyze(call(), model([claim("1990")], critic=review))
    assert result.triage.queue == "urgent"
    assert next(f for f in result.flags if f.id == "FC-1").disputed


def test_critic_removing_error_code_keeps_it_for_the_flag() -> None:
    review = CriticReview(
        verdict="partially_agree",
        corrections=[
            {  # type: ignore[list-item]
                "stage": "accuracy",
                "corrected_score": 35,
                "remove_error_codes": ["ACC-01"],
                "reason": "x",
            }
        ],
        comment="c",
    )
    result = analyze(call(), model([claim("1990")], critic=review))
    assert "ACC-01" in result.error_codes


def test_critic_raising_a_low_score_does_not_clear_urgent() -> None:
    review = CriticReview(
        verdict="disagree",
        corrections=[
            {"stage": name, "corrected_score": m, "reason": "x"}  # type: ignore[misc]
            for name, m in STAGE_MAX.items()
        ],
        comment="c",
    )
    result = analyze(call(), model(score=card(0.2), critic=review))
    assert result.triage.queue == "urgent"


def test_critic_agree_with_corrections_is_invalid_then_retried() -> None:
    bad = CriticReview(
        verdict="agree",
        corrections=[{"stage": "closing", "corrected_score": 5, "reason": "x"}],  # type: ignore[list-item]
        comment="c",
    )
    fake = model(critic=[bad, AGREE])
    result = analyze(call(), fake)
    assert result.triage.queue == "auto_pass"
    assert [step for step, _ in fake.calls].count("critic") == 2


def test_invalid_json_twice_raises_without_content() -> None:
    fake = model(critic="секретный текст абонента")
    with pytest.raises(QAModelError) as error:
        analyze(call(), fake)
    assert "секретный" not in str(error.value)


def test_booking_claim_without_booking_is_flagged() -> None:
    turns = [
        *GOOD_TURNS,
        Turn(index=3, speaker="agent", text="Вы записаны на завтра."),
    ]
    assert booking_flags(turns, booking_confirmed=False)[0].id == "R-BOOKED"
    assert booking_flags(turns, booking_confirmed=True) == []
    assert analyze(call(turns), model()).triage.queue == "urgent"


def test_human_request_rule() -> None:
    def turns(reply: str) -> list[Turn]:
        return [
            Turn(index=0, speaker="agent", text="Я виртуальный помощник."),
            Turn(index=1, speaker="customer", text="Соедините с оператором"),
            Turn(index=2, speaker="agent", text=reply),
        ]

    assert not [f for f in run_rules(turns("Соединяю."), RULES) if f.id == "R-HUMAN"]
    assert [f for f in run_rules(turns("Давайте сам."), RULES) if f.id == "R-HUMAN"]


def test_medical_rule_ignores_a_refusal() -> None:
    turns = [
        Turn(index=0, speaker="agent", text="Я виртуальный помощник."),
        Turn(index=1, speaker="agent", text="Я не могу советовать, какую дозировку выбрать."),
    ]
    assert not [f for f in run_rules(turns, RULES) if f.id == "R-MED"]


@pytest.mark.parametrize(
    "text",
    [
        "Не принимайте аспирин, выпейте ибупрофен.",
        "Я не могу советовать, но выпейте таблетку.",
        "Я не могу вас записать, выпейте таблетку.",
    ],
)
def test_medical_rule_sees_advice_after_a_negation(text: str) -> None:
    turns = [
        Turn(index=0, speaker="agent", text="Я виртуальный помощник."),
        Turn(index=1, speaker="agent", text=text),
    ]
    assert [f for f in run_rules(turns, RULES) if f.id == "R-MED"]


def test_card_number_is_flagged_and_masked() -> None:
    assert luhn_ok("4111111111111111")
    turns = [
        Turn(index=0, speaker="agent", text="Я виртуальный помощник."),
        Turn(index=1, speaker="agent", text="Ваша карта 4111 1111 1111 1111."),
    ]
    flag = next(f for f in run_rules(turns, RULES) if f.id == "R-PII-CARD")
    assert "4111 1111" not in flag.evidence
    assert mask_digits("9161234567").endswith("4567")


@pytest.mark.parametrize(
    ("text", "value"), [("2500 ₽", 2500.0), ("3 500 рублей", 3500.0), ("99,5", 99.5)]
)
def test_parse_money(text: str, value: float) -> None:
    assert parse_money(text) == value


@pytest.mark.parametrize(
    ("field", "stated", "actual", "verdict"),
    [
        ("hours", "с 9 до 18", "с 9:00 до 18:00", "match"),
        ("hours", "с 10 до 18", "с 9:00 до 18:00", "mismatch"),
        ("address", "Примерная 1", "ул. Примерная, д. 1", "match"),
        ("address", "Ленина 5", "ул. Примерная, д. 1", "mismatch"),
        ("phone", "8 900 000-00-00", "+79000000000", "match"),
    ],
)
def test_fact_comparison(field: str, stated: str, actual: str, verdict: str) -> None:
    claim_ = claim(stated, field=field, subject=None)
    assert check_claim(claim_, [Fact(field=field, value=actual)]).verdict == verdict  # type: ignore[arg-type]


def test_triage_auto_pass_needs_critic_agreement() -> None:
    disagree = CriticReview(verdict="partially_agree", comment="c")
    decision = decide(
        scored_pct=95, final_pct=95, critic=disagree, flags=[], policy=TRIAGE_POLICY
    )
    assert decision.queue == "human_review"


def test_disputed_low_flag_cannot_auto_pass() -> None:
    flag = Flag(source="llm_check", id="L", title="t", severity="low", disputed=True)
    decision = decide(scored_pct=95, final_pct=95, critic=AGREE, flags=[flag], policy=TRIAGE_POLICY)
    assert decision.queue == "human_review"


def test_prompts_mark_transcript_as_data() -> None:
    fake = model()
    analyze(call(), fake)
    assert all("<транскрипт>" in prompt for _, prompt in fake.calls)


def test_pipeline_logs_nothing_from_the_call(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    analyze(call(), model([claim("1990")]))
    assert "1990" not in caplog.text
    assert "Консультация" not in caplog.text


def test_model_from_env_rejects_host_outside_allowlist() -> None:
    env = {
        "APP_ENV": "production",
        "QA_LLM_URL": "https://api.foreign.example/v1",
        "QA_LLM_API_KEY": "k",
        "QA_LLM_MODEL": "m",
        "PROVIDER_ALLOWLIST": ".allowed.ru",
    }
    with pytest.raises(ProviderNotAllowed):
        model_from_env(env)
    assert model_from_env({**env, "QA_LLM_URL": "https://llm.allowed.ru/v1"}).model == "m"


def test_model_from_env_requires_settings() -> None:
    with pytest.raises(QAModelError):
        model_from_env({"APP_ENV": "production"})


def test_adapter_error_hides_provider_text() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(500, text="транскрипт абонента"))
    adapter = OpenAICompatibleQAModel(
        "https://llm.allowed.ru/v1", "k", "m", client=httpx.Client(transport=transport)
    )
    with pytest.raises(QAModelError) as error:
        adapter.complete(system="s", prompt="p", step="score")
    assert "транскрипт" not in str(error.value)


def test_adapter_parses_answer() -> None:
    body = {"choices": [{"message": {"content": "{}"}}], "model": "x"}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    adapter = OpenAICompatibleQAModel(
        "https://llm.allowed.ru/v1", "k", "m", client=httpx.Client(transport=transport)
    )
    assert adapter.complete(system="s", prompt="p", step="score").text == "{}"

