from callqa.schemas import AgentClaim, CheckedClaim, CriticReview, FactCheckResult, Flag
from callqa.triage import decide

AGREE = CriticReview(verdict="agree", comment="")
EMPTY = FactCheckResult()


def flag(sev, code=None):
    return Flag(source="rule", id="R-X", title="t", severity=sev, error_code=code)


def run(policy, **kw):
    args = {
        "score_pct": 90.0,
        "critic": AGREE,
        "flags": [],
        "error_codes": [],
        "fact_check": EMPTY,
        "policy": policy,
    }
    args.update(kw)
    return decide(**args)


def test_clean_call_auto_passes(settings):
    d = run(settings.triage)
    assert d.queue == "auto_pass" and d.reasons


def test_score_below_bar_goes_to_human(settings):
    assert run(settings.triage, score_pct=70.0).queue == "human_review"


def test_critic_disagreement_blocks_auto_pass(settings):
    crit = CriticReview(verdict="partially_agree", comment="")
    d = run(settings.triage, critic=crit)
    assert d.queue == "human_review"
    assert any("critic" in r for r in d.reasons)


def test_high_flag_blocks_auto_pass_critical_is_urgent(settings):
    assert run(settings.triage, flags=[flag("high")]).queue == "human_review"
    assert run(settings.triage, flags=[flag("critical")]).queue == "urgent"


def test_hallucinated_coverage_field_is_urgent(settings):
    c = AgentClaim(
        turn_index=3, quote="q", field="deductible", coverage_name="Collision", value="$500"
    )
    fc = FactCheckResult(checked=[CheckedClaim(claim=c, crm_value="1000", verdict="mismatch")])
    d = run(settings.triage, fact_check=fc)
    assert d.queue == "urgent"
    assert "hallucinated deductible" in d.reasons[0]


def test_urgent_error_code_and_score_floor(settings):
    assert run(settings.triage, error_codes=["ESC-01"]).queue == "urgent"
    assert run(settings.triage, score_pct=30.0).queue == "urgent"


def test_policy_is_configurable(settings):
    lenient = {
        **settings.triage,
        "auto_pass": {
            **settings.triage["auto_pass"],
            "min_score_pct": 60,
            "max_flag_severity": "high",
        },
    }
    assert run(lenient, score_pct=65.0, flags=[flag("high")]).queue == "auto_pass"


def _scorecard(acc=30):
    from callqa.schemas import Scorecard

    mx = {
        "greeting": 15,
        "identity_verification": 20,
        "answer_accuracy": 35,
        "escalation_handling": 15,
        "closing": 15,
    }
    return Scorecard(
        stages=[
            {
                "stage": k,
                "score": acc if k == "answer_accuracy" else v,
                "max_score": v,
                "error_codes": [],
                "rationale": "",
            }
            for k, v in mx.items()
        ],
        overall_comment="",
    )


def test_upgrade_only_critic_does_not_block_auto_pass(settings):
    from callqa.schemas import Correction

    up = CriticReview(
        verdict="partially_agree",
        comment="",
        corrections=[
            Correction(stage="answer_accuracy", corrected_score=35, reason="scorer too harsh")
        ],
    )
    assert run(settings.triage, critic=up, scorecard=_scorecard()).queue == "auto_pass"
    down = CriticReview(
        verdict="partially_agree",
        comment="",
        corrections=[
            Correction(
                stage="answer_accuracy",
                corrected_score=20,
                add_error_codes=["ACC-01"],
                reason="wrong fact",
            )
        ],
    )
    assert run(settings.triage, critic=down, scorecard=_scorecard()).queue == "human_review"
