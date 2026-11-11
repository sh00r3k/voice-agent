import pytest
from pydantic import ValidationError

from callqa.schemas import CallRecord, Scorecard, StageScore
from conftest import CALLS_DIR, load_call

STAGES = ["greeting", "identity_verification", "answer_accuracy", "escalation_handling", "closing"]


def _stage(name, score=5, mx=10):
    return {"stage": name, "score": score, "max_score": mx, "error_codes": [], "rationale": "x"}


def test_all_sample_calls_validate():
    files = sorted(CALLS_DIR.glob("*.json"))
    assert len(files) == 8
    for f in files:
        call = load_call(f.stem)
        assert call.synthetic is True
        assert call.turns[0].speaker == "agent"
        assert call.labels and call.labels.expected_triage


def test_scorecard_requires_every_stage_once():
    with pytest.raises(ValidationError):
        Scorecard.model_validate({"stages": [_stage(s) for s in STAGES[:4]], "overall_comment": ""})
    with pytest.raises(ValidationError):
        Scorecard.model_validate(
            {"stages": [_stage(s) for s in STAGES] + [_stage("closing")], "overall_comment": ""}
        )


def test_scorecard_rejects_score_above_max_and_sorts():
    with pytest.raises(ValidationError):
        Scorecard.model_validate({"stages": [_stage(s, 11) for s in STAGES], "overall_comment": ""})
    sc = Scorecard.model_validate(
        {"stages": [_stage(s) for s in reversed(STAGES)], "overall_comment": ""}
    )
    assert [s.stage for s in sc.stages] == STAGES


def test_extra_fields_forbidden_on_llm_outputs():
    with pytest.raises(ValidationError):
        StageScore.model_validate({**_stage("greeting"), "bonus": 1})


def test_call_record_normalizes_policy_number_and_rejects_bad_intent():
    base = {
        "intent": "billing",
        "policy_number": " aut-4471-2290 ",
        "entities": [],
        "resolution": "resolved",
        "resolution_note": "",
        "callback_needed": False,
        "sentiment": "neutral",
        "summary": "s",
    }
    assert CallRecord.model_validate(base).policy_number == "AUT-4471-2290"
    with pytest.raises(ValidationError):
        CallRecord.model_validate({**base, "intent": "weather"})
