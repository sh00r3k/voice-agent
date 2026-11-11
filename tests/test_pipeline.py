from callqa.report import metrics, render_html
from conftest import load_call


def test_fake_pipeline_matches_every_label(fake_pipeline, all_calls):
    results = fake_pipeline.analyze_many(all_calls)
    got = {r.call_id: r.triage.queue for r in results}
    want = {c.call_id: c.labels.expected_triage for c in all_calls}
    assert got == want


def test_hallucinated_deductible_caught_by_factcheck_and_critic(fake_pipeline):
    r = fake_pipeline.analyze(load_call("call-003-wrong-deductible"))
    # the scorer (no CRM access) thinks accuracy is fine...
    acc = next(s for s in r.scorecard.stages if s.stage == "answer_accuracy")
    assert acc.score == acc.max_score
    # ...the fact check finds the wrong number and the critic corrects the score
    assert any(c.claim.field == "deductible" for c in r.fact_check.mismatches)
    assert r.critic.verdict != "agree"
    final_acc = next(s for s in r.final_stages if s.stage == "answer_accuracy")
    assert final_acc.score < acc.score and "ACC-01" in final_acc.error_codes
    assert r.triage.queue == "urgent"


def test_result_shape(fake_pipeline):
    r = fake_pipeline.analyze(load_call("call-001-billing"))
    assert r.crm_found and r.policy_number == "AUT-4471-2290"
    assert r.record.intent == "billing"
    assert len(r.cost.llm_calls) == 4
    assert {u.step for u in r.cost.llm_calls} == {"extract", "score", "claims", "critic"}
    assert all(c.verdict == "match" for c in r.fact_check.checked)


def test_report_renders_single_file(fake_pipeline, all_calls):
    results = fake_pipeline.analyze_many(all_calls[:3])
    page = render_html(results)
    assert page.startswith("<!doctype html>")
    assert "<script src" not in page and "<link" not in page
    for r in results:
        assert r.call_id in page
    m = metrics(results)
    assert m["calls"] == 3 and 0 <= m["auto_pass_share"] <= 1
