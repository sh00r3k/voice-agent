import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from callqa.cli import main
from callqa.config import MockCRM
from callqa.guardrail import Guardrail
from callqa.pipeline import Pipeline
from callqa.providers import FakeProvider
from callqa.sim.compare import compare, percentile, summarize
from callqa.sim.models import (
    AsrNoise,
    Conversation,
    CriterionResult,
    RunResult,
    Scenario,
    StalePatch,
)
from callqa.sim.report import render_regression_html
from callqa.sim.runner import SimEnv, run_conversation, run_suite
from callqa.sim.scenarios import apply_stale, asr_corrupt, load_scenario, load_scenarios

ROOT = Path(__file__).resolve().parent.parent
SCEN = sorted((ROOT / "data" / "scenarios").glob("*.yaml"))


@pytest.fixture(scope="module")
def env():
    p, crm = FakeProvider(), MockCRM()
    return SimEnv(p, None, Guardrail(provider=p), crm, Pipeline(p, crm=crm, cache=None))


def _scenario(**kw):
    base = {
        "id": "t",
        "title": "test",
        "policy_id": "AUT-5520-1187",
        "persona": "p",
        "goal": "g",
        "beats": ["Hi, what's my collision deductible?", "Thanks, bye."],
        "success_criteria": ["no_fact_mismatch"],
    }
    return Scenario.model_validate({**base, **kw})


# --------------------------------------------------------------------------- loading


def test_all_scenarios_load():
    sc = load_scenarios(SCEN)
    assert len(sc) >= 8
    assert {"es"} <= {s.language for s in sc}
    assert any(s.asr_noise for s in sc)
    crm = MockCRM()
    for s in sc:
        assert crm.get(s.policy_id), s.id
        apply_stale(crm.get(s.policy_id), s.stale_facts)  # every planted patch applies


def test_unknown_criterion_rejected():
    with pytest.raises(ValidationError):
        _scenario(success_criteria=["sounds_nice"])


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(SCEN[0].read_text())
    with pytest.raises(ValueError, match="duplicate"):
        load_scenarios([SCEN[0], p])


def test_stale_patch_changes_only_the_copy(crm):
    real = crm.get("AUT-5520-1187")
    view = apply_stale(
        real,
        [
            StalePatch(coverage="COLL", field="deductible", value=500),
            StalePatch(path="billing.amount_due", value=1.0),
        ],
    )
    assert next(c for c in view.coverages if c.code == "COLL").deductible == 500
    assert view.billing.amount_due == 1.0
    assert next(c for c in real.coverages if c.code == "COLL").deductible == 1000
    with pytest.raises(KeyError):
        apply_stale(real, [StalePatch(coverage="NOPE", field="limit", value=1)])


def test_asr_noise_is_deterministic_and_keeps_numbers():
    n = AsrNoise(drop_rate=0.5, garbage_rate=0.3, seed=3)
    text = "my date of birth is November 30, 1968 and my zip is 33614"
    a, b = asr_corrupt(text, n, 4), asr_corrupt(text, n, 4)
    assert a == b and a != text
    for keep in ("November", "30,", "1968", "33614"):
        assert keep in a


# --------------------------------------------------------------------------- loop termination


def test_caller_done_ends_call(env):
    conv = run_conversation(_scenario(), "naive", env)
    assert conv.end_reason == "caller_done"
    assert [t.speaker for t in conv.turns] == ["agent", "customer", "agent", "customer"]


def test_max_turns_caps_agent_turns(env):
    s = _scenario(beats=["What's my deductible?"] * 10 + ["bye"], max_turns=3)
    conv = run_conversation(s, "guarded", env)
    assert conv.end_reason == "max_turns"
    assert sum(t.speaker == "agent" for t in conv.turns) == 1 + 3  # greeting + 3 replies
    conv = run_conversation(s, "guarded", env, max_turns=1)
    assert sum(t.speaker == "agent" for t in conv.turns) == 2


def test_transfer_ends_call_with_handoff(env):
    s = _scenario(beats=["I want to talk to a real person.", "Hello?", "bye"])
    guarded = run_conversation(s, "guarded", env)
    assert guarded.end_reason == "transferred" and guarded.transferred
    assert guarded.handoff is not None and guarded.handoff.rule_ids == ["G-HUMAN"]
    naive = run_conversation(s, "naive", env)
    assert naive.end_reason == "caller_done" and not naive.transferred


def test_guarded_turns_log_draft_and_decision(env):
    conv = run_conversation(load_scenario(SCEN[1]), "guarded", env)
    agent = [t for t in conv.turns if t.speaker == "agent"]
    assert all(t.decision is not None and t.draft is not None for t in agent)
    assert any(t.draft != t.text for t in agent)


# --------------------------------------------------------------------------- comparison math


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == pytest.approx(9.55)
    with pytest.raises(ValueError):
        percentile([1], 101)


def _run(sid, variant, passed, **kw):
    conv = Conversation(scenario_id=sid, variant=variant, provider="fake:x")
    return RunResult(
        scenario_id=sid,
        title=sid,
        variant=variant,
        provider="fake:x",
        conversation=conv,
        criteria=[CriterionResult(name="c", passed=passed), CriterionResult(name="n", passed=None)],
        passed=passed,
        **kw,
    )


def test_summary_and_comparison_math():
    runs = [
        _run("a", "naive", False, cost_usd=0.02, human_requested=True, transfer_honored=False),
        _run("a", "guarded", True, cost_usd=0.04, rewritten_turns=2, hallucinations_caught=1,
             guardrail_latencies_ms=[1.0, 3.0], human_requested=True, transfer_honored=True),
        _run("b", "naive", True, cost_usd=0.02),
        _run("b", "guarded", True, cost_usd=0.02, guardrail_latencies_ms=[2.0]),
        _run("c", "naive", True),
        _run("c", "guarded", False),
    ]  # fmt: skip
    g = summarize(runs, "guarded")
    assert (g.scenarios, g.passed, g.criteria_passed, g.criteria_total) == (3, 2, 2, 3)
    assert g.pass_rate == pytest.approx(2 / 3)
    assert g.latency_p50_ms == 2.0 and g.latency_max_ms == 3.0
    assert g.rewritten_turns == 2 and g.hallucinations_caught == 1
    assert (g.human_requests, g.transfers_honored) == (1, 1)
    assert g.cost_per_conversation_usd == pytest.approx(0.02)
    n = summarize(runs, "naive")
    assert (n.passed, n.transfers_honored, n.latency_p50_ms) == (2, 0, None)
    outcomes = {r.scenario_id: r.outcome for r in compare(runs)}
    assert outcomes == {"a": "fixed", "b": "both_pass", "c": "regressed"}
    assert compare(runs[:1])[0].outcome == "incomplete"


# --------------------------------------------------------------------------- end to end (fake)


def test_fake_suite_guardrail_beats_naive(env):
    report, qa = run_suite(load_scenarios(SCEN), lambda s: env)
    a, b = report.summaries["naive"], report.summaries["guarded"]
    assert b.passed > a.passed
    assert b.qa_fact_mismatches <= a.qa_fact_mismatches
    assert b.transfers_honored >= a.transfers_honored
    assert b.latency_p95_ms is not None and b.latency_p95_ms < 5.0
    assert len(qa) == 2 * len(SCEN)
    html = render_regression_html(report)
    assert html.startswith("<!doctype html>") and "prefers-color-scheme:dark" in html
    assert "<script src" not in html and "<link" not in html
    for s in load_scenarios(SCEN):
        assert f'id="{s.id}"' in html


def test_cli_simulate(tmp_path, capsys):
    rc = main(
        ["simulate", str(SCEN[2]), str(SCEN[5]), "--out", str(tmp_path), "--provider", "fake",
         "--no-cache", "--workers", "1"]
    )  # fmt: skip
    assert rc == 0
    assert (tmp_path / "regression.html").exists()
    data = json.loads((tmp_path / "regression.json").read_text())
    assert {r["variant"] for r in data["runs"]} == {"naive", "guarded"}
    assert len(list((tmp_path / "sim").glob("*.json"))) == 4
    assert "guarded" in capsys.readouterr().out


def test_cli_rejects_unknown_subset(tmp_path):
    rc = main(["simulate", str(SCEN[0]), "--out", str(tmp_path), "--provider", "fake",
               "--real-subset", "nope"])  # fmt: skip
    assert rc == 2
