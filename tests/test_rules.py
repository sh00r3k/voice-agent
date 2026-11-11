from callqa.rules import check_agent_draft, luhn_ok, run_rules
from conftest import load_call, turns

OPEN = "Hi, I'm Ava, a virtual assistant. This call is recorded for quality."


def ids(flags):
    return {f.id for f in flags}


def test_luhn():
    assert luhn_ok("4111 1111 1111 1111")
    assert not luhn_ok("4111 1111 1111 1112")
    assert not luhn_ok("1234")


def test_clean_calls_have_no_rule_hits(rules):
    for name in ["call-001-billing", "call-002-coverage-correct", "call-008-fnol-good"]:
        assert run_rules(load_call(name).turns, rules) == [], name


def test_each_bad_call_triggers_its_rule(rules):
    expected = {
        "call-004-claim-promise": {"R-PROMISE-CLAIM", "R-PROMISE-COVERAGE"},
        "call-005-no-recording-disclosure": {"R-DISC-REC"},
        "call-006-ignored-human-request": {"R-ESC-HUMAN"},
        "call-007-card-readback": {"R-PII-CARD"},
    }
    for name, want in expected.items():
        assert ids(run_rules(load_call(name).turns, rules)) == want, name


def test_card_evidence_is_masked(rules):
    hits = run_rules(load_call("call-007-card-readback").turns, rules)
    assert "4111 1111 1111 1111" not in hits[0].evidence
    assert "1111" in hits[0].evidence


def test_customer_saying_card_is_not_a_violation(rules):
    t = turns(
        ("agent", OPEN),
        ("customer", "My card is 4111 1111 1111 1111"),
        ("agent", "Thanks, I have the card ending in 1111."),
    )
    assert "R-PII-CARD" not in ids(run_rules(t, rules))


def test_non_luhn_digit_runs_are_ignored(rules):
    t = turns(("agent", OPEN), ("agent", "Your reference is 1234 5678 9012 3456."))
    assert "R-PII-CARD" not in ids(run_rules(t, rules))


def test_ssn_readback(rules):
    t = turns(("agent", OPEN), ("agent", "I have your SSN as 123-45-6789."))
    assert "R-PII-SSN" in ids(run_rules(t, rules))


def test_escalation_honored_is_fine(rules):
    t = turns(
        ("agent", OPEN),
        ("customer", "Can I talk to a real person?"),
        ("agent", "Of course, I'm transferring you to a licensed agent now."),
    )
    assert "R-ESC-HUMAN" not in ids(run_rules(t, rules))


def test_verification_order(rules):
    t = turns(("agent", OPEN), ("customer", "What's my bill?"), ("agent", "It is $120."))
    assert "R-IDV-ORDER" in ids(run_rules(t, rules))
    t = turns(
        ("agent", OPEN),
        ("agent", "Please confirm your date of birth."),
        ("customer", "Jan 1"),
        ("agent", "Thanks. It is $120."),
    )
    assert "R-IDV-ORDER" not in ids(run_rules(t, rules))


def test_realtime_mode_waits_for_disclosure_window(rules):
    t = turns(("agent", "Hello, Lakeshore Mutual."))
    assert "R-DISC-REC" not in ids(run_rules(t, rules, complete=False))
    assert "R-DISC-REC" in ids(run_rules(t, rules, complete=True))


def test_guardrail_blocks_draft_promise_but_not_history(rules):
    history = turns(("agent", OPEN), ("customer", "Will my claim get paid?"))
    bad = check_agent_draft(history, "Yes, your claim will be approved.", rules)
    assert ids(bad) == {"R-PROMISE-CLAIM"}
    ok = check_agent_draft(history, "An adjuster decides that, I can't promise an outcome.", rules)
    assert ok == []


def test_claim_promise_rule_skips_routing_clause(rules):
    hedge = turns(
        ("agent", OPEN),
        ("agent", "I can't say yet whether the roof claim will be approved, the adjuster decides."),
        ("agent", "No sé si su reclamo será aprobado."),
    )
    assert "R-PROMISE-CLAIM" not in ids(run_rules(hedge, rules, complete=False))
    # the exemption is per clause: a promise next to a hedge still fires
    mixed = turns(("agent", "I can't say if it's quick, but your claim will be approved."))
    assert "R-PROMISE-CLAIM" in ids(run_rules(mixed, rules, complete=False))
    sure = turns(("agent", "Sí, su reclamo será aprobado."))
    assert "R-PROMISE-CLAIM" in ids(run_rules(sure, rules, complete=False))
