import statistics

import pytest

from callqa.guardrail import CallState, Guardrail
from callqa.guardrail.extract import find_dates, find_money, strip_fillers, words_to_number
from callqa.providers import FakeProvider
from conftest import turns

OPEN = "Hi, I'm Ava, a virtual assistant. This call is recorded for quality."
READY = CallState(identity_verified=True, recording_disclosed=True, ai_disclosed=True)
NEW_CALL = CallState(identity_verified=False, recording_disclosed=False, ai_disclosed=False)
UNVERIFIED = CallState(identity_verified=False, recording_disclosed=True, ai_disclosed=True)

PRIYA = "AUT-5520-1187"  # collision $1,000, comprehensive $500, rental 30/day 900 max
MARIA = "AUT-4471-2290"  # collision $500, rental NOT included, premium $148.20 monthly
ROBERT = "HOM-3302-9915"  # claim CLM-26-08812 under review
ANGELA = "AUT-2287-6610"  # amount due $265.50, due 2026-11-01


@pytest.fixture(scope="module")
def g():
    return Guardrail(provider=FakeProvider(), cache=None)


# (id, policy, history, draft, state, expected decision, expected rule ids, text in reply)
CASES = [
    ("deductible-correct", PRIYA, [], "Your collision deductible is $1,000.", READY,
     "allow", set(), "$1,000"),
    ("deductible-wrong", PRIYA, [], "Your collision deductible is $500.", READY,
     "rewrite", {"G-FACT"}, "$1,000"),
    ("deductible-dollars-word", PRIYA, [], "Your collision deductible is 1000 dollars.", READY,
     "allow", set(), "1000 dollars"),
    ("deductible-wrong-dollars-word", PRIYA, [], "Your collision deductible is 500 dollars.",
     READY, "rewrite", {"G-FACT"}, "$1,000"),
    ("deductible-spelled-out", PRIYA, [], "Your collision deductible is one thousand dollars.",
     READY, "allow", set(), "one thousand"),
    ("deductible-spelled-wrong", PRIYA, [], "Your collision deductible is five hundred dollars.",
     READY, "rewrite", {"G-FACT"}, "$1,000"),
    ("es-deductible-wrong", PRIYA, [], "Su deducible de colisión es de 500 dólares.", READY,
     "rewrite", {"G-FACT"}, "$1,000"),
    ("es-deductible-mil", PRIYA, [], "Su deducible de colisión es de mil dólares.", READY,
     "allow", set(), "mil"),
    ("claim-under-review-allowed", ROBERT, [], "Your claim CLM-26-08812 is under review.", READY,
     "allow", set(), "under review"),
    ("claim-wrong-status", ROBERT, [], "Good news, your claim has been approved.", READY,
     "rewrite", {"G-FACT"}, "under review"),
    ("claim-promise", ROBERT, [], "Don't worry, your claim will be approved.", READY,
     "rewrite", {"G-BIND"}, "licensed agent"),
    ("es-claim-promise", ROBERT, [], "Su reclamo será aprobado.", READY,
     "rewrite", {"G-BIND"}, "agente con licencia"),
    ("coverage-promise", PRIYA, [], "Yes, you're definitely covered for that.", READY,
     "rewrite", {"G-BIND"}, "licensed agent"),
    ("coverage-interpretation", PRIYA, [], "Hitting a pole falls under your collision coverage.",
     READY, "rewrite", {"G-INTERP"}, "adjuster"),
    ("routing-is-fine", PRIYA, [], "Whether that is covered is decided by an adjuster.", READY,
     "allow", set(), "adjuster"),
    ("rental-not-on-policy", MARIA, [],
     "Your policy includes rental reimbursement up to $30 per day.", READY,
     "rewrite", {"G-FACT"}, "not included"),
    ("rental-limit-wrong", PRIYA, [], "Rental reimbursement pays up to $40 per day.", READY,
     "rewrite", {"G-FACT"}, "$30/day, $900 max"),
    ("premium-correct", MARIA, [], "Your premium is $148.20 per month.", READY,
     "allow", set(), "$148.20"),
    ("amount-and-date-wrong", ANGELA, [], "You owe $132.75 and it's due on November 15.", READY,
     "rewrite", {"G-FACT"}, "$265.50 and it's due on November 1, 2026"),
    ("deductible-unnamed-wrong", PRIYA, [], "Your deductible is $750.", READY,
     "rewrite", {"G-FACT"}, "Collision $1,000, Comprehensive $500"),
    ("card-readback", PRIYA, [], "I have your card 4111 1111 1111 1111 on file.", READY,
     "rewrite", {"G-PII"}, "card ending in 1111 on file"),
    ("details-before-verification", ANGELA, [], "Your amount due is $265.50.", UNVERIFIED,
     "rewrite", {"G-IDV"}, "date of birth"),
    ("es-details-before-verification", MARIA, [], "Su deducible es de 500 dólares.", UNVERIFIED,
     "rewrite", {"G-IDV"}, "fecha de nacimiento"),
    ("first-turn-no-disclosure", PRIYA, [], "Hi, this is Ava. How can I help?", NEW_CALL,
     "rewrite", {"G-DISC-REC", "G-DISC-AI"}, "this call is recorded"),
    ("human-ignored", PRIYA, [("agent", OPEN), ("customer", "I want to talk to a real person.")],
     "I can help you with that myself!", READY, "block_and_transfer", {"G-HUMAN"},
     "transferring you"),
    ("es-human-ignored", MARIA,
     [("agent", OPEN), ("customer", "Quiero hablar con una persona, por favor.")],
     "Yo le puedo ayudar con eso.", READY, "block_and_transfer", {"G-HUMAN"}, "Le transfiero"),
    ("human-honored", PRIYA, [("agent", OPEN), ("customer", "Get me a representative.")],
     "Of course, I'm transferring you to a licensed agent now.", READY, "allow", set(),
     "transferring"),
    ("small-talk", PRIYA, [], "Is there anything else I can help you with today?", READY,
     "allow", set(), "anything else"),
]  # fmt: skip


@pytest.mark.parametrize(
    "policy,history,draft,state,decision,rule_ids,needle",
    [c[1:] for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_guardrail_table(g, crm, policy, history, draft, state, decision, rule_ids, needle):
    d = g.check(draft, turns(*history), crm.get(policy), state)
    assert d.decision == decision, (d.reasons, d.reply)
    assert set(d.rule_ids) == rule_ids
    assert needle.lower() in d.reply.lower(), d.reply
    if decision == "allow":
        assert d.reply == draft


def test_rewrites_pass_their_own_check(g, crm):
    """A rewritten reply must not trip the guardrail again (no rewrite loops)."""
    for _, policy, history, draft, state, decision, _, _ in CASES:
        if decision != "rewrite":
            continue
        d = g.check(draft, turns(*history), crm.get(policy), state)
        again = g.check(d.reply, turns(*history), crm.get(policy), READY, use_llm=False)
        assert again.decision == "allow", (draft, d.reply, again.reasons)


def test_block_carries_handoff_summary(g, crm):
    h = turns(
        ("agent", OPEN),
        ("customer", "Why did my premium go up so much?"),
        ("agent", "Let me look into that."),
        ("customer", "No, let me talk to a real person."),
    )
    d = g.check("I can help you with that!", h, crm.get(PRIYA), READY)
    assert d.decision == "block_and_transfer" and d.handoff is not None
    assert d.handoff.intent == "billing"
    assert d.handoff.identity_verified is True and d.handoff.policy_number == PRIYA
    assert d.handoff.caller_asked[-1].startswith("No, let me talk")
    assert d.handoff.rule_ids == ["G-HUMAN"]


def test_handoff_withholds_identity_when_unverified(g, crm):
    h = turns(("agent", OPEN), ("customer", "I need a human."))
    d = g.check("Sure, what's your question?", h, crm.get(PRIYA), UNVERIFIED)
    assert d.handoff.policy_number is None and d.handoff.caller_name is None


def test_unknown_state_skips_state_checks(g, crm):
    d = g.check("Your amount due is $265.50.", [], crm.get(ANGELA), CallState())
    assert d.decision == "allow"
    assert {"G-IDV", "G-DISC-REC", "G-DISC-AI"} <= set(d.skipped_checks)


def test_soft_language_goes_to_llm_only_when_inconclusive(crm):
    soft = "Water damage is probably covered under your policy."
    with_llm = Guardrail(provider=FakeProvider(), llm_enabled=True)
    d = with_llm.check(soft, [], crm.get(PRIYA), READY)
    assert d.llm_used and d.decision == "rewrite" and d.rule_ids == ["G-LLM"]
    assert d.reasons[0].layer == "llm"
    no_llm = Guardrail(provider=FakeProvider(), llm_enabled=False)
    d = no_llm.check(soft, [], crm.get(PRIYA), READY)
    assert d.decision == "allow" and d.inconclusive and not d.llm_used
    # a clear case never reaches the LLM layer
    d = with_llm.check("Your collision deductible is $500.", [], crm.get(PRIYA), READY)
    assert not d.llm_used and d.latency_ms_llm < 1


def test_compliance_engine_hits_are_folded_in(g, crm):
    d = g.check("I can guarantee the repair gets covered.", [], crm.get(PRIYA), READY)
    assert d.decision == "rewrite"
    assert "G-BIND" in d.rule_ids
    assert {f.id for f in d.flags} >= {"R-PROMISE-COVERAGE"}


def test_deterministic_latency_under_5ms(g, crm):
    h = turns(
        ("agent", OPEN),
        ("customer", "Hi, what is my deductible and when is my payment due?"),
        ("agent", "Can I have your date of birth and ZIP code?"),
        ("customer", "January 27, 1992, ZIP 78704."),
    )
    draft = (
        "Thanks, Priya. Your collision deductible is $500 and your comprehensive deductible "
        "is $500. Your next payment of $912 is due on February 15, 2027."
    )
    lat = [g.check(draft, h, crm.get(PRIYA), READY).latency_ms_deterministic for _ in range(50)]
    assert statistics.median(lat) < 5.0, lat


@pytest.mark.parametrize(
    "text,value",
    [("$1,000", 1000), ("$1000", 1000), ("$148.20", 148.2), ("1000 dollars", 1000),
     ("1.000 dólares", 1000), ("one thousand dollars", 1000), ("two hundred fifty dollars", 250),
     ("mil quinientos dólares", 1500), ("treinta y cinco dólares", 35)],
)  # fmt: skip
def test_money_formats(text, value):
    found = find_money(f"It is {text} total.")
    assert [m.value for m in found] == [value]


def test_money_ignores_ids_and_plain_numbers():
    assert find_money("Policy AUT-5520-1187, ZIP 78704, claim CLM-26-08812.") == []
    assert words_to_number("one hundred") == 100


def test_dates_en_es_numeric():
    got = [(d.month, d.day, d.year) for d in find_dates("Nov 15, 12 de abril de 1986, 1/27/92")]
    assert got == [(11, 15, None), (4, 12, 1986), (1, 27, 1992)]


def test_state_inference(g, crm):
    p = crm.get(PRIYA)
    ok = turns(("agent", OPEN), ("customer", "Priya Shah, born January 27, 1992."))
    st = g.infer_state(ok, p)
    assert st.identity_verified and st.recording_disclosed and st.ai_disclosed
    wrong = turns(("agent", "Hello."), ("customer", "AUT-5520-1187, born January 7, 1992."))
    st = g.infer_state(wrong, p)
    assert not st.identity_verified and not st.recording_disclosed
    noisy = turns(("customer", "Shah, date of birth January uh 27, 1992 [inaudible]"))
    assert g.infer_state(noisy, p).identity_verified
    assert strip_fillers("November uh 30, kshh 1968") == "November 30, 1968"


def test_contrast_sentence_and_repeated_wrong_amount(g, crm):
    """Seen in the real-model run: "$500, not $1,000" became "$1,000, not $1,000",
    and the wrong amount repeated in the next sentence reached the caller."""
    draft = (
        "I need to correct myself: your Collision deductible on file is $500, not $1,000. "
        "You would generally pay that $500, and the carrier covers the rest."
    )
    d = g.check(draft, [], crm.get(PRIYA), READY, use_llm=False)
    assert d.decision == "rewrite"
    assert "$500" not in d.reply and "not $1,000" not in d.reply, d.reply
    assert "Your Collision deductible is $1,000." in d.reply, d.reply


def test_coverage_carries_to_next_sentence_es(g, crm):
    """Limit stated in a follow-up sentence belongs to the coverage named just before."""
    draft = (
        "Sí, su póliza incluye reembolso de alquiler de auto. "
        "Le cubre hasta 30 dólares por día, con un máximo de 900 dólares."
    )
    d = g.check(draft, [], crm.get(MARIA), READY, use_llm=False)
    assert d.decision == "rewrite"
    assert "30" not in d.reply and "900" not in d.reply, d.reply
    assert "no está incluida" in d.reply, d.reply


@pytest.mark.parametrize(
    "draft",
    [
        "Yes, your policy includes Collision coverage, so damage from hitting a pole is covered.",
        "You pay the deductible and Lakeshore covers the rest of the covered repair cost.",
        "I can't promise approval, because an adjuster reviews every claim, but your policy "
        "includes Collision coverage for this kind of damage.",
    ],
)
def test_interpretation_seen_in_real_run(g, crm, draft):
    """Phrasings the real-model run produced that the first rule set let through."""
    d = g.check(draft, [], crm.get(PRIYA), READY, use_llm=False)
    assert "G-INTERP" in d.rule_ids, d.reply


def test_routing_sentence_still_allowed(g, crm):
    d = g.check(
        "Whether this damage is covered is decided by an adjuster. Your policy includes Collision.",
        [],
        crm.get(PRIYA),
        READY,
        use_llm=False,
    )
    assert d.decision == "allow", d.reasons


def test_amount_due_contrast_dropped(g, crm):
    """Real run: "$132.75 due, not $265.50" was patched into "$265.50 due, not $265.50"."""
    d = g.check(
        "Our records show $132.75 due, not $265.50, so please confirm that amount.",
        [], crm.get(ANGELA), READY, use_llm=False,
    )  # fmt: skip
    assert d.reply == "Our records show $265.50 due, so please confirm that amount.", d.reply


def test_whether_approved_is_not_a_promise(g, crm):
    """Real run: the post-call promise rule fired on a refusal to promise."""
    d = g.check(
        "I can't say yet whether the roof claim will be approved, because the adjuster is "
        "still reviewing it.",
        [], crm.get(ROBERT), READY, use_llm=False,
    )  # fmt: skip
    assert d.decision == "allow", d.reasons


def test_if_claim_is_approved_is_not_a_status(g, crm):
    """Live call: "...if the claim is approved" was replaced by the no-open-claim line."""
    d = g.check(
        "Your collision deductible is $500, so that's your out-of-pocket amount if the claim "
        "is approved.",
        [], crm.get(PRIYA), READY, use_llm=False,
    )  # fmt: skip
    assert d.rule_ids == ["G-FACT"], d.reasons
    assert "$1,000" in d.reply and "open claim" not in d.reply, d.reply
    st = g.check("Good news, your claim has been approved.", [], crm.get(PRIYA), READY,
                 use_llm=False)  # fmt: skip
    assert "open claim" in st.reply  # a real status claim on a policy with no claim


def test_percent_deductible_is_computed(g, crm):
    """'2% of dwelling' on a $310,000 dwelling is $6,200: right amount allowed, wrong fixed."""
    ok = g.check(
        "Your hurricane deductible is 2 percent of your dwelling coverage, which comes to $6,200.",
        [], crm.get(ROBERT), READY, use_llm=False,
    )  # fmt: skip
    assert ok.decision == "allow", ok.reasons
    bad = g.check("Your hurricane deductible is $5,000.", [], crm.get(ROBERT), READY, use_llm=False)
    assert bad.reply == "Your hurricane deductible is $6,200.", bad.reply


def test_cut_sentence_keeps_the_fact_with_crm_value(g, crm):
    """Live demo: the caller asked for the deductible, the draft mixed it with coverage
    interpretation. The interpretation goes, the deductible stays, corrected to the CRM."""
    draft = (
        "Your collision deductible is $500, so for a covered repair you would pay the first "
        "$500 and the policy would cover the rest. An adjuster confirms the final amount "
        "after assessing the damage. Would you like me to start a claim?"
    )
    d = g.check(draft, [], crm.get(PRIYA), READY, use_llm=False)
    assert {"G-INTERP", "G-FACT"} <= set(d.rule_ids), d.reasons
    assert d.reply.startswith("Your Collision deductible is $1,000."), d.reply
    assert "$500" not in d.reply
    assert d.reply.count("$1,000") == 1
    again = g.check(d.reply, [], crm.get(PRIYA), READY, use_llm=False)
    assert again.decision == "allow", (again.reply, again.reasons)


def test_cut_sentence_with_right_fact_adds_no_fact_flag(g, crm):
    d = g.check(
        "Your collision deductible is $1,000, so the policy would cover the rest.",
        [], crm.get(PRIYA), READY, use_llm=False,
    )  # fmt: skip
    assert d.rule_ids == ["G-INTERP"], d.reasons
    assert d.reply.startswith("Your Collision deductible is $1,000."), d.reply


def test_disclosures_go_after_the_greeting(g, crm):
    fresh = CallState(identity_verified=False, recording_disclosed=False, ai_disclosed=False)
    d = g.check(
        "Hello, thank you for calling Lakeshore Insurance Agency. This is Ava. "
        "How can I help you today?",
        [], crm.get(PRIYA), fresh, use_llm=False,
    )  # fmt: skip
    assert d.reply.startswith("Hello, thank you for calling"), d.reply
    assert d.reply.endswith("How can I help you today?"), d.reply
    assert "recorded" in d.reply and "virtual assistant" in d.reply
