from callqa.factcheck import check_claim, find_coverage, parse_date, parse_money
from callqa.schemas import AgentClaim


def claim(field, value, cov=None):
    return AgentClaim(turn_index=1, quote="q", field=field, coverage_name=cov, value=value)


def test_parsers():
    assert parse_money("$1,104.00") == 1104.0
    assert parse_money("$500,") == 500.0
    d, has_year = parse_date("November 15")
    assert (d.month, d.day, has_year) == (11, 15, False)
    assert parse_date("2026-11-15")[1] is True


def test_coverage_lookup_by_alias(crm):
    pol = crm.get("HOM-7781-0034")
    assert find_coverage(pol, "sump pump backup").code == "WBU"
    assert find_coverage(pol, "flood insurance").code == "FLOOD"
    assert find_coverage(pol, "earthquake") is None


def test_deductible_mismatch_is_hallucination(crm):
    pol = crm.get("AUT-5520-1187")
    r = check_claim(claim("deductible", "$500", "Collision"), pol)
    assert r.verdict == "mismatch" and r.crm_value == "1000"
    assert check_claim(claim("deductible", "$1,000", "collision"), pol).verdict == "match"


def test_coverage_included_and_limits(crm):
    pol = crm.get("AUT-8843-3021")
    assert check_claim(claim("coverage_included", "yes", "rental car"), pol).verdict == "match"
    assert check_claim(claim("coverage_limit", "$40", "Rental reimb"), pol).verdict == "match"
    assert check_claim(claim("coverage_limit", "$1,200", "Rental"), pol).verdict == "match"
    assert check_claim(claim("coverage_limit", "$50", "Rental"), pol).verdict == "mismatch"
    home = crm.get("HOM-7781-0034")
    assert check_claim(claim("coverage_included", "yes", "Flood"), home).verdict == "mismatch"


def test_billing_fields(crm):
    pol = crm.get("AUT-4471-2290")
    assert check_claim(claim("amount_due", "$148.20"), pol).verdict == "match"
    assert check_claim(claim("due_date", "November 15"), pol).verdict == "match"
    assert check_claim(claim("due_date", "November 20"), pol).verdict == "mismatch"


def test_percentage_deductible_is_not_compared_as_dollars(crm):
    pol = crm.get("HOM-3302-9915")
    assert check_claim(claim("deductible", "$2", "hurricane"), pol).verdict == "unverifiable"


def test_claim_status(crm):
    pol = crm.get("HOM-3302-9915")
    assert check_claim(claim("claim_status", "under review"), pol).verdict == "match"
    assert check_claim(claim("claim_status", "approved"), pol).verdict == "mismatch"
    # real run: correct wording for an open claim was flagged as a hallucination
    for said in ("adjuster assigned", "no decision or payment date yet", "being evaluated"):
        assert check_claim(claim("claim_status", said), pol).verdict == "match", said
    assert check_claim(claim("claim_status", "paid"), pol).verdict == "mismatch"
