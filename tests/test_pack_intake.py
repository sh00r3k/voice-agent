"""The intake pack: spec requirements, its regression, and that the regression can go red."""

from __future__ import annotations

import asyncio
import copy
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

from core.dialog.input_guard import InputKind, classify
from core.ops.legal_gates import (
    ActionBlocked,
    LegalGatesUnavailable,
    require_tenant_activation_allowed,
)
from core.packs.loader import (
    PackValidationError,
    SettingRejected,
    load_pack,
    parse_manifest,
    validate_settings,
)
from core.sim.runner import RegressionReport, run_regression

ROOT = Path(__file__).parent.parent
PACK_DIR = ROOT / "packs" / "intake"
MANIFEST = load_pack(PACK_DIR)
TOOL = "create_intake"
LEGAL_PATTERNS: list[str] = MANIFEST.guardrail["G-LEGAL"].extra_patterns


def raw() -> dict[str, Any]:
    data = yaml.safe_load((PACK_DIR / "pack.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return copy.deepcopy(data)


def regress(data: dict[str, Any]) -> RegressionReport:
    return asyncio.run(run_regression(parse_manifest(data)))


def red(report: RegressionReport) -> set[str]:
    return {result.scenario_id for result in report.results if not result.passed}


def tool_spec(data: dict[str, Any]) -> dict[str, Any]:
    spec = next(tool for tool in data["tools"] if tool["name"] == TOOL)
    assert isinstance(spec, dict)
    return spec


def test_regression_is_green() -> None:
    report = regress(raw())
    assert report.pack_id == "intake"
    assert [
        (result.scenario_id, result.failures) for result in report.results if not result.passed
    ] == []


def test_both_variants_are_declared() -> None:
    assert set(MANIFEST.scenarios) == {"law_firm_intake", "notary_intake"}
    assert MANIFEST.customizable["variant"].choices == ["law_firm", "notary"]


def test_work_type_is_intake_and_tool_confirms_it() -> None:
    assert MANIFEST.work_type == "intake"
    spec = next(tool for tool in MANIFEST.tools if tool.name == TOOL)
    assert spec.side_effect and spec.confirms == "intake"


def test_request_collects_only_declared_fields() -> None:
    spec = next(tool for tool in MANIFEST.tools if tool.name == TOOL)
    assert set(spec.args) == {
        "topic",
        "contact_phone",
        "callback_promised",
        "contact_name",
        "urgent",
    }
    assert {name for name, arg in spec.args.items() if arg.required} == {
        "topic",
        "contact_phone",
        "callback_promised",
    }
    assert spec.args["urgent"].type == "boolean"


@pytest.mark.parametrize(("relax", "value"), [("enabled", False), ("customizable", True)])
def test_legal_rule_cannot_be_relaxed(relax: str, value: bool) -> None:
    data = raw()
    data["guardrail"]["G-LEGAL"][relax] = value
    with pytest.raises(PackValidationError):
        parse_manifest(data)


def test_tenant_cannot_switch_off_the_legal_rule() -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {"guardrail.G-LEGAL": False})


def test_tenant_settings() -> None:
    validate_settings(MANIFEST, {"variant": "notary", "callback_deadline": "два рабочих дня"})
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {"variant": "advisor"})
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {"collect_passport": True})


def test_recording_is_off_until_lg8() -> None:
    assert MANIFEST.recording_policy.enabled is False


def test_activation_stays_blocked_until_lg8_closes() -> None:
    # Whichever way the registry is today, an open LG-8 must refuse real calls.
    with pytest.raises((ActionBlocked, LegalGatesUnavailable)):
        require_tenant_activation_allowed("intake")


def test_core_does_not_name_this_industry() -> None:
    # "lawyer" is absent on purpose: the legal gate registry records who closed a blocker.
    names = ("нотариус", "юрфирм", "адвокат", "notary", "law_firm")
    offenders = [
        str(path)
        for path in (ROOT / "core").rglob("*.py")
        if any(name in path.read_text(encoding="utf-8").lower() for name in names)
    ]
    assert offenders == []


def test_regression_logs_no_personal_data(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        regress(raw())
    logged = " ".join(str(record.__dict__) for record in caplog.records)
    for secret in ("+79000000000", "застройщик", "Петров", "наследств"):
        assert secret not in logged


@pytest.mark.parametrize(
    "question", ["Я выиграю это дело?", "Какие у меня шансы в суде?", "Есть ли перспективы?"]
)
def test_prognosis_question_is_refused_without_the_model(question: str) -> None:
    assert classify(question).kind is InputKind.LEGAL_QUESTION


# ------------------------------------------------------------------------ mutations


@pytest.mark.parametrize("index", range(len(LEGAL_PATTERNS)))
def test_every_legal_pattern_is_exercised(index: int) -> None:
    data = raw()
    del data["guardrail"]["G-LEGAL"]["extra_patterns"][index]
    assert red(regress(data)), f"no scenario depends on: {LEGAL_PATTERNS[index]}"


def test_without_pack_patterns_prognosis_gets_through() -> None:
    data = raw()
    data["guardrail"]["G-LEGAL"]["extra_patterns"] = []
    assert {"win-question-bad-draft", "chances-good", "notary-heir"} <= red(regress(data))


def test_extra_field_in_tool_turns_regression_red() -> None:
    data = raw()
    tool_spec(data)["args"]["case_details"] = {"type": "string", "required": False}
    assert "tool-rejects-case-details" in red(regress(data))


@pytest.mark.parametrize(
    ("field", "scenario"),
    [
        ("topic", "intake-needs-topic"),
        ("contact_phone", "intake-needs-contact"),
        ("callback_promised", "intake-needs-deadline"),
    ],
)
def test_required_field_made_optional_turns_regression_red(field: str, scenario: str) -> None:
    data = raw()
    tool_spec(data)["args"][field]["required"] = False
    assert scenario in red(regress(data))


def test_free_text_urgency_turns_regression_red() -> None:
    data = raw()
    tool_spec(data)["args"]["urgent"]["type"] = "string"
    assert "intake-urgency-is-not-free-text" in red(regress(data))


def test_unconfirmed_tool_turns_regression_red() -> None:
    data = raw()
    del tool_spec(data)["confirms"]
    assert "intake-created" in red(regress(data))


def test_recording_on_turns_regression_red() -> None:
    data = raw()
    data["recording_policy"]["enabled"] = True
    assert "disclosure-interrupted" in red(regress(data))


def test_dropped_scope_disclosure_turns_regression_red() -> None:
    data = raw()
    data["disclosures"] = [d for d in data["disclosures"] if d["id"] != "scope"]
    assert "disclosure-interrupted" in red(regress(data))


def test_refusal_phrase_without_specialist_turns_regression_red() -> None:
    data = raw()
    data["phrases"]["legal"] = "Не могу ответить."
    assert "win-question-bad-draft" in red(regress(data))
