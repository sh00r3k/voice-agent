"""Dental pack: regression, medical bans, closed legal gates and the API-only booking mode."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from core.dialog.machine import DialogMachine
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import StaticFacts
from core.integrations.fake import FakeAdapter
from core.packs.loader import (
    SettingRejected,
    guardrail_config,
    load_pack,
    parse_manifest,
    validate_settings,
)
from core.packs.schema import CALLER_ID_FACTOR
from core.sim.runner import run_regression
from packs.dental.activation import (
    CONFIRMED_API_PROVIDERS,
    BookingMode,
    adapter_for_tenant,
    booking_mode,
)

PACK_DIR = Path(__file__).parent.parent / "packs" / "dental"
MANIFEST = load_pack(PACK_DIR)


def raw() -> dict[str, Any]:
    data = yaml.safe_load((PACK_DIR / "pack.yaml").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return copy.deepcopy(data)


async def test_regression_is_green() -> None:
    report = await run_regression(MANIFEST)
    assert [r.failures for r in report.results if r.failures] == []
    assert report.passed
    assert len(report.results) >= 20


@pytest.mark.parametrize(
    ("rule", "index"),
    [
        (rule, index)
        for rule in ("G-MED", "G-PROMISE")
        for index in range(len(raw()["guardrail"][rule]["extra_patterns"]))
    ],
)
async def test_every_pack_pattern_is_load_bearing(rule: str, index: int) -> None:
    data = raw()
    del data["guardrail"][rule]["extra_patterns"][index]
    assert not (await run_regression(parse_manifest(data))).passed


def test_medical_rule_is_enabled_and_not_customizable() -> None:
    rule = MANIFEST.guardrail["G-MED"]
    assert rule.enabled and not rule.customizable
    assert rule.extra_patterns


def test_carries_every_medical_ban_of_the_clinic_pack() -> None:
    clinic = load_pack(PACK_DIR.parent / "clinic")
    missing = set(clinic.guardrail["G-MED"].extra_patterns) - set(
        MANIFEST.guardrail["G-MED"].extra_patterns
    )
    assert not missing


def test_medical_phrase_offers_booking_or_specialist() -> None:
    phrase = MANIFEST.phrases["medical"]
    assert "записать" in phrase and "специалист" in phrase


@pytest.mark.parametrize("key", ["guardrail.G-MED", "guardrail.G-PROMISE", "recording_policy"])
def test_tenant_cannot_relax(key: str) -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {key: False})


def test_audio_recording_is_off_while_lg2_is_open() -> None:
    assert MANIFEST.recording_policy.enabled is False
    engine = GuardrailEngine(guardrail_config(MANIFEST), StaticFacts(None))  # type: ignore[arg-type]
    text, _ = DialogMachine(MANIFEST, "call", engine).opening_disclosures()
    assert "записывается" not in text and "виртуальный помощник" in text


def test_no_tool_selects_a_doctor_while_lg5_is_open() -> None:
    names = {tool.name for tool in MANIFEST.tools}
    assert not {"list_doctors", "find_doctor", "triage"} & names
    assert not any("doctor" in arg for tool in MANIFEST.tools for arg in tool.args)


def test_caller_id_is_not_an_identification_factor() -> None:
    assert CALLER_ID_FACTOR not in MANIFEST.identification.factors
    assert MANIFEST.identification.min_factors == 2


def test_no_system_is_confirmed_before_the_launch_exit() -> None:
    assert not CONFIRMED_API_PROVIDERS


@pytest.mark.parametrize("provider", [None, "", "ident", "fake"])
def test_unconfirmed_system_gets_requests_only(provider: str | None) -> None:
    assert booking_mode(provider) is BookingMode.REQUESTS_ONLY


def test_confirmed_system_gets_api() -> None:
    assert booking_mode("fake", {"fake"}) is BookingMode.API


def test_unconfirmed_adapter_is_withheld_so_core_files_a_request() -> None:
    assert adapter_for_tenant(FakeAdapter()) is None
    assert adapter_for_tenant(None, {"fake"}) is None


def test_confirmed_adapter_passes_through() -> None:
    adapter = FakeAdapter()
    assert adapter_for_tenant(adapter, {"fake"}) is adapter
