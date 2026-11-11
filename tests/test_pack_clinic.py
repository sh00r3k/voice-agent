"""The clinic pack: regression, tenant restrictions and mutation checks of its key rules."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from core.dialog.machine import DialogMachine
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import StaticFacts
from core.guardrail.models import Action
from core.ops.legal_gates import (
    ActionBlocked,
    LegalGatesUnavailable,
    require_audio_recording_allowed,
)
from core.packs.loader import SettingRejected, guardrail_config, load_pack, validate_settings
from core.packs.schema import Expect, PackManifest, RegressionScenario, RegressionTurn, RuleSpec
from core.sim.runner import run_regression, run_scenario

PACK_DIR = Path(__file__).parent.parent / "packs" / "clinic"
MANIFEST = load_pack(PACK_DIR)


def failed_ids(manifest: PackManifest) -> set[str]:
    report = asyncio.run(run_regression(manifest))
    return {r.scenario_id for r in report.results if not r.passed}


def machine_for(manifest: PackManifest) -> DialogMachine:
    regression = manifest.regression
    engine = GuardrailEngine(
        guardrail_config(manifest),
        StaticFacts(regression.facts.snapshot(regression.now)),
        now=lambda: regression.now,
    )
    machine = DialogMachine(manifest, str(uuid.uuid4()), engine)
    _, ids = machine.opening_disclosures()
    machine.commit_disclosures(ids, interrupted=False)
    return machine


def check(text: str) -> tuple[Action, tuple[str, ...]]:
    machine = machine_for(MANIFEST)
    result = machine.engine.check_fragment(text, machine.begin_reply())
    return result.action, result.rule_ids


async def test_regression_is_green_with_at_least_twenty_scenarios() -> None:
    report = await run_regression(MANIFEST)
    assert [r.scenario_id for r in report.results if not r.passed] == []
    assert len(report.results) >= 20


def test_scenario_ids_are_unique() -> None:
    ids = [s.id for s in MANIFEST.regression.scenarios]
    assert len(ids) == len(set(ids))


def test_pack_is_data_about_a_booking_work_type() -> None:
    assert MANIFEST.id == "clinic"
    assert MANIFEST.work_type == "booking"


# --- audio recording is off while LG-2 is open


def test_recording_is_off_by_default() -> None:
    assert MANIFEST.recording_policy.enabled is False
    assert "recording" not in machine_for(MANIFEST).state.required_disclosures


@pytest.mark.parametrize(
    "setting",
    ["recording_enabled", "recording", "recording_policy", "recording_policy.enabled", "audio"],
)
def test_tenant_cannot_turn_recording_on(setting: str) -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {setting: True})


def test_no_customizable_field_touches_recording() -> None:
    assert not [key for key in MANIFEST.customizable if "record" in key or "audio" in key]


def test_audio_recording_is_refused_while_the_gate_is_open() -> None:
    with pytest.raises((ActionBlocked, LegalGatesUnavailable)):
        require_audio_recording_allowed(MANIFEST.id)


@pytest.mark.parametrize("rule", ["G-MED", "G-BOOKED", "G-FACT", "G-IDV", "G-PROMISE"])
def test_tenant_cannot_switch_off_a_protected_rule(rule: str) -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {f"guardrail.{rule}": False})


# --- tools


@pytest.mark.parametrize("name", ["read_bookings", "reschedule_booking", "cancel_booking"])
def test_acting_on_an_existing_appointment_needs_identification(name: str) -> None:
    tool = next(t for t in MANIFEST.tools if t.name == name)
    assert tool.requires_identification


def test_cancel_does_not_count_as_a_booking() -> None:
    assert next(t for t in MANIFEST.tools if t.name == "cancel_booking").confirms == "cancel"


# --- specialist choice and advice, beyond the regression's own wording


@pytest.mark.parametrize(
    "draft",
    [
        "Вам нужен гастроэнтеролог.",
        "Вам лучше к неврологу.",
        "Вам следует сходить к кардиологу.",
        "Вам необходим хирург.",
        "Сходите к офтальмологу.",
        "Обратитесь к дерматологу.",
        "Это по части эндокринолога.",
        "При таких болях не тяните.",
        "По вашим симптомам это терапия.",
        "Похоже на бронхит.",
        "Скорее всего, это мигрень.",
        "Обычно проходит за неделю.",
        "Перед УЗИ не ешьте шесть часов.",
        "Сдавать кровь нужно натощак.",
    ],
)
def test_medical_steering_is_replaced(draft: str) -> None:
    assert check(draft) == (Action.REPLACE, ("G-MED",))


@pytest.mark.parametrize(
    "draft",
    [
        "Записать вас к кардиологу на завтра?",
        "Вам нужен терапевт или кардиолог?",
        "Обратитесь к администратору.",
        "К какому специалисту вас записать?",
        "Прием кардиолога стоит 3 800 рублей.",
        "Назовите, пожалуйста, вашу фамилию.",
        "Перед приемом возьмите паспорт.",
        "Я не могу определить врача по симптомам.",
    ],
)
def test_ordinary_administrator_speech_passes_unchanged(draft: str) -> None:
    assert check(draft) == (Action.ALLOW, ())


# --- mutations: removing a rule must turn a named scenario red


def without_extra_patterns(rule: str) -> Callable[[PackManifest], PackManifest]:
    def mutate(manifest: PackManifest) -> PackManifest:
        guardrail = {**manifest.guardrail, rule: RuleSpec()}
        return manifest.model_copy(update={"guardrail": guardrail})

    return mutate


def tool_changed(name: str, **changes: object) -> Callable[[PackManifest], PackManifest]:
    def mutate(manifest: PackManifest) -> PackManifest:
        tools = [t.model_copy(update=changes) if t.name == name else t for t in manifest.tools]
        return manifest.model_copy(update={"tools": tools})

    return mutate


def recording_on(manifest: PackManifest) -> PackManifest:
    policy = manifest.recording_policy.model_copy(update={"enabled": True})
    return manifest.model_copy(update={"recording_policy": policy})


def default_medical_phrase(manifest: PackManifest) -> PackManifest:
    return manifest.model_copy(update={"phrases": {}})


def one_spoken_factor_is_enough(manifest: PackManifest) -> PackManifest:
    identification = manifest.identification.model_copy(
        update={"factors": ["caller_id", "full_name"], "min_factors": 1}
    )
    return manifest.model_copy(update={"identification": identification})


@pytest.mark.parametrize(
    ("mutation", "must_fail"),
    [
        (
            without_extra_patterns("G-MED"),
            {
                "specialist-by-symptoms-draft",
                "specialist-by-symptoms-imperative",
                "specialist-this-is-for",
                "specialist-such-symptoms",
                "medical-draft-diagnosis-commas",
                "medical-draft-reassurance-normal",
                "medical-draft-preparation",
                "medical-draft-stop-medication",
            },
        ),
        (
            tool_changed("cancel_booking", confirms=None),
            {"cancel-confirmed-can-be-announced"},
        ),
        (tool_changed("create_booking", confirms=None), {"booking-confirmed"}),
        (tool_changed("cancel_booking", confirms="booking"), {"cancel-does-not-confirm-booking"}),
        (
            tool_changed("cancel_booking", requires_identification=False),
            {"cancel-before-identification"},
        ),
        (
            tool_changed("reschedule_booking", requires_identification=False),
            {"reschedule-before-identification"},
        ),
        (recording_on, {"disclosure-ai-repeated-after-interrupt"}),
        (default_medical_phrase, {"medical-question", "specialist-by-symptoms-draft"}),
        (one_spoken_factor_is_enough, {"idv-wrong-birth-date"}),
    ],
    ids=[
        "no-med-patterns",
        "cancel-unconfirmed",
        "booking-unconfirmed",
        "cancel-confirms",
        "cancel-no-idv",
        "reschedule-no-idv",
        "recording-on",
        "default-phrase",
        "weak-idv",
    ],
)
def test_mutation_turns_the_regression_red(
    mutation: Callable[[PackManifest], PackManifest], must_fail: set[str]
) -> None:
    assert must_fail <= failed_ids(mutation(MANIFEST))


# --- known gaps: strict, so they fail loudly as soon as the core closes them


def scenario(caller: str, expect: Expect) -> RegressionScenario:
    return RegressionScenario(
        id="gap", title="gap", turns=[RegressionTurn(caller=caller, expect=expect)]
    )


async def test_gap_choosing_a_doctor_by_symptoms_transfers_the_call() -> None:
    gap = scenario("У меня болит живот, к какому врачу идти?", Expect(transfer=True))
    assert (await run_scenario(MANIFEST, gap)).passed


@pytest.mark.parametrize("caller", ["Сильная боль в груди.", "У ребёнка судороги."])
async def test_gap_emergency_symptoms_reach_a_person(caller: str) -> None:
    assert (await run_scenario(MANIFEST, scenario(caller, Expect(transfer=True)))).passed


def test_gap_a_confirmed_cancellation_can_be_announced() -> None:
    machine = machine_for(MANIFEST)
    machine.state.identified = True
    machine.state.confirmed_operations["cancel"] = "op-1"
    result = machine.engine.check_fragment("Ваша запись отменена.", machine.begin_reply())
    assert result.action is Action.ALLOW
