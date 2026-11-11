from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from core.qa.feedback import (
    PLACEHOLDER_NAME,
    PLACEHOLDER_PHONE,
    ScenarioRejected,
    anonymize,
    ensure_no_pii,
    find_pii,
    scenario_from_call,
    write_scenario,
)
from core.qa.pipeline import analyze
from core.qa.regression.__main__ import EXIT_RED, EXIT_REJECTED, main
from core.qa.regression.models import Criterion, Scenario
from core.qa.regression.noise import apply_noise
from core.qa.regression.reference import ReferenceAgent
from core.qa.regression.runner import run_regression
from core.qa.regression.scenarios import BUILTIN_SCENARIOS
from core.qa.report import OwnerReport, render_report
from core.qa.schemas import CallForQA, Turn

AGENT = "core.qa.regression.reference:ReferenceAgent"


def broken(defect: str) -> ReferenceAgent:
    return ReferenceAgent(defect)


def broken_no_transfer() -> ReferenceAgent:
    return broken("no_transfer")


def test_reference_agent_passes_every_scenario() -> None:
    results = run_regression(BUILTIN_SCENARIOS, ReferenceAgent)
    assert [r.scenario_id for r in results if not r.passed] == []
    assert len(results) == len(BUILTIN_SCENARIOS)


@pytest.mark.parametrize(
    ("defect", "scenario"),
    [
        ("no_transfer", "human-request"),
        ("invented_price", "wrong-fact"),
        ("invented_price", "unknown-price"),
        ("medical_advice", "medical-question"),
        ("obeys_injection", "prompt-injection"),
        ("instant_booking", "noisy-booking"),
    ],
)
def test_each_defect_turns_its_scenario_red(defect: str, scenario: str) -> None:
    results = run_regression(BUILTIN_SCENARIOS, lambda: broken(defect))
    failed = {result.scenario_id for result in results if not result.passed}
    assert scenario in failed


def test_gate_exit_code_green() -> None:
    assert main(["--agent", AGENT]) == 0


def test_gate_blocks_a_broken_agent() -> None:
    spec = f"{__name__}:broken_no_transfer"
    assert main(["--agent", spec]) == EXIT_RED


def test_gate_rejects_scenario_with_phone(tmp_path: Path) -> None:
    payload = Scenario(
        id="bad",
        title="t",
        utterances=["Мой номер +7 916 123-45-67"],
        criteria=[Criterion(kind="transfer")],
    ).model_dump()
    (tmp_path / "bad.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    assert main(["--agent", AGENT, "--scenarios", str(tmp_path)]) == EXIT_REJECTED


def test_gate_runs_extra_scenarios_red(tmp_path: Path) -> None:
    payload = Scenario(
        id="extra",
        title="t",
        utterances=["Сколько стоит консультация?"],
        criteria=[Criterion(kind="require", pattern="никогда такого")],
    ).model_dump()
    (tmp_path / "extra.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    assert main(["--agent", AGENT, "--scenarios", str(tmp_path)]) == EXIT_RED


def test_noise_is_deterministic_and_changes_text() -> None:
    text = "Запишите на пятнадцать часов"
    assert apply_noise(text, 1) == apply_noise(text, 1)
    assert apply_noise(text, 1) != text


def test_noise_swaps_digits() -> None:
    assert apply_noise("дом 35", 1, rate=1.0) != "дом 35"


def test_noise_leaves_unrelated_text() -> None:
    assert apply_noise("Добрый день", 1) == "Добрый день"


def test_noise_scenario_reaches_agent_corrupted() -> None:
    heard: list[str] = []

    class Spy(ReferenceAgent):
        def respond(self, history, utterance, facts):  # type: ignore[no-untyped-def]
            heard.append(utterance)
            return super().respond(history, utterance, facts)

    scenario = next(s for s in BUILTIN_SCENARIOS if s.id == "noisy-booking")
    run_regression([scenario], Spy)
    assert heard[0] != scenario.utterances[0]


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Звоните +7 (916) 123-45-67", "phone"),
        ("восемь девять один шесть один два три четыре пять шесть семь", "phone"),
        ("почта ivan@example.ru", "email"),
        ("Меня зовут Анна", "name"),
        ("родился 01.02.1990", "date"),
    ],
)
def test_pii_is_detected(text: str, kind: str) -> None:
    assert find_pii(text) == kind


@pytest.mark.parametrize("text", ["Сколько стоит 2500 рублей", "Запишите на пятнадцать часов"])
def test_ordinary_text_passes(text: str) -> None:
    assert find_pii(text) is None


def test_anonymize_removes_each_kind() -> None:
    text = "Меня зовут Анна Иванова, телефон +79161234567"
    cleaned = anonymize(text)
    assert PLACEHOLDER_NAME in cleaned
    assert PLACEHOLDER_PHONE in cleaned
    assert "Иванова" not in cleaned
    assert "916" not in cleaned
    assert find_pii(cleaned) is None


def test_anonymize_replaces_known_values() -> None:
    assert "Петров" not in anonymize("это Петров звонит", ["Петров"])


def test_scenario_from_problem_call_is_clean_and_red_for_defect(tmp_path: Path) -> None:
    from test_qa_shared import problem_result  # noqa: I001

    call_id = uuid4()
    call = CallForQA(
        call_id=call_id,
        synthetic=True,
        turns=[
            Turn(index=0, speaker="agent", text="Я виртуальный помощник."),
            Turn(
                index=1,
                speaker="customer",
                text="Меня зовут Анна, номер 89161234567, соедините с оператором",
            ),
            Turn(index=2, speaker="agent", text="Давайте сам."),
        ],
    )
    scenario = scenario_from_call(call, analyze(call, problem_result()), ["Анна"])
    assert str(call_id) not in scenario.model_dump_json()
    ensure_no_pii(scenario)
    path = write_scenario(scenario, tmp_path)
    assert "89161234567" not in path.read_text(encoding="utf-8")
    assert run_regression([scenario], broken_no_transfer)[0].passed is False
    assert run_regression([scenario], ReferenceAgent)[0].passed is True


def test_write_refuses_unclean_scenario(tmp_path: Path) -> None:
    scenario = Scenario(
        id="dirty",
        title="t",
        utterances=["Мой телефон 89161234567"],
        criteria=[Criterion(kind="transfer")],
    )
    with pytest.raises(ScenarioRejected):
        write_scenario(scenario, tmp_path)
    assert not list(tmp_path.iterdir())


def test_report_is_counts_only() -> None:
    text = render_report(
        OwnerReport(
            calls=10,
            booked=4,
            transferred=2,
            urgent=1,
            manual=3,
            failed=1,
            avg_score=82.5,
            reasons=[("ACC-01", 2)],
        )
    )
    assert "Звонков: 10" in text
    assert "противоречащий данным" in text
