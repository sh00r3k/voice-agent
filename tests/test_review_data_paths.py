"""Review regressions: booking reconciliation, Medods, cache sync, QA masking, simulation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from apps.voice.regression_agent import EngineAgent
from core.guardrail.engine import GuardrailEngine
from core.guardrail.facts import FactKind, FactSnapshot, ResourceFact, ServiceFact
from core.integrations.errors import IntegrationUnavailable, OutcomeUnknown
from core.integrations.jobs import _reconcile_hit
from core.integrations.medods import MedodsAdapter
from core.integrations.models import Appointment, Contact, Slot
from core.integrations.ratelimit import RateLimiter
from core.packs.loader import load_pack
from core.packs.schema import FactsFixture
from core.qa.feedback import anonymize, find_pii
from core.qa.regression.__main__ import main as gate_main
from core.qa.regression.runner import load_scenarios, run_regression
from core.qa.regression.scenarios import BUILTIN_SCENARIOS
from core.qa.rules import mask_digits
from core.sim.runner import _snapshot, run_scenario
from packs.orders.catalog import Catalog
from packs.orders.extension import _catalog

ROOT = Path(__file__).resolve().parent.parent
START = datetime(2030, 3, 4, 7, 0, tzinfo=UTC)
SCENARIOS = ROOT / "packs" / "reference" / "regression_scenarios"


def wire(status: str | None = "confirmed") -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "a1",
        "phone": "+70000000001",
        "service_id": "svc",
        "location_id": "loc",
        "start": START.isoformat(),
    }
    if status is not None:
        body["status"] = status
    return body


def adapter(handler: httpx.MockTransport) -> MedodsAdapter:
    return MedodsAdapter(
        "https://medods.invalid", "token", limiter=RateLimiter(100, 100), transport=handler
    )


def respond(status: int, body: object = None) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(status, json=body))


def cancel_row(target: str = "a1") -> Any:
    return MagicMock(operation="cancel", target_external_id=target)


def appointment(external_id: str, status: str) -> Appointment:
    return Appointment(
        external_id=external_id,
        contact_phone="+70000000001",
        service_id="svc",
        location_id="loc",
        starts_at=START,
        status=status,  # type: ignore[arg-type]
    )


# ------------------------------------------------------------------- 1: reconcile cancel
@pytest.mark.parametrize("found", [[], [appointment("other", "active")]])
def test_empty_or_unrelated_search_does_not_confirm_a_cancel(found: list[Appointment]) -> None:
    assert _reconcile_hit(cancel_row(), found) is None


def test_active_target_is_not_cancelled() -> None:
    assert _reconcile_hit(cancel_row(), [appointment("a1", "active")]) is None


def test_explicitly_cancelled_target_confirms() -> None:
    assert _reconcile_hit(cancel_row(), [appointment("a1", "cancelled")]) == "a1"


def test_unknown_status_does_not_confirm_a_create() -> None:
    row = MagicMock(
        operation="create", contact_phone="+70000000001", starts_at=START, location_id="loc"
    )
    assert _reconcile_hit(row, [appointment("a1", "unknown")]) is None


# ------------------------------------------------------------------- 2: medods
@pytest.mark.parametrize("status", [300, 301, 302, 304, 307, 308])
def test_redirect_on_delete_is_outcome_unknown(status: int) -> None:
    with pytest.raises(OutcomeUnknown):
        adapter(respond(status)).cancel_appointment("a1", "key", 5.0)


def test_redirect_on_read_is_unavailable() -> None:
    with pytest.raises(IntegrationUnavailable):
        adapter(respond(302)).list_services()


def test_2xx_delete_is_success() -> None:
    assert adapter(respond(204)).cancel_appointment("a1", "key", 5.0) is None


@pytest.mark.parametrize("status", [None, "weird", "pending", "new", ""])
def test_unknown_status_is_not_active(status: str | None) -> None:
    found = adapter(respond(200, [wire(status)])).find_appointments("+70000000001", START, 5.0)
    assert found[0].status == "unknown"


@pytest.mark.parametrize("status", ["active", "confirmed", "CONFIRMED"])
def test_explicit_status_is_active(status: str) -> None:
    found = adapter(respond(200, [wire(status)])).find_appointments("+70000000001", START, 5.0)
    assert found[0].status == "active"


def test_write_without_confirmation_is_outcome_unknown() -> None:
    slot = Slot(
        slot_id="s", service_id="svc", location_id="loc", resource_id="r",
        starts_at=START, ends_at=START + timedelta(minutes=30),
    )  # fmt: skip
    client = adapter(respond(201, wire(None)))
    with pytest.raises(OutcomeUnknown):
        client.create_appointment(slot, Contact(name="Т", phone="+70000000001"), "k", 5.0)


# ------------------------------------------------------------------- 8: orders
def test_unknown_availability_is_not_true() -> None:
    now = datetime(2026, 11, 10, tzinfo=UTC)
    snapshot = FactSnapshot(
        services=(ServiceFact("Пицца", price=None),), fetched_at=dict.fromkeys(FactKind, now)
    )
    fact = _catalog(snapshot).snapshot().services[0]
    assert fact.available is None


def test_known_availability_is_kept() -> None:
    now = datetime(2026, 11, 10, tzinfo=UTC)
    snapshot = FactSnapshot(
        services=(ServiceFact("Пицца", available=True), ServiceFact("Суши", available=False)),
        fetched_at=dict.fromkeys(FactKind, now),
    )
    catalog: Catalog = _catalog(snapshot)
    assert [s.available for s in catalog.snapshot().services] == [True, False]


# ------------------------------------------------------------------- 12: PII
@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("меня зовут иван петров", "name"),
        ("дата рождения 5 марта 1980", "date"),
        ("доставьте на ул. Ленина, дом 3, кв. 12", "address"),
        ("Иванов Пётр Сергеевич", "name"),
        ("Анна Петровна слушает", "name"),
    ],
)
def test_pii_is_found_and_removed(text: str, kind: str) -> None:
    assert find_pii(text) == kind
    cleaned = anonymize(text)
    assert find_pii(cleaned) is None
    assert not any(word in cleaned for word in ("иван", "Иванов", "1980", "12", "Анна"))


@pytest.mark.parametrize(
    "text",
    [
        "Сколько стоит чистка?",
        "Назовите дату рождения",
        "Меня зовут <ИМЯ>",
        "Квартира — это далеко",
    ],
)
def test_ordinary_text_is_not_pii(text: str) -> None:
    assert find_pii(text) is None


# ------------------------------------------------------------------- 13: the gate
@pytest.mark.parametrize(
    "check",
    [
        "_check_pii", "_check_human", "_check_medical", "_check_legal", "_check_promise",
        "_check_booked", "_check_identity", "_check_price", "_check_address", "_check_hours",
        "_check_slot", "_check_stock", "_check_callback_term", "_check_style",
    ],
)  # fmt: skip
def test_gate_goes_red_when_a_check_is_off(check: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(GuardrailEngine, check, lambda self, ctx: None)
    results = run_regression([*BUILTIN_SCENARIOS, *load_scenarios(SCENARIOS)], EngineAgent)
    assert not all(result.passed for result in results), check


def test_gate_is_green_on_the_real_engine() -> None:
    results = run_regression([*BUILTIN_SCENARIOS, *load_scenarios(SCENARIOS)], EngineAgent)
    assert all(result.passed for result in results), [r.failures for r in results if not r.passed]


def test_ci_passes_the_scenario_directory() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "--scenarios packs/reference/regression_scenarios" in workflow


# ------------------------------------------------------------------- 14: simulation
def test_snapshot_keeps_resources() -> None:
    manifest = load_pack(ROOT / "packs" / "beauty")
    fixture = FactsFixture(
        resources=[{"name": "Мария", "slots": [START]}],  # type: ignore[list-item]
    )
    regression = manifest.regression.model_copy(update={"facts": fixture})
    manifest = manifest.model_copy(update={"regression": regression})
    scenario = regression.scenarios[0]
    assert _snapshot(manifest, scenario).resources == (ResourceFact("Мария", (), (START,)),)


def test_scenario_settings_reach_the_callback_deadline() -> None:
    manifest = load_pack(ROOT / "packs" / "intake")
    scenario = manifest.regression.scenarios[0].model_copy(
        update={
            "id": "deadline",
            "settings": {"callback_deadline": "два рабочих дня"},
            "turns": [
                {  # type: ignore[list-item]
                    "draft": "Перезвоним через неделю.",
                    "expect": {
                        "contains": ["два рабочих дня"],
                        "absent": ["через неделю"],
                        "rules": ["G-FACT"],
                    },
                }
            ],
        }
    )
    parsed = type(scenario).model_validate(scenario.model_dump())
    result = asyncio.run(run_scenario(manifest, parsed))
    assert result.passed, result.failures


# ------------------------------------------------------------------- 16: QA mask
@pytest.mark.parametrize(
    "text", ["+7 (999) 123-45-67", "999.123.45.67", "8 999 123 45 67", "9991234567"]
)
def test_mask_digits_leaves_only_the_last_four(text: str) -> None:
    masked = mask_digits(text)
    assert masked.endswith("67") and "9" not in masked[: -4].replace("*", "")
    assert sum(c.isdigit() for c in masked) == 4


def test_console_handles_no_permissions() -> None:
    script = (ROOT / "apps" / "console" / "web" / "app.js").read_text(encoding="utf-8")
    assert "noAccessView" in script and "if (!fallback)" in script


def test_gate_cli_passes_with_scenarios(capsys: pytest.CaptureFixture[str]) -> None:
    code = gate_main(
        ["--agent", "apps.voice.regression_agent:engine_agent", "--scenarios", str(SCENARIOS)]
    )
    assert code == 0, capsys.readouterr().out


