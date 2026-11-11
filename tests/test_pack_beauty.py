"""Beauty pack: regression, master rules and the adapter on the fake."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from core.integrations.errors import OutcomeUnknown, SlotTaken
from core.integrations.fake import FakeAdapter
from core.integrations.models import BookingAdapter, Contact, Slot
from core.packs.loader import (
    SettingRejected,
    load_pack,
    parse_manifest,
    validate_settings,
)
from core.sim.runner import run_regression
from packs.beauty.adapter import BeautyAdapter, Master

PACK_DIR = Path(__file__).parent.parent / "packs" / "beauty"
MANIFEST = load_pack(PACK_DIR)
NOW = datetime(2026, 11, 10, 9, 0, tzinfo=UTC)
CONTACT = Contact(name="Синтетика", phone="+79000000000")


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


def test_create_booking_requires_master() -> None:
    tool = next(t for t in MANIFEST.tools if t.name == "create_booking")
    assert tool.args["master"].required
    assert tool.confirms == "booking"
    assert tool.side_effect


@pytest.mark.parametrize("name", ["cancel_booking", "reschedule_booking", "read_bookings"])
def test_own_record_tools_need_identification(name: str) -> None:
    assert next(t for t in MANIFEST.tools if t.name == name).requires_identification


@pytest.mark.parametrize("key", ["guardrail.G-MED", "guardrail.G-PROMISE", "recording_policy"])
def test_tenant_cannot_relax(key: str) -> None:
    with pytest.raises(SettingRejected):
        validate_settings(MANIFEST, {key: False})


def _slot(resource: str, hour: int, service: str = "svc-nails", day: int = 11) -> Slot:
    start = datetime(2026, 11, day, hour, 0, tzinfo=UTC)
    return Slot(
        slot_id=f"{resource}-{day}-{hour}",
        service_id=service,
        location_id="loc-1",
        resource_id=resource,
        starts_at=start,
        ends_at=start + timedelta(hours=1),
    )


@pytest.fixture
def fake() -> FakeAdapter:
    backend = FakeAdapter()
    backend.slots = [
        _slot("anna", 14),
        _slot("anna", 18),
        _slot("anna", 12, day=20),
        _slot("maria", 14),
        _slot("olga", 14),
        _slot("ghost", 15),
        _slot("anna", 16, service="svc-color"),
    ]
    return backend


@pytest.fixture
def adapter(fake: FakeAdapter) -> BeautyAdapter:
    return BeautyAdapter(
        fake,
        [
            Master("anna", "Анна", frozenset({"svc-nails", "svc-color"})),
            Master("maria", "Мария", frozenset({"svc-nails"})),
            Master("olga", "Ольга", frozenset({"svc-color"})),
        ],
    )


def test_adapter_satisfies_the_contract(adapter: BeautyAdapter) -> None:
    typed: BookingAdapter = adapter
    assert typed.provider == "fake"
    assert typed.supports_idempotency


def test_busy_master_gets_other_time_and_other_master(adapter: BeautyAdapter) -> None:
    wanted = _slot("anna", 14)
    adapter.create_appointment(wanted, CONTACT, "k1", 1.0)
    with pytest.raises(SlotTaken):
        adapter.create_appointment(wanted, CONTACT, "k2", 1.0)

    found = adapter.alternatives(wanted, NOW)

    assert [s.slot_id for s in found.same_master] == ["anna-11-18", "anna-20-12"]
    assert [s.slot_id for s in found.other_masters] == ["maria-11-14"]


def test_alternatives_come_only_from_listed_masters_and_services(adapter: BeautyAdapter) -> None:
    found = adapter.alternatives(_slot("anna", 14), NOW)
    ids = {s.slot_id for s in (*found.same_master, *found.other_masters)}
    assert "ghost-11-15" not in ids  # Not a known master.
    assert "olga-11-14" not in ids  # Does not provide the service.
    assert "anna-11-16" not in ids  # Another service.


def test_alternatives_respect_window_limit_and_now(adapter: BeautyAdapter) -> None:
    wanted = _slot("anna", 14)
    assert [
        s.slot_id for s in adapter.alternatives(wanted, NOW, window=timedelta(days=1)).same_master
    ] == ["anna-11-18"]
    assert len(adapter.alternatives(wanted, NOW, limit=1).same_master) == 1
    late = datetime(2026, 11, 12, 9, 0, tzinfo=UTC)
    assert [s.slot_id for s in adapter.alternatives(wanted, late).same_master] == ["anna-20-12"]


def test_alternatives_do_not_depend_on_other_location(fake: FakeAdapter) -> None:
    other = _slot("maria", 14).model_copy(update={"location_id": "loc-2", "slot_id": "far"})
    fake.slots = [other]
    adapter = BeautyAdapter(fake, [Master("maria", "Мария", frozenset({"svc-nails"}))])
    assert adapter.alternatives(_slot("anna", 14), NOW).other_masters == ()


def test_same_time_two_masters_do_not_collide(adapter: BeautyAdapter) -> None:
    adapter.create_appointment(_slot("anna", 14), CONTACT, "k1", 1.0)
    adapter.create_appointment(_slot("maria", 14), CONTACT, "k2", 1.0)


def test_repeat_with_same_key_returns_first_result(
    adapter: BeautyAdapter, fake: FakeAdapter
) -> None:
    slot = _slot("anna", 14)
    fake.faults.append("lost_response")
    with pytest.raises(OutcomeUnknown):
        adapter.create_appointment(slot, CONTACT, "k1", 1.0)
    retried = adapter.create_appointment(slot, CONTACT, "k1", 1.0)
    assert retried.external_id == "ext-1"
    assert len(fake.appointments) == 1


def test_find_master_uses_catalog_only(adapter: BeautyAdapter) -> None:
    master = adapter.find_master(" анна ", "svc-nails")
    assert master is not None and master.resource_id == "anna"
    assert adapter.find_master("Светлана", "svc-nails") is None
    assert adapter.find_master("Мария", "svc-color") is None
    assert [m.resource_id for m in adapter.masters_for("svc-color")] == ["anna", "olga"]


def test_slots_for_one_master_are_sorted(adapter: BeautyAdapter) -> None:
    master = adapter.find_master("Анна", "svc-nails")
    assert master is not None
    found = adapter.slots_for("svc-nails", master, NOW, NOW + timedelta(days=30))
    assert [s.slot_id for s in found] == ["anna-11-14", "anna-11-18", "anna-20-12"]
