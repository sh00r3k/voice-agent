"""The orders pack: catalog facts, read-back before placing, no card by voice, and peak load."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Any

import pytest

from core.dialog.gateway import ToolGateway
from core.dialog.machine import DialogMachine
from core.dialog.regenerate import run_reply
from core.guardrail.engine import GuardrailEngine
from core.guardrail.models import ReplyState
from core.packs.loader import guardrail_config, load_pack, validate_settings
from core.sim.runner import run_regression
from packs.orders.card_guard import STOP_PHRASE, CardGuard
from packs.orders.catalog import (
    Catalog,
    CatalogRejected,
    InMemoryStockLedger,
    parse_catalog_csv,
)
from packs.orders.peak import FakeSink, run_peak, summarize
from packs.orders.session import OrderRejected, OrderSession, PeakPolicy, PlacedOrder

PACK_DIR = Path(__file__).parent.parent / "packs" / "orders"
MANIFEST = load_pack(PACK_DIR)
NOW = datetime(2027, 3, 7, 9, 0, tzinfo=UTC)
CSV = (
    "sku,name,aliases,price_minor,stock,kind\n"
    "roses,Букет роз,розы,350000,2,item\n"
    "tulips,Букет тюльпанов,тюльпаны,210000,0,item\n"
    "noprice,Венок,,,5,item\n"
    "delivery,Доставка,,50000,0,fee\n"
)
ARGS: dict[str, Any] = {
    "items": "roses:1",
    "street": "ул. Мира",
    "house": "12",
    "apartment": "5",
    "deliver_at": "2027-03-08T15:00:00+00:00",
    "contact_phone": "+79001234567",
}


def catalog() -> Catalog:
    return Catalog(
        tuple(parse_catalog_csv(CSV)), NOW, "ул. Садовая, д. 7", (time(8), time(22))
    )


class Harness:
    def __init__(self, *, peak: PeakPolicy | None = None, sink: Any = None) -> None:
        self.catalog = catalog()
        self.ledger = InMemoryStockLedger(self.catalog.stock_levels())
        self.sink = sink or FakeSink(0)
        self.call_id = str(uuid.uuid4())
        self.session = OrderSession(
            self.call_id, self.catalog, self.ledger, self.sink, now=lambda: NOW, peak=peak
        )
        self.engine = GuardrailEngine(
            guardrail_config(MANIFEST), self.session, now=lambda: NOW
        )
        self.machine = DialogMachine(MANIFEST, self.call_id, self.engine)
        _, opening = self.machine.opening_disclosures()
        self.machine.commit_disclosures(opening, interrupted=False)
        self.gateway = ToolGateway(MANIFEST.tools, self.session.handlers())

    async def tool(self, name: str, args: dict[str, Any] | None = None) -> Any:
        return await self.gateway.call(self.machine.state, name, args or {})

    async def say(self, draft: str, *, interrupted: bool = False) -> str:
        heard: list[str] = []

        async def emit(piece: str) -> None:
            heard.append(piece)

        async def generate(reason: str | None) -> AsyncIterator[str]:
            for token in draft.split(" "):
                yield token + " "

        reply = await run_reply(self.machine, generate, emit)
        self.machine.commit_reply(reply, interrupted=interrupted)
        self.session.note_bot(reply.text, interrupted=interrupted)
        return " ".join(heard)

    async def ready(self, args: dict[str, Any] | None = None) -> str:
        record = await self.tool("prepare_order", args or ARGS)
        assert record.ok, self.session.last_rejection
        spoken = await self.say(str(record.data["readback"]))
        self.session.note_caller("Да, всё верно")
        return spoken


# --------------------------------------------------------------------------- regression


async def test_regression_is_green() -> None:
    report = await run_regression(MANIFEST)
    assert report.passed, [(r.scenario_id, r.failures) for r in report.results if r.failures]
    assert len(report.results) >= 30


def test_variants_and_peak_are_tenant_settings() -> None:
    validate_settings(MANIFEST, {"variant": "florist", "peak_mode": True})
    assert MANIFEST.work_type == "order"
    assert {"order_florist", "order_pet_store", "order_delivery"} <= set(MANIFEST.scenarios)


def test_no_tool_accepts_card_data() -> None:
    for tool in MANIFEST.tools:
        for name in tool.args:
            assert not any(part in name for part in ("card", "pan", "cvv", "cvc"))


# --------------------------------------------------------------------------- catalog


def test_bad_row_rejects_the_whole_upload_without_echoing_it() -> None:
    bad = CSV + "secret-sku,Товар,,not-a-number,1,item\n"
    with pytest.raises(CatalogRejected) as error:
        parse_catalog_csv(bad)
    assert "not-a-number" not in str(error.value)
    assert "row 5" in str(error.value)


def test_duplicate_sku_and_empty_upload_are_rejected() -> None:
    with pytest.raises(CatalogRejected):
        parse_catalog_csv(CSV + "roses,Ещё,,100,1,item\n")
    with pytest.raises(CatalogRejected):
        parse_catalog_csv("sku,name,aliases,price_minor,stock,kind\n")


async def test_absent_item_is_reported_with_an_offer_of_a_person() -> None:
    h = Harness()
    record = await h.tool("find_item", {"query": "орхидеи"})
    assert record.ok and record.data == {"found": False, "offer_transfer": True}


async def test_sold_out_item_is_found_but_not_available() -> None:
    h = Harness()
    record = await h.tool("find_item", {"query": "тюльпаны"})
    assert record.data["available"] is False and record.data["offer_transfer"] is True


# --------------------------------------------------------------------------- spec: address


@pytest.mark.parametrize(
    "patch",
    [
        {"house": ""},
        {"house": "не знаю"},
        {"street": ""},
        {"street": "ул. "},
        {"apartment": ""},
    ],
)
async def test_incomplete_address_blocks_the_order(patch: dict[str, str]) -> None:
    h = Harness()
    record = await h.tool("prepare_order", {**ARGS, **patch})
    assert not record.ok
    assert h.session.last_rejection == "order.address_incomplete"
    placed = await h.tool("create_order")
    assert not placed.ok and h.session.last_rejection == "order.no_draft"
    assert h.sink.deliveries == {}


async def test_missing_house_argument_never_reaches_the_handler() -> None:
    h = Harness()
    args = {k: v for k, v in ARGS.items() if k != "house"}
    record = await h.tool("prepare_order", args)
    assert not record.ok and record.error == "tool.bad_args"


# --------------------------------------------------------------------------- spec: read-back


async def test_read_back_names_items_address_time_contact_total_unchanged() -> None:
    h = Harness()
    spoken = await h.ready()
    for part in ("Букет роз", "3 500", "Доставка", "Мира, дом 12, квартира 5", "8 марта", "15:00",
                 "4567", "Сумма заказа 4 000"):  # fmt: skip
        assert part in spoken, spoken
    assert not h.machine.state.history[-1][1].startswith("Точных")


async def test_order_is_placed_only_after_read_back_and_yes() -> None:
    h = Harness()
    await h.tool("prepare_order", ARGS)
    assert not (await h.tool("create_order")).ok
    assert h.session.last_rejection == "order.not_read_back"
    assert h.sink.deliveries == {}


async def test_interrupted_read_back_does_not_count() -> None:
    h = Harness()
    record = await h.tool("prepare_order", ARGS)
    await h.say(str(record.data["readback"]), interrupted=True)
    h.session.note_caller("Да")
    assert not (await h.tool("create_order")).ok
    assert h.session.last_rejection == "order.not_read_back"


async def test_rewritten_read_back_does_not_count() -> None:
    h = Harness()
    await h.tool("prepare_order", ARGS)
    await h.say("Сумма заказа 9 999 рублей.")
    h.session.note_caller("Да")
    assert not (await h.tool("create_order")).ok


@pytest.mark.parametrize("answer", ["Нет, адрес другой", "Подождите", "Хорошо бы к вечеру"])
async def test_anything_but_yes_does_not_confirm(answer: str) -> None:
    h = Harness()
    record = await h.tool("prepare_order", ARGS)
    await h.say(str(record.data["readback"]))
    h.session.note_caller(answer)
    assert not (await h.tool("create_order")).ok
    assert h.session.last_rejection == "order.not_confirmed"


async def test_a_new_draft_voids_the_confirmation() -> None:
    h = Harness()
    await h.ready()
    await h.tool("prepare_order", {**ARGS, "items": "roses:2"})
    assert not (await h.tool("create_order")).ok
    assert h.session.last_rejection == "order.not_read_back"


async def test_claim_of_placed_order_needs_a_real_operation() -> None:
    h = Harness()
    assert "оформляет администратор" in await h.say("Заказ принят.")
    await h.ready()
    assert (await h.tool("create_order")).ok
    assert "принят" in await h.say("Заказ принят.")


# --------------------------------------------------------------------------- spec: catalog facts


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ({"items": "orchid:1"}, "order.unknown_item"),
        ({"items": "delivery:1"}, "order.unknown_item"),
        ({"items": "noprice:1"}, "order.no_price"),
        ({"items": "roses:0"}, "order.bad_items"),
        ({"items": "roses:1,roses:1"}, "order.bad_items"),
        ({"deliver_at": "2027-03-08T23:30:00+00:00"}, "order.bad_time"),
        ({"deliver_at": "2026-03-08T15:00:00+00:00"}, "order.bad_time"),
        ({"deliver_at": "2027-03-08T15:00:00"}, "order.bad_time"),
        ({"contact_phone": "позвоните мне"}, "order.bad_contact"),
    ],
)
async def test_order_fields_are_checked_against_the_catalog(
    patch: dict[str, str], code: str
) -> None:
    h = Harness()
    assert not (await h.tool("prepare_order", {**ARGS, **patch})).ok
    assert h.session.last_rejection == code


async def test_total_is_computed_and_a_wrong_total_is_corrected() -> None:
    h = Harness()
    record = await h.tool("prepare_order", {**ARGS, "items": "roses:2"})
    assert record.data["total"] == "7500"
    assert "7 500" in await h.say("Сумма заказа 100 рублей.")


async def test_total_without_a_draft_is_not_spoken() -> None:
    h = Harness()
    spoken = await h.say("Сумма заказа 4 000 рублей.")
    assert "4 000" not in spoken and "запрос администратору" in spoken


async def test_guardrail_sees_live_stock_after_a_sell_out() -> None:
    h = Harness()
    await h.ready({**ARGS, "items": "roses:2"})
    assert (await h.tool("create_order")).ok
    reply: ReplyState = h.machine.begin_reply()
    result = h.engine.check_fragment("Букет роз есть в наличии.", reply)
    assert "нет в наличии" in result.text


# --------------------------------------------------------------------------- placing


async def test_repeat_places_once_and_reserves_once() -> None:
    h = Harness()
    await h.ready()
    first = await h.tool("create_order")
    second = await h.tool("create_order")
    assert first.ok and second.ok and first.operation_id == second.operation_id
    assert list(h.sink.deliveries.values()) == [1]
    assert h.ledger.remaining()["roses"] == 1


async def test_sold_out_is_refused_and_not_confirmed() -> None:
    h = Harness()
    await h.ready({**ARGS, "items": "tulips:1"})
    record = await h.tool("create_order")
    assert not record.ok and h.session.last_rejection == "order.sold_out"
    assert "order" not in h.machine.state.confirmed_operations


async def test_failed_delivery_returns_the_stock_and_can_be_retried() -> None:
    class Flaky(FakeSink):
        def __init__(self) -> None:
            super().__init__(0)
            self.failures = 1

        async def deliver(self, order: PlacedOrder, key: str) -> str:
            if self.failures:
                self.failures -= 1
                raise OSError("synthetic outage")
            return await super().deliver(order, key)

    h = Harness(sink=Flaky())
    await h.ready()
    assert not (await h.tool("create_order")).ok
    assert h.session.last_rejection == "order.delivery_failed"
    assert h.ledger.remaining()["roses"] == 2
    assert (await h.tool("create_order")).ok
    assert h.ledger.remaining()["roses"] == 1


def test_reservation_is_all_or_nothing_and_release_restores() -> None:
    ledger = InMemoryStockLedger({"a": 1, "b": 0})
    assert ledger.reserve({"a": 1, "b": 1}, "k1") == "b"
    assert ledger.remaining()["a"] == 1
    assert ledger.reserve({"a": 1}, "k2") is None
    assert ledger.reserve({"a": 1}, "k2") is None
    assert ledger.remaining()["a"] == 0
    ledger.release("k2")
    assert ledger.remaining()["a"] == 1


async def test_peak_mode_limits_orders_per_delivery_hour() -> None:
    h = Harness(peak=PeakPolicy(window_capacity=0))
    await h.ready()
    assert not (await h.tool("create_order")).ok
    assert h.session.last_rejection == "order.window_full"
    assert h.ledger.remaining()["roses"] == 2


async def test_without_peak_mode_there_is_no_window_limit() -> None:
    h = Harness()
    await h.ready()
    assert (await h.tool("create_order")).ok


async def test_refusal_logs_only_codes(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    h = Harness()
    await h.tool("prepare_order", {**ARGS, "house": "не знаю"})
    await h.ready({**ARGS, "items": "tulips:1"})
    await h.tool("create_order")
    logged = caplog.text
    for secret in ("Мира", "79001234567", "4567"):
        assert secret not in logged
    assert "order.sold_out" in logged


def test_rejection_carries_only_a_code() -> None:
    assert str(OrderRejected("order.sold_out")) == "order.sold_out"


# --------------------------------------------------------------------------- spec: card


@pytest.mark.parametrize(
    ("utterance", "secret"),
    [
        ("Запишите карту 4276 3800 0000 0002", "4276"),
        ("номер карты четыре два семь шесть три восемь", "четыре два семь"),
        ("карта сорок два семьдесят шесть тридцать восемь", "сорок два"),
        ("4276380000000002", "4276380000000002"),
        ("четыре два семь шесть три восемь ноль ноль ноль ноль ноль ноль ноль ноль ноль два",
         "четыре"),
        ("Оплачу картой, cvv 123 и 4276", "4276"),
    ],
)  # fmt: skip
def test_card_dictation_is_stopped_and_masked(utterance: str, secret: str) -> None:
    verdict = CardGuard().screen(utterance)
    assert verdict.stopped and verdict.phrase == STOP_PHRASE
    assert secret not in verdict.text


def test_dictation_split_across_turns_stays_masked() -> None:
    guard = CardGuard()
    assert guard.screen("Номер карты 4276").stopped
    following = guard.screen("3800 0000")
    assert following.stopped and "3800" not in following.text


@pytest.mark.parametrize(
    "utterance",
    [
        "Двадцать пять роз, пожалуйста",
        "Улица Мира, дом 12, квартира 5",
        "Мой телефон 89001234567",
        "Телефон для открытки 89001234567",
        "Оплачу картой при получении",
        "Заказ номер 1042",
        "К восьмому марта к 18 часам",
    ],
)
def test_ordinary_order_speech_is_untouched(utterance: str) -> None:
    verdict = CardGuard().screen(utterance)
    assert not verdict.stopped and verdict.text == utterance


def test_phone_next_to_the_word_card_is_kept() -> None:
    assert not CardGuard().screen("Картой, телефон 89001234567").stopped


def test_screened_text_is_what_the_dialog_stores() -> None:
    h = Harness()
    verdict = CardGuard().screen("Карта 4276 3800 0000 0002")
    h.machine.on_caller(verdict.text)
    assert not any("4276" in text for _, text in h.machine.state.history)


# --------------------------------------------------------------------------- peak


async def test_peak_never_oversells_or_confirms_falsely() -> None:
    calls, stock = 80, 30
    out, sink, ledger = await run_peak(calls, stock, 1000, llm_s=0.005, sink_s=0.005)
    summary = summarize(out, sink, calls, stock)
    assert summary["placed"] == stock
    assert summary["refused"] == calls - stock
    assert summary["refusal_codes"] == {"order.sold_out": calls - stock}
    assert summary["duplicate_deliveries"] == 0
    assert summary["false_confirmations"] == 0
    assert summary["card_digits_stored"] == 0
    assert ledger.remaining()["roses"] == 0
    assert len(sink.deliveries) == stock


async def test_peak_window_capacity_caps_orders() -> None:
    out, sink, _ = await run_peak(40, 40, 7, llm_s=0.002, sink_s=0.002)
    assert out.placed == 7 and len(sink.deliveries) == 7
    assert out.refusal_codes == {"order.window_full": 33}


async def test_absent_item_does_not_inherit_the_previous_price() -> None:
    h = Harness()
    await h.say("Букет роз стоит 3 500 рублей.")
    spoken = await h.say("Орхидеи стоят 2 000 рублей.")
    assert "3 500" not in spoken and "2 000" not in spoken
