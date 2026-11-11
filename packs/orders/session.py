"""One call's order: priced from the catalog, read back, then placed exactly once.

The gateway reports only `tool.failed` for a raised error, so the reason of the last refusal
stays in `OrderSession.last_rejection`. Errors carry a code and never call content (SR-1).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol

from core.dialog.gateway import ToolHandler, ToolResult
from core.guardrail.facts import FactSnapshot, ServiceFact
from core.guardrail.normalize import find_phones, fold, format_rub
from packs.orders.catalog import Catalog, StockLedger

TOTAL_FACT_NAME = "Сумма заказа"
_MAX_QUANTITY = 99
_WINDOW_PREFIX = "window:"
_ITEM = re.compile(r"^(?P<sku>[a-z0-9-]{1,40}):(?P<quantity>\d{1,2})$")
_HOUSE = re.compile(r"^\d+[а-яa-z]?(?:/\d+[а-яa-z]?)?$", re.IGNORECASE)
_STREET_PREFIX = re.compile(
    r"^(?:ул\.?|улица|просп\.?|проспект|пр-т|пер\.?|переулок|ш\.?|шоссе|наб\.?|набережная)(?:\s+|$)",
    re.IGNORECASE,
)
_NO_APARTMENT = frozenset({"нет", "частный дом"})
_YES = re.compile(r"\b(?:да|верно|все\s+верно|подтверждаю|правильно|все\s+так|оформляйте)\b")
_NO = re.compile(r"\b(?:нет|не\s+верно|неверно|неправильно|подождите|стойте|измените)\b")
_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября",
    "октября", "ноября", "декабря",
)  # fmt: skip


class OrderRejected(Exception):
    """A refusal with a stable code. The gateway turns it into a failed, retriable call."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class OrderLine:
    sku: str
    name: str
    quantity: int
    unit_price: Decimal


@dataclass(frozen=True)
class PlacedOrder:
    """Holds personal data: it goes to the sink and must never reach a log."""

    call_id: str
    lines: tuple[OrderLine, ...]
    street: str
    house: str
    apartment: str
    deliver_at: datetime
    contact_e164: str
    total: Decimal


class OrderSink(Protocol):
    """Where a placed order goes. Delivery is at least once, so `key` must deduplicate (AR-5)."""

    async def deliver(self, order: PlacedOrder, key: str) -> str: ...


@dataclass(frozen=True)
class PeakPolicy:
    """Peak mode: at most `window_capacity` orders per delivery hour."""

    window_capacity: int


@dataclass(frozen=True)
class _Draft:
    order: PlacedOrder
    readback: str


def _bare_street(street: str) -> str:
    """Drop the street type, which the guardrail would read as a claim about our own address."""
    return _STREET_PREFIX.sub("", street.strip())


def render_readback(order: PlacedOrder) -> str:
    """The sentence the caller confirms. Built by code, one priced line per sentence."""
    moment = order.deliver_at
    parts = ["Проверим заказ."]
    parts += [
        f"{line.name}, количество {line.quantity}, цена {format_rub(line.unit_price)}."
        for line in order.lines
    ]
    apartment = "" if fold(order.apartment) in _NO_APARTMENT else f", квартира {order.apartment}"
    parts.append(f"Адрес: {_bare_street(order.street)}, дом {order.house}{apartment}.")
    parts.append(f"Время: {moment.day} {_MONTHS[moment.month - 1]}, {moment:%H:%M}.")
    parts.append(f"Контакт: номер на {order.contact_e164[-4:]}.")
    parts.append(f"{TOTAL_FACT_NAME} {format_rub(order.total)}.")
    parts.append("Всё верно?")
    return " ".join(parts)


class OrderSession:
    """State of one call's order. The runtime reports what was said; the model cannot."""

    def __init__(
        self,
        call_id: str,
        catalog: Catalog,
        ledger: StockLedger,
        sink: OrderSink,
        *,
        now: Callable[[], datetime],
        peak: PeakPolicy | None = None,
    ) -> None:
        self._call_id = call_id
        self._catalog = catalog
        self._ledger = ledger
        self._sink = sink
        self._now = now
        self._peak = peak
        self._draft: _Draft | None = None
        self._read_back = False
        self._confirmed = False
        self.last_rejection: str | None = None

    # ----------------------------------------------------------------------- facts (VR-2)
    def snapshot(self) -> FactSnapshot:
        """Catalog facts with live stock, plus the total this call's draft computed from them."""
        extra: tuple[ServiceFact, ...] = ()
        if self._draft is not None:
            extra = (ServiceFact(TOTAL_FACT_NAME, price=self._draft.order.total, available=True),)
        return self._catalog.snapshot(self._ledger.remaining(), extra)

    # ----------------------------------------------------------------------- what was said
    def note_bot(self, text: str, *, interrupted: bool) -> None:
        """An interrupted or rewritten read-back does not count as heard."""
        if self._draft is not None and not interrupted and fold(self._draft.readback) in fold(text):
            self._read_back = True

    def note_caller(self, text: str) -> None:
        """Only a yes after a complete read-back confirms the order."""
        if not self._read_back:
            return
        folded = fold(text)
        self._confirmed = _YES.search(folded) is not None and _NO.search(folded) is None

    # ----------------------------------------------------------------------- tools
    def handlers(self) -> Mapping[str, ToolHandler]:
        return {
            "find_item": self._guarded(self._find_item),
            "prepare_order": self._guarded(self._prepare),
            "create_order": self._guarded(self._create),
            "read_order_status": self._guarded(self._status),
        }

    def _guarded(self, handler: ToolHandler) -> ToolHandler:
        async def run(args: Mapping[str, Any], key: str) -> ToolResult:
            try:
                return await handler(args, key)
            except OrderRejected as rejection:
                self.last_rejection = rejection.code
                raise

        return run

    async def _find_item(self, args: Mapping[str, Any], key: str) -> ToolResult:
        row = self._catalog.find(str(args["query"]))
        if row is None:
            return ToolResult(data={"found": False, "offer_transfer": True})
        left = self._ledger.remaining().get(row.sku, 0)
        return ToolResult(
            data={
                "found": True,
                "sku": row.sku,
                "name": row.name,
                "price": None if row.price is None else str(row.price),
                "available": left > 0 if row.stock_known else None,
                "offer_transfer": left <= 0 or not row.stock_known,
            }
        )

    async def _status(self, args: Mapping[str, Any], key: str) -> ToolResult:
        # Order history lives with the client's system; the bot only offers a person here.
        return ToolResult(data={"known": False, "offer_transfer": True})

    def _lines(self, items: str) -> tuple[OrderLine, ...]:
        wanted: dict[str, int] = {}
        for part in items.split(","):
            match = _ITEM.match(part.strip())
            if match is None or match["sku"] in wanted:
                raise OrderRejected("order.bad_items")
            quantity = int(match["quantity"])
            if not 1 <= quantity <= _MAX_QUANTITY:
                raise OrderRejected("order.bad_items")
            wanted[match["sku"]] = quantity
        lines: list[OrderLine] = []
        for sku, quantity in wanted.items():
            row = self._catalog.by_sku(sku)
            if row is None or row.kind != "item":
                raise OrderRejected("order.unknown_item")
            if row.price is None:
                raise OrderRejected("order.no_price")
            lines.append(OrderLine(row.sku, row.name, quantity, row.price))
        for fee in self._catalog.fees():
            if fee.price is None:
                raise OrderRejected("order.no_price")
            lines.append(OrderLine(fee.sku, fee.name, 1, fee.price))
        return tuple(lines)

    def _deliver_at(self, raw: str) -> datetime:
        try:
            moment = datetime.fromisoformat(raw)
        except ValueError:
            raise OrderRejected("order.bad_time") from None
        if moment.tzinfo is None or moment <= self._now():
            raise OrderRejected("order.bad_time")
        opened, closed = self._catalog.opening
        if not opened <= moment.timetz().replace(tzinfo=None) <= closed:
            raise OrderRejected("order.bad_time")
        return moment

    async def _prepare(self, args: Mapping[str, Any], key: str) -> ToolResult:
        """Replacing a draft voids any earlier read-back and confirmation."""
        self._draft, self._read_back, self._confirmed = None, False, False
        street = str(args["street"]).strip()
        house = str(args["house"]).strip()
        apartment = str(args["apartment"]).strip()
        if not _bare_street(street) or not _HOUSE.match(house) or not apartment:
            raise OrderRejected("order.address_incomplete")
        lines = self._lines(str(args["items"]))
        moment = self._deliver_at(str(args["deliver_at"]))
        phones = find_phones(str(args["contact_phone"]))
        if not phones:
            raise OrderRejected("order.bad_contact")
        total = sum((line.unit_price * line.quantity for line in lines), Decimal(0))
        order = PlacedOrder(
            call_id=self._call_id,
            lines=lines,
            street=street,
            house=house,
            apartment=apartment,
            deliver_at=moment,
            contact_e164=phones[0].e164,
            total=total,
        )
        readback = render_readback(order)
        self._draft = _Draft(order, readback)
        return ToolResult(data={"readback": readback, "total": str(total)})

    def _demand(self, order: PlacedOrder) -> dict[str, int]:
        demand = {line.sku: line.quantity for line in order.lines if line.sku in self._stocked()}
        if self._peak is not None:
            window = f"{_WINDOW_PREFIX}{order.deliver_at:%Y-%m-%dT%H}"
            self._ledger.ensure(window, self._peak.window_capacity)
            demand[window] = 1
        return demand

    def _stocked(self) -> dict[str, int]:
        return self._catalog.stock_levels()

    async def _create(self, args: Mapping[str, Any], key: str) -> ToolResult:
        if self._draft is None:
            raise OrderRejected("order.no_draft")
        if not self._read_back:
            raise OrderRejected("order.not_read_back")
        if not self._confirmed:
            raise OrderRejected("order.not_confirmed")
        order = self._draft.order
        short = self._ledger.reserve(self._demand(order), key)
        if short is not None:
            code = "order.window_full" if short.startswith(_WINDOW_PREFIX) else "order.sold_out"
            raise OrderRejected(code)
        try:
            operation_id = await self._sink.deliver(order, key)
        except Exception:
            self._ledger.release(key)
            raise OrderRejected("order.delivery_failed") from None
        return ToolResult(data={"placed": True}, operation_id=operation_id)
