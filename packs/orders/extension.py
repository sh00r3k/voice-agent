"""Wires the orders pack into a live call: card screening, the order session, its facts.

The client's catalog comes from the integration cache. It carries no stock, so a row with no
data can still be ordered but its availability is unknown (VR-2), and the ledger is per call:
a shared stock store does not exist yet.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime, time
from decimal import Decimal

from core.dialog.gateway import ToolHandler
from core.guardrail.facts import FactSnapshot, FactSource
from core.packs.extension import CallContext, CallerScreen, CallExtension, WorkRequest
from packs.orders.card_guard import CardGuard
from packs.orders.catalog import Catalog, CatalogRow, InMemoryStockLedger
from packs.orders.session import OrderSession, PeakPolicy, PlacedOrder

_LARGE_STOCK = 1_000_000
_EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
_NEVER = (time(0), time(0))  # With no known hours, no delivery time passes the check.


def _catalog(snapshot: FactSnapshot) -> Catalog:
    rows = tuple(
        CatalogRow(
            sku=f"item-{index}",
            name=service.name,
            aliases="|".join(service.aliases) or None,
            price_minor=None if service.price is None else int(service.price * Decimal(100)),
            stock=0 if service.available is False else _LARGE_STOCK,
            stock_known=service.available is not None,
        )
        for index, service in enumerate(snapshot.services)
    )
    stamps = list(snapshot.fetched_at.values())
    return Catalog(
        rows=rows,
        fetched_at=min(stamps) if stamps else _EPOCH,
        address=snapshot.address or "",
        opening=snapshot.opening or _NEVER,
        own_phones=snapshot.own_phones,
    )


class _RequestSink:
    """A placed order reaches a person through the console queue."""

    def __init__(self, context: CallContext) -> None:
        self._context = context

    async def deliver(self, order: PlacedOrder, key: str) -> str:
        positions = ", ".join(f"{line.name} x{line.quantity}" for line in order.lines)
        topic = (
            f"Заказ: {positions}; адрес: {order.street}, д. {order.house}, кв. {order.apartment}; "
            f"к {order.deliver_at:%d.%m %H:%M}; сумма {order.total}"
        )
        return await self._context.file_request(
            WorkRequest(
                kind="order",
                reason="order.placed",
                contact_phone=order.contact_e164,
                topic=topic,
                dedupe_key=key,
            )
        )


class OrdersExtension(CallExtension):
    def __init__(self, context: CallContext) -> None:
        super().__init__(context)
        self._card = CardGuard()
        catalog = _catalog(context.snapshot)
        settings = context.settings
        peak = None
        if settings.get("peak_mode") and isinstance(settings.get("peak_window_capacity"), int):
            peak = PeakPolicy(window_capacity=int(settings["peak_window_capacity"]))
        self.session = OrderSession(
            str(context.call_id),
            catalog,
            InMemoryStockLedger(catalog.stock_levels()),
            _RequestSink(context),
            now=context.now,
            peak=peak,
        )

    def screen(self, utterance: str) -> CallerScreen:
        verdict = self._card.screen(utterance)
        return CallerScreen(verdict.text, verdict.stopped, verdict.phrase)

    def mask(self, partial: str) -> str:
        return self._card.mask(partial)

    def note_bot(self, text: str, *, interrupted: bool) -> None:
        self.session.note_bot(text, interrupted=interrupted)

    def note_caller(self, text: str) -> None:
        self.session.note_caller(text)

    def fact_source(self) -> FactSource:
        return self

    def snapshot(self) -> FactSnapshot:
        base = self.context.snapshot
        return replace(self.session.snapshot(), address=base.address, opening=base.opening)

    def handlers(self) -> Mapping[str, ToolHandler]:
        return self.session.handlers()
