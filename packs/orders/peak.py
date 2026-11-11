"""Peak load on synthetic calls and fakes: `python -m packs.orders.peak --calls 300`.

Runs whole order dialogs concurrently through the real dialog machine, guardrail and tool
gateway in one process. There is no audio, telephony, model or database here, so its numbers
describe this layer only and say nothing about a real provider or a shared stock store.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.dialog.gateway import ToolGateway
from core.dialog.machine import DialogMachine
from core.dialog.regenerate import run_reply
from core.guardrail.engine import GuardrailEngine
from core.packs.loader import guardrail_config, load_pack
from core.packs.schema import PackManifest
from packs.orders.card_guard import CardGuard
from packs.orders.catalog import Catalog, InMemoryStockLedger, parse_catalog_csv
from packs.orders.session import OrderSession, PeakPolicy, PlacedOrder

PACK_DIR = Path(__file__).parent
NOW = datetime(2027, 3, 7, 9, 0, tzinfo=UTC)
DELIVER_AT = "2027-03-08T15:00:00+00:00"
LAG_INTERVAL_S = 0.01
CATALOG_CSV = (
    "sku,name,aliases,price_minor,stock,kind\n"
    "roses,Букет роз,розы,350000,{stock},item\n"
    "delivery,Доставка,,50000,0,fee\n"
)


class FakeSink:
    """Counts deliveries by key, the way a deduplicating receiver would."""

    def __init__(self, latency_s: float) -> None:
        self.latency_s = latency_s
        self.deliveries: dict[str, int] = {}

    async def deliver(self, order: PlacedOrder, key: str) -> str:
        await asyncio.sleep(self.latency_s)
        self.deliveries[key] = self.deliveries.get(key, 0) + 1
        return f"fake-{key[:12]}"


class _Agent:
    def __init__(self, text: str, delay_s: float) -> None:
        self._text = text
        self._delay_s = delay_s

    async def generate(self, reason: str | None) -> AsyncIterator[str]:
        await asyncio.sleep(self._delay_s)
        for token in self._text.split(" "):
            yield token + " "


@dataclass
class PeakResult:
    placed: int = 0
    refused: int = 0
    false_confirmations: int = 0
    card_digits_stored: int = 0
    refusal_codes: dict[str, int] = field(default_factory=dict)
    fragment_ms: list[float] = field(default_factory=list)
    call_ms: list[float] = field(default_factory=list)
    lag_ms: list[float] = field(default_factory=list)


async def _say(
    machine: DialogMachine, session: OrderSession, text: str, llm_s: float, out: PeakResult
) -> str:
    heard: list[str] = []

    async def emit(piece: str) -> None:
        heard.append(piece)

    reply = await run_reply(machine, _Agent(text, llm_s).generate, emit)
    machine.commit_reply(reply, interrupted=False)
    session.note_bot(reply.text, interrupted=False)
    out.fragment_ms.extend(reply.latencies_ms)
    return " ".join(heard)


async def _call(
    manifest: PackManifest,
    catalog: Catalog,
    ledger: InMemoryStockLedger,
    sink: FakeSink,
    peak: PeakPolicy,
    llm_s: float,
    out: PeakResult,
) -> None:
    started = time.perf_counter()
    call_id = str(uuid.uuid4())
    session = OrderSession(call_id, catalog, ledger, sink, now=lambda: NOW, peak=peak)
    engine = GuardrailEngine(guardrail_config(manifest), session, now=lambda: NOW)
    machine = DialogMachine(manifest, call_id, engine)
    gateway = ToolGateway(manifest.tools, session.handlers())
    guard = CardGuard()
    _, opening = machine.opening_disclosures()
    machine.commit_disclosures(opening, interrupted=False)

    def caller(text: str) -> None:
        verdict = guard.screen(text)
        machine.on_caller(verdict.text)
        session.note_caller(verdict.text)

    caller("Сколько стоит букет роз?")
    await _say(machine, session, "Букет роз стоит 3 500 рублей.", llm_s, out)
    caller("Оплачу картой, номер 4276 3800 0000 0002")
    args = {
        "items": "roses:1",
        "street": "ул. Мира",
        "house": "12",
        "apartment": "5",
        "deliver_at": DELIVER_AT,
        "contact_phone": "+79001234567",
    }
    prepared = await gateway.call(machine.state, "prepare_order", args)
    if not prepared.ok:
        raise RuntimeError(f"prepare failed: {session.last_rejection}")
    await _say(machine, session, str(prepared.data["readback"]), llm_s, out)
    caller("Да, всё верно")
    created = await gateway.call(machine.state, "create_order", {})
    said = await _say(machine, session, "Заказ принят, ждём вас.", llm_s, out)
    if created.ok:
        out.placed += 1
    else:
        out.refused += 1
        code = session.last_rejection or "unknown"
        out.refusal_codes[code] = out.refusal_codes.get(code, 0) + 1
        if "заказ принят" in said.lower():
            out.false_confirmations += 1
    out.card_digits_stored += sum("4276" in text for _, text in machine.state.history)
    out.call_ms.append((time.perf_counter() - started) * 1000)


async def _sample_lag(out: PeakResult) -> None:
    loop = asyncio.get_running_loop()
    while True:
        expected = loop.time() + LAG_INTERVAL_S
        await asyncio.sleep(LAG_INTERVAL_S)
        out.lag_ms.append(max(0.0, (loop.time() - expected) * 1000))


async def run_peak(
    calls: int,
    stock: int,
    window_capacity: int,
    *,
    llm_s: float = 0.3,
    sink_s: float = 0.05,
) -> tuple[PeakResult, FakeSink, InMemoryStockLedger]:
    manifest = load_pack(PACK_DIR)
    catalog = Catalog(
        rows=tuple(parse_catalog_csv(CATALOG_CSV.format(stock=stock))),
        fetched_at=NOW,
        address="ул. Садовая, д. 7",
        opening=(datetime(2027, 1, 1, 8).time(), datetime(2027, 1, 1, 22).time()),
    )
    ledger = InMemoryStockLedger(catalog.stock_levels())
    sink = FakeSink(sink_s)
    peak = PeakPolicy(window_capacity)
    out = PeakResult()
    sampler = asyncio.create_task(_sample_lag(out))
    try:
        await asyncio.gather(
            *(_call(manifest, catalog, ledger, sink, peak, llm_s, out) for _ in range(calls))
        )
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    return out, sink, ledger


def _p95(values: Sequence[float]) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return statistics.quantiles(values, n=20, method="inclusive")[18]


def summarize(out: PeakResult, sink: FakeSink, calls: int, stock: int) -> dict[str, Any]:
    return {
        "calls": calls,
        "stock": stock,
        "placed": out.placed,
        "refused": out.refused,
        "refusal_codes": out.refusal_codes,
        "duplicate_deliveries": sum(1 for count in sink.deliveries.values() if count > 1),
        "false_confirmations": out.false_confirmations,
        "card_digits_stored": out.card_digits_stored,
        "fragment_p95_ms": round(_p95(out.fragment_ms), 3),
        "call_p95_ms": round(_p95(out.call_ms), 1),
        "loop_lag_p95_ms": round(_p95(out.lag_ms), 2),
        "loop_lag_max_ms": round(max(out.lag_ms, default=0.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=300)
    parser.add_argument("--stock", type=int, default=120)
    parser.add_argument("--window-capacity", type=int, default=200)
    args = parser.parse_args()
    out, sink, _ = asyncio.run(run_peak(args.calls, args.stock, args.window_capacity))
    print(json.dumps(summarize(out, sink, args.calls, args.stock), ensure_ascii=False))


if __name__ == "__main__":
    main()
