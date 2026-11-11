"""Which pack adds what to a live call. Only the application layer may name packs (AR-1)."""

from __future__ import annotations

from collections.abc import Mapping

from core.packs.extension import CallContext, CallExtension, CallExtensionFactory
from packs.dental.extension import build as build_dental
from packs.intake.extension import build as build_intake
from packs.orders.extension import OrdersExtension

FACTORIES: Mapping[str, CallExtensionFactory] = {
    "orders": OrdersExtension,
    "intake": build_intake,
    "dental": build_dental,
}


def extension_for(pack_id: str, context: CallContext) -> CallExtension:
    factory = FACTORIES.get(pack_id, CallExtension)
    return factory(context)
