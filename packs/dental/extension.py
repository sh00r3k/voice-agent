"""Dental live calls only use a booking system whose API passed a stand check."""

from __future__ import annotations

from core.integrations.models import BookingAdapter
from core.packs.extension import CallContext, CallExtension
from packs.dental.activation import adapter_for_tenant


class DentalExtension(CallExtension):
    def booking_adapter(self, adapter: BookingAdapter | None) -> BookingAdapter | None:
        return adapter_for_tenant(adapter)


def build(context: CallContext) -> DentalExtension:
    return DentalExtension(context)
