"""Which booking mode a dental tenant gets: live booking needs a system with a confirmed API."""

from __future__ import annotations

from collections.abc import Collection
from enum import StrEnum

from core.integrations.models import BookingAdapter

# Empty on purpose: no system has passed a stand check yet (launch exit 4.1 and 4.2).
# A provider is added here only after booking through its API was confirmed on a stand.
CONFIRMED_API_PROVIDERS: frozenset[str] = frozenset()


class BookingMode(StrEnum):
    API = "api"
    REQUESTS_ONLY = "requests_only"


def booking_mode(
    provider: str | None, confirmed: Collection[str] = CONFIRMED_API_PROVIDERS
) -> BookingMode:
    """A missing or unconfirmed provider leaves only requests. Nothing else turns booking on."""
    return BookingMode.API if provider in confirmed else BookingMode.REQUESTS_ONLY


def adapter_for_tenant(
    adapter: BookingAdapter | None, confirmed: Collection[str] = CONFIRMED_API_PROVIDERS
) -> BookingAdapter | None:
    """The adapter to hand to booking operations. None makes them file a request instead."""
    if adapter is None or booking_mode(adapter.provider, confirmed) is BookingMode.REQUESTS_ONLY:
        return None
    return adapter
