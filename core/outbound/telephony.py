"""Dialing is part of the Telephony interface now; the scripted fake stays here."""

from __future__ import annotations

from dataclasses import dataclass, field

from core.outbound.models import DialOutcome, DialResult
from core.providers.base import Telephony
from core.providers.fakes import FakeTelephony

OutboundTelephony = Telephony


@dataclass
class FakeOutboundTelephony(FakeTelephony):
    """Scripted dialing. ``dials`` records every invocation, duplicates included.

    ``fail_before_placing`` raises with no call made. ``fail_after_placing`` raises with the
    call made, as when the provider's response is lost.
    """

    outcome: DialOutcome = DialOutcome.ANSWERED
    fail_before_placing: Exception | None = None
    fail_after_placing: Exception | None = None
    fail_lookup: Exception | None = None
    dials: list[tuple[str, str, str]] = field(default_factory=list)
    records: dict[str, DialResult] = field(default_factory=dict)
    call_tokens: list[str] = field(default_factory=list)

    async def dial(
        self, target: str, caller_id: str, idempotency_key: str, *, call_token: str
    ) -> DialResult:
        self.dials.append((target, caller_id, idempotency_key))
        self.call_tokens.append(call_token)
        if self.fail_before_placing is not None:
            raise self.fail_before_placing
        result = DialResult(f"fake-{len(self.dials)}", self.outcome)
        self.records[idempotency_key] = result
        if self.fail_after_placing is not None:
            raise self.fail_after_placing
        return result

    async def lookup(self, idempotency_key: str) -> DialResult | None:
        if self.fail_lookup is not None:
            raise self.fail_lookup
        return self.records.get(idempotency_key)
