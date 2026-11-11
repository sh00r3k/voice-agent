"""Dialog state. Only code writes it; the model can only read what the machine renders."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Phase(Enum):
    ACTIVE = "active"
    TRANSFERRING = "transferring"
    ENDED = "ended"


class EscalationCause(Enum):
    """Why code decided on a person. Finer than core.transfer.TransferReason."""

    CALLER_REQUEST = "caller_request"
    EMERGENCY = "emergency"
    UNRESOLVED_LOOP = "unresolved_loop"
    ROUTING_RULE = "routing_rule"  # A pack rule on the caller's words, for example symptoms.


@dataclass(frozen=True)
class ToolRecord:
    name: str
    ok: bool
    error: str | None = None
    operation_id: str | None = None
    data: Mapping[str, Any] = field(default_factory=dict)
    pending: bool = False  # Not final: for example a read-back awaiting the caller's yes.


@dataclass
class DialogState:
    call_id: str
    phase: Phase = Phase.ACTIVE
    identified: bool = False
    identity_factors: frozenset[str] = frozenset()
    required_disclosures: dict[str, str] = field(default_factory=dict)
    spoken_disclosures: set[str] = field(default_factory=set)
    confirmed_operations: dict[str, str] = field(default_factory=dict)
    tool_records: list[ToolRecord] = field(default_factory=list)
    idempotent_results: dict[str, ToolRecord] = field(default_factory=dict)
    unresolved_streak: int = 0
    last_reply_unresolved: bool = False
    reply_since_caller: bool = True
    escalation: EscalationCause | None = None
    # Rules that corrected the last reply the caller heard: the model is told, so it does not
    # repeat the same wrong figure next turn.
    last_corrections: tuple[str, ...] = ()
    history: list[tuple[str, str]] = field(default_factory=list)

    @property
    def transfer_decided(self) -> bool:
        return self.escalation is not None

    @property
    def pending_disclosures(self) -> dict[str, str]:
        return {
            key: text
            for key, text in self.required_disclosures.items()
            if key not in self.spoken_disclosures
        }
