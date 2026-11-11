"""Code-owned decision to hand a call to a person (AR-2). The model takes no part."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class ForwardingMode(Enum):
    BUSY = "busy"
    NO_ANSWER = "no_answer"
    AFTER_HOURS = "after_hours"
    ALWAYS = "always"


class Route(Enum):
    TRANSFER_TARGET = "transfer_target"
    CALLBACK_REQUEST = "callback_request"
    TELEPHONY_MESSAGE = "telephony_message"
    NOT_APPLICABLE = "not_applicable"


class TransferReason(Enum):
    CALLER_REQUEST = "caller_request"
    PROVIDER_FAILURE = "provider_failure"
    NO_CAPACITY = "no_capacity"
    DATABASE_UNAVAILABLE = "database_unavailable"
    EMERGENCY = "emergency"
    UNRESOLVED_LOOP = "unresolved_loop"
    ROUTING_RULE = "routing_rule"


@dataclass(frozen=True)
class TransferDecision:
    transfer: bool
    reason: TransferReason | None = None


class InvalidTransferTarget(ValueError):
    """The transfer target would send the call back to the bot."""


_HUMAN_REQUEST = re.compile(
    r"\b(?:соедините|переключите|позовите|дайте|свяжите|переведите|нужен|нужна|хочу)\b"
    r".{0,40}\b(?:человек\w*|оператор\w*|администратор\w*|менеджер\w*|сотрудник\w*)\b"
    r"|\b(?:живой|живого)\s+(?:человек\w*|оператор\w*)\b",
    re.IGNORECASE | re.DOTALL,
)
_NEGATED = re.compile(r"\bне\s+(?:нужен|нужна|надо|хочу|соединяйте|переключайте)\b", re.IGNORECASE)


def decide_transfer(utterance: str) -> TransferDecision:
    """Recognize an explicit request for a person from the caller's own words."""
    if _NEGATED.search(utterance) or _HUMAN_REQUEST.search(utterance) is None:
        return TransferDecision(False)
    return TransferDecision(True, TransferReason.CALLER_REQUEST)


def validate_transfer_target(transfer_target: str, forwarded_number: str) -> None:
    if transfer_target == forwarded_number:
        raise InvalidTransferTarget("transfer target equals the forwarded number")


def is_returning_call(
    *, has_diversion: bool, call_id: str, transferred_call_ids: frozenset[str]
) -> bool:
    """A call that came back after a transfer must not be transferred again."""
    return has_diversion or call_id in transferred_call_ids


def transfer_route(mode: ForwardingMode, *, working_hours: bool) -> Route:
    if not working_hours:
        return Route.CALLBACK_REQUEST
    if mode is ForwardingMode.AFTER_HOURS:
        return Route.NOT_APPLICABLE
    return Route.TRANSFER_TARGET


def worker_failure_route(mode: ForwardingMode) -> Route:
    if mode is ForwardingMode.AFTER_HOURS:
        return Route.TELEPHONY_MESSAGE
    return Route.TRANSFER_TARGET
