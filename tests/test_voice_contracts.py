from __future__ import annotations

from datetime import date, time

import pytest

from core.normalize import normalize_date, normalize_phone, normalize_time
from core.transfer import (
    ForwardingMode,
    InvalidTransferTarget,
    Route,
    TransferReason,
    decide_transfer,
    is_returning_call,
    transfer_route,
    validate_transfer_target,
    worker_failure_route,
)

TODAY = date(2026, 11, 9)


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("+7 (916) 123-45-67", "+79161234567"),
        ("8 916 123 45 67", "+79161234567"),
        ("9161234567", "+79161234567"),
        ("12345", None),
        ("+1 212 555 0100", None),
    ],
)
def test_normalize_phone(heard: str, expected: str | None) -> None:
    assert normalize_phone(heard) == expected


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("завтра", date(2026, 11, 10)),
        ("на 15 ноября", date(2026, 11, 15)),
        ("5 марта", date(2027, 3, 5)),
        ("31 февраля", None),
        ("когда-нибудь", None),
    ],
)
def test_normalize_date(heard: str, expected: date | None) -> None:
    assert normalize_date(heard, TODAY) == expected


@pytest.mark.parametrize(
    ("heard", "expected"),
    [("15:30", time(15, 30)), ("в 9", time(9, 0)), ("15 30", time(15, 30)), ("25:00", None)],
)
def test_normalize_time(heard: str, expected: time | None) -> None:
    assert normalize_time(heard) == expected


@pytest.mark.parametrize(
    "utterance",
    ["соедините с оператором", "Позовите администратора", "хочу поговорить с человеком",
     "дайте живого человека"],
)
def test_explicit_request_transfers(utterance: str) -> None:
    decision = decide_transfer(utterance)
    assert decision.transfer
    assert decision.reason is TransferReason.CALLER_REQUEST


@pytest.mark.parametrize(
    "utterance", ["запишите меня на завтра", "оператор не нужен", "не хочу с человеком говорить"]
)
def test_other_utterances_do_not_transfer(utterance: str) -> None:
    assert not decide_transfer(utterance).transfer


def test_target_equal_to_forwarded_number_is_rejected() -> None:
    with pytest.raises(InvalidTransferTarget):
        validate_transfer_target("+79990000001", "+79990000001")
    validate_transfer_target("+79990000002", "+79990000001")


def test_returning_call_is_detected() -> None:
    known = frozenset({"c1"})
    assert is_returning_call(has_diversion=True, call_id="c2", transferred_call_ids=known)
    assert is_returning_call(has_diversion=False, call_id="c1", transferred_call_ids=known)
    assert not is_returning_call(has_diversion=False, call_id="c2", transferred_call_ids=known)


@pytest.mark.parametrize(
    ("mode", "working", "route"),
    [
        (ForwardingMode.BUSY, True, Route.TRANSFER_TARGET),
        (ForwardingMode.NO_ANSWER, True, Route.TRANSFER_TARGET),
        (ForwardingMode.ALWAYS, True, Route.TRANSFER_TARGET),
        (ForwardingMode.AFTER_HOURS, True, Route.NOT_APPLICABLE),
        (ForwardingMode.BUSY, False, Route.CALLBACK_REQUEST),
        (ForwardingMode.AFTER_HOURS, False, Route.CALLBACK_REQUEST),
    ],
)
def test_transfer_table(mode: ForwardingMode, working: bool, route: Route) -> None:
    assert transfer_route(mode, working_hours=working) is route


@pytest.mark.parametrize(
    ("mode", "route"),
    [
        (ForwardingMode.BUSY, Route.TRANSFER_TARGET),
        (ForwardingMode.NO_ANSWER, Route.TRANSFER_TARGET),
        (ForwardingMode.ALWAYS, Route.TRANSFER_TARGET),
        (ForwardingMode.AFTER_HOURS, Route.TELEPHONY_MESSAGE),
    ],
)
def test_worker_failure_table(mode: ForwardingMode, route: Route) -> None:
    assert worker_failure_route(mode) is route
