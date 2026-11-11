from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from core.metering.minutes import (
    InvalidPeriod,
    billable_seconds,
    billed_minutes,
    period_bounds,
)

START = datetime(2026, 11, 3, 10, 0, tzinfo=UTC)


def test_call_without_transfer_counts_until_end() -> None:
    assert billable_seconds(START, START + timedelta(seconds=95), None) == 95


def test_time_after_transfer_is_not_counted() -> None:
    end = START + timedelta(minutes=10)
    assert billable_seconds(START, end, START + timedelta(seconds=40)) == 40


def test_transfer_timestamp_after_end_does_not_extend_the_call() -> None:
    end = START + timedelta(seconds=30)
    assert billable_seconds(START, end, end + timedelta(seconds=99)) == 30


def test_clock_skew_never_gives_negative_time() -> None:
    assert billable_seconds(START, START - timedelta(seconds=5), None) == 0
    assert billable_seconds(START, START + timedelta(seconds=9), START - timedelta(1)) == 0


def test_naive_timestamp_is_refused() -> None:
    with pytest.raises(ValueError):
        billable_seconds(datetime(2026, 11, 3), START, None)


@pytest.mark.parametrize(("seconds", "minutes"), [(0, 0), (1, 1), (60, 1), (61, 2), (3600, 60)])
def test_monthly_sum_rounds_up(seconds: int, minutes: int) -> None:
    assert billed_minutes(seconds) == minutes


def test_period_uses_moscow_month_and_is_half_open() -> None:
    start, end = period_bounds("2026-11")
    assert start.astimezone(UTC) == datetime(2026, 10, 31, 21, 0, tzinfo=UTC)
    assert end.astimezone(UTC) == datetime(2026, 11, 30, 21, 0, tzinfo=UTC)


def test_december_rolls_into_next_year() -> None:
    assert period_bounds("2026-12")[1].year == 2027


@pytest.mark.parametrize("bad", ["2026-13", "2026-1", "26-11", "2026-11-01", ""])
def test_bad_period_is_refused(bad: str) -> None:
    with pytest.raises(InvalidPeriod):
        period_bounds(bad)
