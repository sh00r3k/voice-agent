"""Rules of service outbound that need no database."""

from __future__ import annotations

from datetime import UTC, datetime, time
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from core.outbound import window
from core.outbound.campaigns import parse_campaign
from core.outbound.consent import parse_consent
from core.outbound.content import is_opt_out, service_call_guard, strip_offers
from core.outbound.models import CampaignKind, OutboundRejected
from core.providers.media import (
    AttemptClaims,
    InvalidMediaToken,
    MediaClaims,
    issue_attempt_token,
    issue_media_token,
    verify_attempt_token,
    verify_media_token,
)

MSK = "Europe/Moscow"
START, END = time(9, 0), time(20, 0)


def at(zone: str, day: int, hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2030, 3, day, hour, minute, second, tzinfo=ZoneInfo(zone))


@pytest.mark.parametrize(
    ("local", "expected"),
    [
        ((8, 59, 59), False),
        ((9, 0, 0), True),
        ((19, 59, 59), True),
        ((20, 0, 0), False),
    ],
)
def test_window_edges_are_start_inclusive_end_exclusive(
    local: tuple[int, int, int], expected: bool
) -> None:
    hour, minute, second = local
    assert window.is_open(at(MSK, 4, hour, minute, second), MSK, START, END) is expected


def test_same_instant_differs_by_location_zone() -> None:
    instant = datetime(2030, 3, 4, 3, 0, tzinfo=UTC)
    assert window.is_open(instant, "Asia/Vladivostok", START, END)  # 13:00 local
    assert not window.is_open(instant, MSK, START, END)  # 06:00 local


def test_day_rollover_across_zones() -> None:
    # 22:30 UTC on the 4th is already the morning of the 5th in Kamchatka.
    instant = datetime(2030, 3, 4, 22, 30, tzinfo=UTC)
    assert window.is_open(instant, "Asia/Kamchatka", START, END)
    assert not window.is_open(instant, MSK, START, END)


def test_window_follows_an_offset_change() -> None:
    zone = "Europe/Berlin"
    # The clocks change on 2030-03-31, so the same UTC time reads an hour later that day.
    before = datetime(2030, 3, 30, 7, 30, tzinfo=UTC)  # 08:30 CET: closed
    after = datetime(2030, 3, 31, 7, 30, tzinfo=UTC)  # 09:30 CEST: open
    assert not window.is_open(before, zone, START, END)
    assert window.is_open(after, zone, START, END)


def test_next_open_is_today_before_the_window() -> None:
    now = at(MSK, 4, 7)
    assert window.next_open(now, MSK, START, END) == at(MSK, 4, 9).astimezone(UTC)


def test_next_open_is_tomorrow_after_the_window() -> None:
    now = at(MSK, 4, 21)
    assert window.next_open(now, MSK, START, END) == at(MSK, 5, 9).astimezone(UTC)


def test_next_open_uses_the_new_offset_after_a_change() -> None:
    zone = "Europe/Berlin"
    now = datetime(2030, 3, 30, 20, 0, tzinfo=UTC)  # 21:00 CET, the night before the change
    assert window.next_open(now, zone, START, END) == datetime(2030, 3, 31, 7, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "kind", ["promo", "advertising", "upsell", "cold", "Reminder", "reminder ", "", None]
)
def test_kind_outside_the_closed_set_is_refused(kind: object) -> None:
    raw = {"location_id": uuid4(), "kind": kind, "caller_name": "Тест"}
    with pytest.raises(OutboundRejected) as error:
        parse_campaign(raw)
    assert error.value.code == "outbound.bad_campaign"


def test_closed_set_is_exactly_the_four_service_kinds() -> None:
    assert {k.value for k in CampaignKind} == {
        "confirmation", "reminder", "order_ready", "callback"
    }


def test_campaign_has_no_message_field() -> None:
    raw = {
        "location_id": uuid4(),
        "kind": "reminder",
        "caller_name": "Тест",
        "script": "Скидка 50%",
    }
    with pytest.raises(OutboundRejected):
        parse_campaign(raw)


@pytest.mark.parametrize(
    ("start", "end"),
    [(time(8, 59), time(20, 0)), (time(9, 0), time(21, 1)), (time(12, 0), time(12, 0))],
)
def test_window_out_of_bounds_is_refused(start: time, end: time) -> None:
    raw = {
        "location_id": uuid4(),
        "kind": "reminder",
        "caller_name": "Тест",
        "window_start": start,
        "window_end": end,
    }
    with pytest.raises(OutboundRejected):
        parse_campaign(raw)


def _consent(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "phone": "+70000000001",
        "caller_name": "Тест",
        "purposes": ["reminder"],
        "form": "written",
        "evidence_ref": "doc:42",
        "granted_at": datetime(2030, 1, 1, tzinfo=UTC),
    }
    return base | changes


def test_valid_consent_parses() -> None:
    record = parse_consent(_consent())
    assert record.purposes == frozenset({CampaignKind.REMINDER})


@pytest.mark.parametrize(
    "change",
    [
        {"caller_name": "  "},
        {"phone": "89000000000"},
        {"purposes": []},
        {"purposes": ["advertising"]},
        {"form": "assumed"},
        {"evidence_ref": "Иван Петров +70000000001"},
    ],
)
def test_incomplete_consent_is_refused(change: dict[str, object]) -> None:
    with pytest.raises(OutboundRejected) as error:
        parse_consent(_consent(**change))
    assert error.value.code == "outbound.bad_consent"
    assert "+7000" not in str(error.value)


def test_offer_sentences_are_removed_and_the_rest_stays() -> None:
    draft = "Напоминаем о записи завтра в 10:00. У нас сейчас скидка на все услуги! Ждём вас."
    assert strip_offers(draft) == "Напоминаем о записи завтра в 10:00. Ждём вас."


@pytest.mark.parametrize(
    "offer",
    [
        "Акция только сегодня.",
        "Предлагаем дополнительную услугу.",
        "Хотите также попробовать новую процедуру?",
        "Специальное предложение для вас.",
        "Это очень выгодно.",
    ],
)
def test_each_offer_form_is_removed(offer: str) -> None:
    assert strip_offers(offer).strip() == ""


def test_plain_service_text_is_untouched() -> None:
    text = "Ваш заказ готов. Можно забрать до 20:00."
    assert strip_offers(text) == text


def test_guard_cleans_before_the_inner_guardrail() -> None:
    seen: list[str] = []

    def inner(fragment: str) -> str:
        seen.append(fragment)
        return fragment

    guard = service_call_guard(inner)
    assert guard("Скидка 30%.") == ""
    assert guard("Ждём вас.") == "Ждём вас."
    assert seen == ["Ждём вас."]


@pytest.mark.parametrize(
    "said",
    [
        "Больше не звоните мне",
        "не звоните сюда",
        "прекратите мне звонить",
        "хватит звонить",
        "удалите мой номер",
        "НЕ ЗВОНИТЕ",
    ],
)
def test_refusals_are_recognised(said: str) -> None:
    assert is_opt_out(said)


@pytest.mark.parametrize(
    "said", ["Позвоните мне завтра", "Да, подтверждаю", "Перезвоните после обеда"]
)
def test_other_speech_is_not_a_refusal(said: str) -> None:
    assert not is_opt_out(said)


@pytest.mark.parametrize(
    "said",
    [
        "Не нужно больше звонить",
        "Не надо нам больше звонить",
        "Больше не беспокойте",
        "Не беспокойте меня",
        "Удалите меня из базы",
        "Уберите мой номер",
        "Я не хочу чтобы вы звонили",
        "Я не хочу, чтобы вы мне звонили",
    ],
)
def test_more_refusals_are_recognised(said: str) -> None:
    assert is_opt_out(said)


@pytest.mark.parametrize(
    "said",
    [
        "Не беспокойтесь, всё хорошо",
        "Не нужно звонить в регистратуру",
        "Уберите запись на завтра",
        "Удалите запись о приёме",
        "Я хочу, чтобы вы перезвонили",
    ],
)
def test_near_refusals_are_not_refusals(said: str) -> None:
    assert not is_opt_out(said)


def _attempt_token(**changes: object) -> tuple[bytes, AttemptClaims, str]:
    secret = b"synthetic-secret"
    claims = AttemptClaims(uuid4(), uuid4(), uuid4(), expires_at=1000.0)
    return secret, claims, issue_attempt_token(secret, claims)


def test_attempt_token_round_trip() -> None:
    secret, claims, token = _attempt_token()
    assert verify_attempt_token(secret, token, now=999.0) == claims


def test_attempt_token_refused_when_expired_or_forged() -> None:
    secret, _, token = _attempt_token()
    with pytest.raises(InvalidMediaToken):
        verify_attempt_token(secret, token, now=1000.0)
    with pytest.raises(InvalidMediaToken):
        verify_attempt_token(b"other", token, now=999.0)


def test_attempt_and_media_tokens_are_not_interchangeable() -> None:
    secret, _, token = _attempt_token()
    with pytest.raises(InvalidMediaToken):
        verify_media_token(secret, token, now=999.0)
    media = issue_media_token(
        secret,
        MediaClaims(uuid4(), uuid4(), uuid4(), "2026-01-01T00:00:00+00:00", "w", False, 1000.0),
    )
    with pytest.raises(InvalidMediaToken):
        verify_attempt_token(secret, media, now=999.0)
