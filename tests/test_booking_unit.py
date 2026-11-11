from __future__ import annotations

import base64
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import ValidationError

from core.integrations.booking import DEFAULT_SETTINGS
from core.integrations.credentials import CredentialCipher
from core.integrations.errors import (
    CredentialError,
    IntegrationUnavailable,
    OutcomeUnknown,
    SlotTaken,
)
from core.integrations.manual import parse_manual_csv
from core.integrations.medods import MedodsAdapter
from core.integrations.models import BookingResult, Contact, Outcome, Proposal, Slot
from core.integrations.ratelimit import RateLimiter

START = datetime(2030, 3, 4, 7, 0, tzinfo=UTC)
SLOT = Slot(
    slot_id="s1",
    service_id="svc",
    location_id="loc",
    resource_id="res",
    starts_at=START,
    ends_at=START + timedelta(minutes=30),
)
CONTACT = Contact(name="Тест Тестов", phone="+70000000001")
KEY = bytes(range(32))


def adapter(handler: httpx.MockTransport, *, idempotent: bool = False) -> MedodsAdapter:
    return MedodsAdapter(
        "https://medods.invalid",
        "synthetic-token",
        limiter=RateLimiter(100, 100),
        supports_idempotency=idempotent,
        transport=handler,
    )


def respond(status: int, body: object = None) -> httpx.MockTransport:
    return httpx.MockTransport(lambda _request: httpx.Response(status, json=body))


def wire_appointment() -> dict[str, str]:
    return {
        "id": "a1",
        "phone": CONTACT.phone,
        "service_id": "svc",
        "location_id": "loc",
        "start": START.isoformat(),
        "status": "confirmed",
    }


def test_write_deadline_is_three_seconds() -> None:
    assert DEFAULT_SETTINGS.write_timeout == 3.0


def test_read_back_names_service_date_time_and_location() -> None:
    proposal = Proposal(
        service_name="Приём", location_name="Центр", slot=SLOT, contact=CONTACT
    )
    phrase = proposal.read_back(ZoneInfo("Europe/Moscow"))
    assert "Приём" in phrase and "04.03.2030" in phrase and "10:00" in phrase and "Центр" in phrase


def test_only_confirmed_result_with_identifier_may_say_booked() -> None:
    assert BookingResult(Outcome.CONFIRMED, external_id="x").may_say_booked
    assert not BookingResult(Outcome.CONFIRMED).may_say_booked
    assert not BookingResult(Outcome.UNKNOWN, external_id="x").may_say_booked


def test_cipher_round_trip_and_binds_ciphertext_to_tenant() -> None:
    cipher = CredentialCipher({"k1": KEY}, "k1")
    tenant, other = uuid4(), uuid4()
    key_id, nonce, data = cipher.encrypt(tenant, "medods", "synthetic-token")
    assert b"synthetic-token" not in data
    assert cipher.decrypt(tenant, "medods", key_id, nonce, data) == "synthetic-token"
    with pytest.raises(CredentialError):
        cipher.decrypt(other, "medods", key_id, nonce, data)
    with pytest.raises(CredentialError):
        cipher.decrypt(tenant, "renovatio", key_id, nonce, data)


def test_cipher_decrypts_with_a_retired_key_after_rotation() -> None:
    tenant = uuid4()
    old = CredentialCipher({"k1": KEY}, "k1").encrypt(tenant, "medods", "t")
    rotated = CredentialCipher({"k1": KEY, "k2": bytes(32)}, "k2")
    assert rotated.decrypt(tenant, "medods", *old) == "t"
    assert rotated.encrypt(tenant, "medods", "t")[0] == "k2"


def test_cipher_from_env_rejects_bad_config() -> None:
    encoded = base64.b64encode(KEY).decode()
    good = {
        "INTEGRATION_CREDENTIAL_KEYS": f"k1:{encoded}",
        "INTEGRATION_CREDENTIAL_ACTIVE_KEY": "k1",
    }
    assert CredentialCipher.from_env(good)
    with pytest.raises(CredentialError):
        CredentialCipher.from_env({})
    with pytest.raises(CredentialError):
        CredentialCipher.from_env({**good, "INTEGRATION_CREDENTIAL_ACTIVE_KEY": "nope"})


def test_rate_limiter_refills_over_time() -> None:
    now = [0.0]
    limiter = RateLimiter(2, 1, clock=lambda: now[0])
    assert limiter.try_acquire()
    assert not limiter.try_acquire()
    now[0] = 0.5
    assert limiter.try_acquire()


def test_medods_create_maps_identifier() -> None:
    result = adapter(respond(201, wire_appointment())).create_appointment(SLOT, CONTACT, "k", 3.0)
    assert result.external_id == "a1"


@pytest.mark.parametrize(
    ("idempotent", "expected"), [(True, "call:slot"), (False, None)]
)
def test_medods_sends_idempotency_key_only_when_supported(
    idempotent: bool, expected: str | None
) -> None:
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("Idempotency-Key"))
        return httpx.Response(201, json=wire_appointment())

    adapter(httpx.MockTransport(handler), idempotent=idempotent).create_appointment(
        SLOT, CONTACT, "call:slot", 3.0
    )
    assert seen == [expected]


@pytest.mark.parametrize(
    ("transport", "error"),
    [
        (respond(409), SlotTaken),
        (respond(500), OutcomeUnknown),
        (respond(201, {"unexpected": True}), OutcomeUnknown),
        (respond(422), IntegrationUnavailable),
    ],
)
def test_medods_write_error_mapping(
    transport: httpx.MockTransport, error: type[Exception]
) -> None:
    with pytest.raises(error):
        adapter(transport).create_appointment(SLOT, CONTACT, "k", 3.0)


@pytest.mark.parametrize(
    ("raised", "error"),
    [
        (httpx.ReadTimeout("t"), OutcomeUnknown),
        (httpx.ConnectError("c"), IntegrationUnavailable),
    ],
)
def test_medods_timeout_is_unknown_but_refused_connection_is_not(
    raised: Exception, error: type[Exception]
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise raised

    with pytest.raises(error):
        adapter(httpx.MockTransport(handler)).create_appointment(SLOT, CONTACT, "k", 3.0)


def test_medods_rate_limit_stops_before_network() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json=[])

    limited = MedodsAdapter(
        "https://medods.invalid",
        "t",
        limiter=RateLimiter(0.001, 1),
        transport=httpx.MockTransport(handler),
    )
    limited.list_services()
    with pytest.raises(IntegrationUnavailable):
        limited.list_services()
    assert len(calls) == 1


def test_medods_error_text_has_no_token_or_phone() -> None:
    with pytest.raises(OutcomeUnknown) as caught:
        adapter(respond(500)).create_appointment(SLOT, CONTACT, "k", 3.0)
    assert "synthetic-token" not in str(caught.value)
    assert CONTACT.phone not in str(caught.value)


def test_manual_csv_rejects_whole_file_on_a_bad_row() -> None:
    header = "service_id,service_name,location_id,resource_id,starts_at,ends_at,price_minor\n"
    good = "s,Приём,l,r,2030-03-04T07:00:00+00:00,2030-03-04T07:30:00+00:00,\n"
    assert len(parse_manual_csv(header + good)) == 1
    with pytest.raises(ValidationError):
        parse_manual_csv(header + good + "s,Приём,l,r,не дата,2030-03-04T07:30:00+00:00,\n")


def test_json_body_does_not_change_contract() -> None:
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(201, json=wire_appointment())

    adapter(httpx.MockTransport(handler)).create_appointment(SLOT, CONTACT, "k", 3.0)
    assert seen == [{"slot_id": "s1", "patient_name": CONTACT.name, "phone": CONTACT.phone}]
