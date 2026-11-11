"""Abstract media WebSocket protocol, and a signed token that authorizes one connection."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from enum import Enum
from typing import Protocol
from uuid import UUID


class MediaEventKind(Enum):
    AUDIO = "audio"
    STOP = "stop"


@dataclass(frozen=True)
class MediaEvent:
    kind: MediaEventKind
    audio: bytes = b""


class MediaProtocol(Protocol):
    """What the worker needs from a telephony provider's media stream."""

    sample_rate: int

    def decode(self, data: str | bytes) -> MediaEvent | None:
        """Return the event, or None for a message the call does not need."""

    def encode_audio(self, pcm: bytes) -> str | bytes: ...

    def encode_clear(self) -> str | bytes:
        """Tell the provider to drop audio it has buffered but not played."""


class InvalidMediaToken(ValueError):
    """The media token is malformed, forged or expired."""


@dataclass(frozen=True)
class MediaClaims:
    call_id: UUID
    tenant_id: UUID
    location_id: UUID
    started_at: str
    worker_id: str
    returning_call: bool
    expires_at: float
    attempt_id: UUID | None = None  # Set on a service call that was dialed by the system.


@dataclass(frozen=True)
class AttemptClaims:
    """Issued by the dialer for one dial; proves the call that answers is that attempt."""

    attempt_id: UUID
    tenant_id: UUID
    location_id: UUID
    expires_at: float


def _sign(secret: bytes, body: bytes) -> str:
    return hmac.new(secret, body, hashlib.sha256).hexdigest()


def issue_media_token(secret: bytes, claims: MediaClaims) -> str:
    extra = {} if claims.attempt_id is None else {"attempt_id": str(claims.attempt_id)}
    body = json.dumps(
        {
            **extra,
            "call_id": str(claims.call_id),
            "tenant_id": str(claims.tenant_id),
            "location_id": str(claims.location_id),
            "started_at": claims.started_at,
            "worker_id": claims.worker_id,
            "returning_call": claims.returning_call,
            "expires_at": claims.expires_at,
        },
        separators=(",", ":"),
    ).encode()
    return f"{base64.urlsafe_b64encode(body).decode()}.{_sign(secret, body)}"


_ATTEMPT_DOMAIN = b"dial-attempt."


def issue_attempt_token(secret: bytes, claims: AttemptClaims) -> str:
    body = json.dumps(
        {
            "attempt_id": str(claims.attempt_id),
            "tenant_id": str(claims.tenant_id),
            "location_id": str(claims.location_id),
            "expires_at": claims.expires_at,
        },
        separators=(",", ":"),
    ).encode()
    signature = _sign(secret, _ATTEMPT_DOMAIN + body)
    return f"{base64.urlsafe_b64encode(body).decode()}.{signature}"


def verify_attempt_token(
    secret: bytes, token: str, now: float | None = None, *, check_expiry: bool = True
) -> AttemptClaims:
    """Check the signature and, unless told otherwise, the expiry of a dial token.

    ``check_expiry=False`` is for events that only need the signed tenant, such as the end of
    a call that outlived the token.
    """
    encoded, separator, signature = token.partition(".")
    if not separator:
        raise InvalidMediaToken
    try:
        body = base64.urlsafe_b64decode(encoded.encode())
        expected = _sign(secret, _ATTEMPT_DOMAIN + body).encode()
        if not hmac.compare_digest(expected, signature.encode()):
            raise InvalidMediaToken
        raw = json.loads(body)
        claims = AttemptClaims(
            attempt_id=UUID(raw["attempt_id"]),
            tenant_id=UUID(raw["tenant_id"]),
            location_id=UUID(raw["location_id"]),
            expires_at=float(raw["expires_at"]),
        )
    except (binascii.Error, ValueError, KeyError, TypeError) as error:
        raise InvalidMediaToken from error
    if check_expiry and (now if now is not None else time.time()) >= claims.expires_at:
        raise InvalidMediaToken
    return claims


def verify_media_token(secret: bytes, token: str, now: float | None = None) -> MediaClaims:
    encoded, separator, signature = token.partition(".")
    if not separator:
        raise InvalidMediaToken
    try:
        body = base64.urlsafe_b64decode(encoded.encode())
        expected = _sign(secret, body).encode()
        if not hmac.compare_digest(expected, signature.encode()):
            raise InvalidMediaToken
        raw = json.loads(body)
        claims = MediaClaims(
            call_id=UUID(raw["call_id"]),
            tenant_id=UUID(raw["tenant_id"]),
            location_id=UUID(raw["location_id"]),
            started_at=raw["started_at"],
            worker_id=raw["worker_id"],
            returning_call=bool(raw["returning_call"]),
            expires_at=float(raw["expires_at"]),
            attempt_id=UUID(raw["attempt_id"]) if "attempt_id" in raw else None,
        )
    except (binascii.Error, ValueError, KeyError, TypeError) as error:
        raise InvalidMediaToken from error
    if (now if now is not None else time.time()) >= claims.expires_at:
        raise InvalidMediaToken
    return claims
