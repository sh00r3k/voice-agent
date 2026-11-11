"""Password hashes and signed session tokens, standard library only."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from uuid import UUID

_SCRYPT_N = 2**15
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_MAXMEM = 64 * 1024 * 1024
_MAX_PASSWORD = 1024


@dataclass(frozen=True)
class Identity:
    user_id: UUID
    tenant_id: UUID


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=n, r=r, p=p, maxmem=_SCRYPT_MAXMEM, dklen=32
    )


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt.hex()}${digest.hex()}"


# Verified when the email is unknown, so response time does not reveal which emails exist.
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def verify_password(password: str, stored: str) -> bool:
    if len(password) > _MAX_PASSWORD:
        return False
    try:
        scheme, n, r, p, salt, digest = stored.split("$")
        if scheme != "scrypt":
            return False
        actual = _scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p))
        return hmac.compare_digest(actual, bytes.fromhex(digest))
    except (ValueError, MemoryError):
        return False


def _sign(payload: bytes, secret: str) -> str:
    return hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()


def issue_token(identity: Identity, secret: str, ttl_seconds: int) -> str:
    body = {
        "u": str(identity.user_id),
        "t": str(identity.tenant_id),
        "exp": int(time.time()) + ttl_seconds,
    }
    payload = base64.urlsafe_b64encode(json.dumps(body).encode())
    return f"{payload.decode()}.{_sign(payload, secret)}"


def read_token(token: str, secret: str) -> Identity | None:
    """Return the identity of a valid, unexpired token, otherwise None."""
    payload_text, _, signature = token.partition(".")
    try:
        payload = payload_text.encode("ascii")
        if not hmac.compare_digest(_sign(payload, secret), signature):
            return None
        body = json.loads(base64.urlsafe_b64decode(payload))
        if int(body["exp"]) <= time.time():
            return None
        return Identity(UUID(body["u"]), UUID(body["t"]))
    except (UnicodeError, binascii.Error, ValueError, KeyError, TypeError):
        return None
