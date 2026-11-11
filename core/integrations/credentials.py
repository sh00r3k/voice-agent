"""Client API tokens, encrypted at rest with AES-GCM and bound to their tenant and provider."""

from __future__ import annotations

import base64
import binascii
import os
from collections.abc import Mapping
from uuid import UUID

import psycopg
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from core.db.tenant import tenant_transaction
from core.integrations.errors import CredentialError

_KEYS_ENV = "INTEGRATION_CREDENTIAL_KEYS"
_ACTIVE_ENV = "INTEGRATION_CREDENTIAL_ACTIVE_KEY"
_NONCE_BYTES = 12
_KEY_BYTES = 32


class CredentialCipher:
    """Holds several keys so an old key can still decrypt during rotation."""

    def __init__(self, keys: Mapping[str, bytes], active: str) -> None:
        if active not in keys:
            raise CredentialError("active_key_missing")
        if any(len(key) != _KEY_BYTES for key in keys.values()):
            raise CredentialError("bad_key_length")
        self._keys = dict(keys)
        self._active = active

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> CredentialCipher:
        """Read ``id:base64key`` pairs separated by commas."""
        try:
            pairs = (item.split(":", 1) for item in env[_KEYS_ENV].split(","))
            keys = {key_id: base64.b64decode(value, validate=True) for key_id, value in pairs}
            return cls(keys, env[_ACTIVE_ENV])
        except (KeyError, ValueError, binascii.Error):
            raise CredentialError("bad_key_config") from None

    @staticmethod
    def _aad(tenant_id: UUID, provider: str) -> bytes:
        return f"{tenant_id}:{provider}".encode()

    def encrypt(self, tenant_id: UUID, provider: str, token: str) -> tuple[str, bytes, bytes]:
        nonce = os.urandom(_NONCE_BYTES)
        aad = self._aad(tenant_id, provider)
        ciphertext = AESGCM(self._keys[self._active]).encrypt(nonce, token.encode(), aad)
        return self._active, nonce, ciphertext

    def decrypt(
        self, tenant_id: UUID, provider: str, key_id: str, nonce: bytes, ciphertext: bytes
    ) -> str:
        key = self._keys.get(key_id)
        if key is None:
            raise CredentialError("unknown_key")
        try:
            plain = AESGCM(key).decrypt(nonce, ciphertext, self._aad(tenant_id, provider))
        except InvalidTag:
            raise CredentialError("decrypt_failed") from None
        return plain.decode()


def store_credential(
    conn: psycopg.Connection, cipher: CredentialCipher, tenant_id: UUID, provider: str, token: str
) -> None:
    key_id, nonce, ciphertext = cipher.encrypt(tenant_id, provider, token)
    with tenant_transaction(conn, tenant_id):
        conn.execute(
            """
            INSERT INTO integration_credentials (tenant_id, provider, key_id, nonce, ciphertext)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, provider) DO UPDATE
              SET key_id = EXCLUDED.key_id, nonce = EXCLUDED.nonce,
                  ciphertext = EXCLUDED.ciphertext, updated_at = now()
            """,
            (tenant_id, provider, key_id, nonce, ciphertext),
        )


def load_credential(
    conn: psycopg.Connection, cipher: CredentialCipher, tenant_id: UUID, provider: str
) -> str:
    with tenant_transaction(conn, tenant_id):
        row = conn.execute(
            "SELECT key_id, nonce, ciphertext FROM integration_credentials "
            "WHERE tenant_id = %s AND provider = %s",
            (tenant_id, provider),
        ).fetchone()
    if row is None:
        raise CredentialError("not_found")
    return cipher.decrypt(tenant_id, provider, row[0], bytes(row[1]), bytes(row[2]))
