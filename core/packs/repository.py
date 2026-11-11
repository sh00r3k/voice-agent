"""Pack versions and per-tenant activation. Activation needs a passed regression (WR-3)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from core.ops.legal_gates import (
    REGISTRY_PATH,
    require_audio_recording_allowed,
    require_tenant_activation_allowed,
)
from core.packs.loader import manifest_digest, parse_manifest, validate_settings
from core.packs.schema import PackManifest


class ActivationRefused(RuntimeError):
    """The version has no passed regression, so the tenant stays on its current version."""


class NoPreviousVersion(RuntimeError):
    """There is nothing to roll back to."""


class PackNotConfigured(RuntimeError):
    """The tenant has no active version of this pack."""


def register_version(conn: psycopg.Connection, manifest: PackManifest) -> None:
    conn.execute(
        "INSERT INTO pack_versions (pack_id, version, manifest, digest) VALUES (%s, %s, %s, %s)",
        (
            manifest.id,
            manifest.version,
            Jsonb(manifest.model_dump(mode="json")),
            manifest_digest(manifest),
        ),
    )


def record_regression(conn: psycopg.Connection, manifest: PackManifest, *, passed: bool) -> None:
    conn.execute(
        "UPDATE pack_versions SET regression_status = %s WHERE pack_id = %s AND version = %s",
        ("passed" if passed else "failed", manifest.id, manifest.version),
    )


def _require_legal(conn: psycopg.Connection, pack_id: str, version: str, gates: Path) -> None:
    """Open legal blockers refuse the version before anything is written (WR-4).

    Raises ActionBlocked, or LegalGatesUnavailable when the registry cannot be read.
    """
    require_tenant_activation_allowed(pack_id, gates)
    row = conn.execute(
        "SELECT manifest FROM pack_versions WHERE pack_id = %s AND version = %s",
        (pack_id, version),
    ).fetchone()
    if row is not None and parse_manifest(row[0]).recording_policy.enabled:
        require_audio_recording_allowed(pack_id, gates)


def activate(
    conn: psycopg.Connection,
    tenant_id: UUID,
    pack_id: str,
    version: str,
    *,
    gates: Path = REGISTRY_PATH,
) -> None:
    """Point the tenant at a version, in the caller's tenant transaction."""
    _require_legal(conn, pack_id, version, gates)
    try:
        with conn.transaction():
            conn.execute(
                "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version) "
                "VALUES (%s, %s, %s) "
                "ON CONFLICT (tenant_id, pack_id) DO UPDATE SET "
                "previous_version = tenant_pack_config.active_version, "
                "active_version = EXCLUDED.active_version, updated_at = now() "
                "WHERE tenant_pack_config.active_version <> EXCLUDED.active_version",
                (tenant_id, pack_id, version),
            )
    except psycopg.errors.ForeignKeyViolation as error:
        raise ActivationRefused(f"{pack_id}/{version}") from error


def rollback(
    conn: psycopg.Connection, tenant_id: UUID, pack_id: str, *, gates: Path = REGISTRY_PATH
) -> str:
    """Return the tenant to the previous version. New calls pick it up; active ones keep theirs."""
    previous = conn.execute(
        "SELECT previous_version FROM tenant_pack_config "
        "WHERE tenant_id = %s AND pack_id = %s AND previous_version IS NOT NULL",
        (tenant_id, pack_id),
    ).fetchone()
    if previous is None:
        raise NoPreviousVersion(pack_id)
    # The previous version may record audio where the current one does not.
    _require_legal(conn, pack_id, str(previous[0]), gates)
    row = conn.execute(
        "UPDATE tenant_pack_config SET active_version = previous_version, "
        "previous_version = NULL, updated_at = now() "
        "WHERE tenant_id = %s AND pack_id = %s AND previous_version IS NOT NULL "
        "RETURNING active_version",
        (tenant_id, pack_id),
    ).fetchone()
    if row is None:
        raise NoPreviousVersion(pack_id)
    return str(row[0])


def active_manifest(conn: psycopg.Connection, tenant_id: UUID, pack_id: str) -> PackManifest:
    """The manifest a new call must pin for its whole duration."""
    row = conn.execute(
        "SELECT v.manifest FROM tenant_pack_config c "
        "JOIN pack_versions v ON v.pack_id = c.pack_id AND v.version = c.active_version "
        "WHERE c.tenant_id = %s AND c.pack_id = %s",
        (tenant_id, pack_id),
    ).fetchone()
    if row is None:
        raise PackNotConfigured(pack_id)
    return parse_manifest(row[0])


def update_settings(
    conn: psycopg.Connection, tenant_id: UUID, pack_id: str, settings: Mapping[str, Any]
) -> None:
    manifest = active_manifest(conn, tenant_id, pack_id)
    validate_settings(manifest, settings)
    conn.execute(
        "UPDATE tenant_pack_config SET settings = %s, updated_at = now() "
        "WHERE tenant_id = %s AND pack_id = %s",
        (Jsonb(dict(settings)), tenant_id, pack_id),
    )
