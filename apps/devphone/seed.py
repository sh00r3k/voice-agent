"""Seed the demo tenants on the local stand: python -m apps.devphone.seed

Needs DATABASE_URL_MIGRATE (superuser) and APP_ENV=development. Idempotent: an existing tenant
is left as it is. Writes the pack config directly: legal gates guard real tenants
(apps/admin), and these tenants are synthetic and never take a real call (ADR-0009).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from apps.devphone.demo import LOCATION, PROVIDER, SERVICES, TIMEZONE, demo_slots
from core.db.migrate import migrate
from core.db.tenant import tenant_transaction
from core.integrations import cache
from core.integrations.models import Service
from core.packs.loader import load_pack, manifest_digest
from core.packs.schema import PackManifest
from core.security.allowlist import UNRESTRICTED_ENVIRONMENTS

PACKS = Path(__file__).resolve().parents[2] / "packs"
DISCLOSURE = "С вами говорит виртуальный помощник."


@dataclass(frozen=True)
class Demo:
    key: str
    name: str
    number: str
    transfer_target: str
    pack: str
    greeting: str
    location: str
    services: tuple[Service, ...]
    with_slots: bool = False
    synced: bool = False  # on the jobs worker's sync list (the fake booking system)
    settings: dict[str, object] = field(default_factory=dict)


DEMOS = (
    Demo(
        key="clinic", name="Демо-клиника (синтетика)", number="+79990000100",
        transfer_target="+79990000199", pack="clinic",
        greeting="Здравствуйте! Клиника «Демо», чем могу помочь?",
        location=LOCATION, services=SERVICES, with_slots=True, synced=True,
    ),
)
DEMO_NUMBER = DEMOS[0].number


def _register(admin: psycopg.Connection, manifest: PackManifest) -> None:
    admin.execute(
        "INSERT INTO pack_versions (pack_id, version, manifest, digest, regression_status) "
        "VALUES (%s, %s, %s, %s, 'passed') ON CONFLICT DO NOTHING",
        (manifest.id, manifest.version, Jsonb(manifest.model_dump(mode="json")),
         manifest_digest(manifest)),
    )


def _refresh(admin: psycopg.Connection, tenant_id: UUID, manifest: PackManifest) -> None:
    """A newer pack version in the repo becomes the demo tenant's active one."""
    _register(admin, manifest)
    admin.execute(
        "UPDATE tenant_pack_config SET previous_version = active_version, active_version = %s "
        "WHERE tenant_id = %s AND pack_id = %s AND active_version <> %s",
        (manifest.version, tenant_id, manifest.id, manifest.version),
    )
    admin.commit()


def _seed_one(admin: psycopg.Connection, demo: Demo) -> UUID:
    manifest = load_pack(PACKS / demo.pack)
    found = admin.execute("SELECT id FROM tenants WHERE name = %s", (demo.name,)).fetchone()
    if found is not None:
        _refresh(admin, UUID(str(found[0])), manifest)
        return UUID(str(found[0]))
    tenant = admin.execute(
        "INSERT INTO tenants (name) VALUES (%s) RETURNING id", (demo.name,)
    ).fetchone()
    assert tenant is not None
    tenant_id = UUID(str(tenant[0]))
    location = admin.execute(
        "INSERT INTO locations (tenant_id, name, booking_location_id) "
        "VALUES (%s, 'Центр', %s) RETURNING id",
        (tenant_id, demo.location),
    ).fetchone()
    assert location is not None
    admin.execute(
        "INSERT INTO phone_numbers (tenant_id, location_id, e164) VALUES (%s, %s, %s)",
        (tenant_id, location[0], demo.number),
    )
    admin.execute(
        "INSERT INTO voice_settings (location_id, tenant_id, forwarded_number, "
        "transfer_target, forwarding_mode, greeting, disclosure, timezone) "
        "VALUES (%s, %s, %s, %s, 'always', %s, %s, %s)",
        (location[0], tenant_id, demo.number, demo.transfer_target, demo.greeting, DISCLOSURE,
         str(TIMEZONE)),
    )
    _register(admin, manifest)
    admin.execute(
        "INSERT INTO tenant_pack_config (tenant_id, pack_id, active_version, settings) "
        "VALUES (%s, %s, %s, %s)",
        (tenant_id, manifest.id, manifest.version, Jsonb(demo.settings)),
    )
    if demo.synced:
        # The fake adapter ignores credentials; the row only puts the tenant on the sync list.
        admin.execute(
            "INSERT INTO integration_credentials (tenant_id, provider, key_id, nonce, ciphertext) "
            "VALUES (%s, %s, 'demo', '\\x00', '\\x00')",
            (tenant_id, PROVIDER),
        )
    admin.commit()  # tenant_transaction opens its own, on an idle connection
    with tenant_transaction(admin, tenant_id):
        now = datetime.now(TIMEZONE)
        cache.replace_catalog(admin, tenant_id, PROVIDER, list(demo.services), now)
        if demo.with_slots:
            cache.replace_slots(admin, tenant_id, PROVIDER, demo_slots(now.date()), now)
    return tenant_id


def seed(url: str) -> dict[str, UUID]:
    migrate(url)
    with psycopg.connect(url) as admin:
        return {demo.key: _seed_one(admin, demo) for demo in DEMOS}


def main() -> None:
    if os.environ.get("APP_ENV") not in UNRESTRICTED_ENVIRONMENTS:
        sys.exit("the demo seed runs only with APP_ENV=development")
    for key, tenant in seed(os.environ["DATABASE_URL_MIGRATE"]).items():
        demo = next(d for d in DEMOS if d.key == key)
        print(f"demo {key}: tenant {tenant}, call {demo.number}")


if __name__ == "__main__":
    main()
