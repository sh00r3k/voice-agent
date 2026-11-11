-- Booking integrations: encrypted credentials, read caches, external write ledger and the
-- administrator fallback queue. Every table is tenant data under forced row level security.

SET LOCAL ROLE app_owner;

CREATE TABLE integration_credentials (
  tenant_id  uuid NOT NULL REFERENCES tenants (id),
  provider   text NOT NULL,
  key_id     text NOT NULL,
  nonce      bytea NOT NULL,
  ciphertext bytea NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, provider)
);

-- Freshness is per scope: an empty schedule is still a fresh one.
CREATE TABLE integration_sync_state (
  tenant_id uuid NOT NULL REFERENCES tenants (id),
  provider  text NOT NULL,
  scope     text NOT NULL CHECK (scope IN ('catalog', 'slots', 'appointments')),
  synced_at timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, provider, scope)
);

CREATE TABLE catalog_cache (
  tenant_id        uuid NOT NULL REFERENCES tenants (id),
  provider         text NOT NULL,
  service_id       text NOT NULL,
  location_id      text NOT NULL,
  name             text NOT NULL,
  duration_minutes int NOT NULL CHECK (duration_minutes > 0),
  price_minor      bigint CHECK (price_minor >= 0),
  synced_at        timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, provider, service_id, location_id)
);

CREATE TABLE slots_cache (
  tenant_id   uuid NOT NULL REFERENCES tenants (id),
  provider    text NOT NULL,
  slot_id     text NOT NULL,
  service_id  text NOT NULL,
  location_id text NOT NULL,
  resource_id text NOT NULL,
  starts_at   timestamptz NOT NULL,
  ends_at     timestamptz NOT NULL CHECK (ends_at > starts_at),
  synced_at   timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, provider, slot_id)
);
CREATE INDEX slots_cache_offer
  ON slots_cache (tenant_id, provider, service_id, location_id, starts_at);

CREATE TABLE appointments_cache (
  tenant_id     uuid NOT NULL REFERENCES tenants (id),
  provider      text NOT NULL,
  external_id   text NOT NULL,
  source        text NOT NULL,
  contact_phone text NOT NULL,
  service_id    text NOT NULL,
  location_id   text NOT NULL,
  starts_at     timestamptz NOT NULL,
  status        text NOT NULL CHECK (status IN ('active', 'cancelled')),
  last_seen_at  timestamptz NOT NULL,
  PRIMARY KEY (tenant_id, provider, external_id)
);
CREATE INDEX appointments_cache_upcoming ON appointments_cache (tenant_id, starts_at)
  WHERE status = 'active';

-- One row per external write. The unique key is what makes a repeated operation a no-op.
CREATE TABLE bookings (
  id                 uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id          uuid NOT NULL REFERENCES tenants (id),
  call_id            uuid NOT NULL,
  operation          text NOT NULL CHECK (operation IN ('create', 'reschedule', 'cancel')),
  idempotency_key    text NOT NULL,
  provider           text NOT NULL,
  slot_id            text NOT NULL,
  service_id         text NOT NULL,
  location_id        text NOT NULL,
  resource_id        text NOT NULL,
  starts_at          timestamptz NOT NULL,
  ends_at            timestamptz NOT NULL,
  target_external_id text,
  contact_name       text NOT NULL,
  contact_phone      text NOT NULL,
  status             text NOT NULL DEFAULT 'pending' CHECK (status IN (
                       'pending', 'confirmed', 'rejected', 'failed', 'unknown', 'not_found',
                       'unresolved')),
  external_id        text,
  created_at         timestamptz NOT NULL DEFAULT now(),
  updated_at         timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, idempotency_key),
  UNIQUE (tenant_id, id),
  -- A booking counts as created only with the identifier from the client's system.
  CHECK (status <> 'confirmed' OR external_id IS NOT NULL)
);
CREATE INDEX bookings_open ON bookings (tenant_id, status) WHERE status IN ('pending', 'unknown');

-- The fallback queue for administrators. awaiting_reconcile blocks manual booking.
CREATE TABLE booking_requests (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id     uuid NOT NULL REFERENCES tenants (id),
  call_id       uuid NOT NULL,
  dedupe_key    text NOT NULL,
  booking_id    uuid,
  contact_name  text NOT NULL,
  contact_phone text NOT NULL,
  topic         text NOT NULL,
  status        text NOT NULL CHECK (status IN ('open', 'awaiting_reconcile', 'closed')),
  outcome       text,
  external_id   text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  closed_at     timestamptz,
  UNIQUE (tenant_id, dedupe_key),
  FOREIGN KEY (tenant_id, booking_id) REFERENCES bookings (tenant_id, id)
);
CREATE INDEX booking_requests_queue ON booking_requests (tenant_id, status, created_at);

DO $$
DECLARE
  table_name text;
BEGIN
  FOREACH table_name IN ARRAY ARRAY[
    'integration_credentials', 'integration_sync_state', 'catalog_cache', 'slots_cache',
    'appointments_cache', 'bookings', 'booking_requests'
  ] LOOP
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', table_name);
    EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', table_name);
    EXECUTE format(
      'CREATE POLICY tenant_isolation ON %I USING (tenant_id = current_tenant()) '
      'WITH CHECK (tenant_id = current_tenant())',
      table_name
    );
  END LOOP;
END
$$;

GRANT SELECT ON integration_credentials TO app_voice, app_jobs;
GRANT SELECT, INSERT, UPDATE ON integration_credentials TO app_api;

GRANT SELECT ON integration_sync_state, catalog_cache, slots_cache TO app_voice;
GRANT SELECT, INSERT, UPDATE, DELETE ON integration_sync_state, catalog_cache, slots_cache
  TO app_jobs, app_api;
-- A slot the client's system refused is dropped at once, so it is not offered again.
GRANT DELETE ON slots_cache TO app_voice;

GRANT SELECT ON appointments_cache TO app_voice, app_api;
GRANT SELECT, INSERT, UPDATE ON appointments_cache TO app_jobs;

GRANT SELECT, INSERT, UPDATE ON bookings, booking_requests TO app_voice, app_jobs;
GRANT SELECT ON bookings TO app_api;
GRANT SELECT, UPDATE ON booking_requests TO app_api;
