-- Service outbound (ADR-0005): consent journal, suppression list, campaigns of a closed set
-- of kinds, contacts bound to a source record, and one row per dial attempt.
-- No definer functions: the source trigger runs as the caller, under the tenant's RLS.

SET LOCAL ROLE app_owner;

-- Append-only journal. The only change allowed to a row is its revocation.
CREATE TABLE consents (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id      uuid NOT NULL REFERENCES tenants (id),
  phone          text NOT NULL CHECK (phone ~ '^\+[1-9][0-9]{6,14}$'),
  -- ADR-0005: consent names who will call.
  caller_name    text NOT NULL CHECK (btrim(caller_name) <> ''),
  purposes       text[] NOT NULL CHECK (
                   cardinality(purposes) > 0
                   AND purposes <@ ARRAY['confirmation', 'reminder', 'order_ready', 'callback']
                 ),
  form           text NOT NULL CHECK (form IN ('verbal_in_call', 'written', 'web_form')),
  -- An opaque pointer to the proof, never the proof's content.
  evidence_ref   text NOT NULL CHECK (evidence_ref ~ '^[a-z0-9_:.-]{1,200}$'),
  source_call_id uuid,
  granted_at     timestamptz NOT NULL,
  expires_at     timestamptz,
  revoked_at     timestamptz,
  created_at     timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, id),
  CHECK (expires_at IS NULL OR expires_at > granted_at)
);
CREATE INDEX consents_phone ON consents (tenant_id, phone) WHERE revoked_at IS NULL;

-- Per tenant on purpose: each tenant is a separate data operator, so a shared list would
-- disclose that a person dealt with another tenant.
CREATE TABLE suppression (
  tenant_id  uuid NOT NULL REFERENCES tenants (id),
  phone      text NOT NULL CHECK (phone ~ '^\+[1-9][0-9]{6,14}$'),
  reason     text NOT NULL CHECK (reason IN ('opt_out', 'admin')),
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, phone)
);

-- The closed list of kinds is the machine rule behind ADR-0005. There is no message text
-- column: nothing here can carry an advertisement.
CREATE TABLE campaigns (
  id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id         uuid NOT NULL REFERENCES tenants (id),
  location_id       uuid NOT NULL,
  kind              text NOT NULL
                    CHECK (kind IN ('confirmation', 'reminder', 'order_ready', 'callback')),
  caller_name       text NOT NULL CHECK (btrim(caller_name) <> ''),
  status            text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'active', 'stopped')),
  timezone          text NOT NULL,
  window_start      time NOT NULL DEFAULT '09:00',
  window_end        time NOT NULL DEFAULT '20:00',
  max_attempts      smallint NOT NULL DEFAULT 2 CHECK (max_attempts BETWEEN 1 AND 3),
  retry_minutes     int NOT NULL DEFAULT 120 CHECK (retry_minutes BETWEEN 30 AND 1440),
  max_concurrent    smallint NOT NULL DEFAULT 5 CHECK (max_concurrent BETWEEN 1 AND 50),
  daily_phone_limit smallint NOT NULL DEFAULT 2 CHECK (daily_phone_limit BETWEEN 1 AND 3),
  created_at        timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, id),
  FOREIGN KEY (tenant_id, location_id) REFERENCES locations (tenant_id, id),
  -- The configurable window stays within these bounds; LG-3 may narrow them.
  CONSTRAINT campaign_window_bounds CHECK (
    window_start >= '09:00' AND window_end <= '21:00' AND window_start < window_end
  )
);

-- No foreign key to the source: appointments_cache is a replaceable cache. The trigger
-- below checks the source at load, and the dialer checks it again before each dial.
CREATE TABLE campaign_contacts (
  id                      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id               uuid NOT NULL REFERENCES tenants (id),
  campaign_id             uuid NOT NULL,
  phone                   text NOT NULL CHECK (phone ~ '^\+[1-9][0-9]{6,14}$'),
  appointment_provider    text,
  appointment_external_id text,
  request_id              uuid,
  status                  text NOT NULL DEFAULT 'pending' CHECK (status IN (
                            'pending', 'in_progress', 'done', 'exhausted', 'cancelled')),
  closed_reason           text CHECK (closed_reason ~ '^[a-z0-9_.]+$'),
  attempts                smallint NOT NULL DEFAULT 0 CHECK (attempts >= 0),
  next_attempt_at         timestamptz NOT NULL DEFAULT now(),
  created_at              timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, id),
  UNIQUE (tenant_id, campaign_id, appointment_provider, appointment_external_id),
  UNIQUE (tenant_id, campaign_id, request_id),
  FOREIGN KEY (tenant_id, campaign_id) REFERENCES campaigns (tenant_id, id),
  CONSTRAINT contact_has_one_source CHECK (
    (appointment_external_id IS NOT NULL AND appointment_provider IS NOT NULL
     AND request_id IS NULL)
    OR (appointment_external_id IS NULL AND appointment_provider IS NULL
        AND request_id IS NOT NULL)
  )
);
CREATE INDEX campaign_contacts_due ON campaign_contacts (tenant_id, campaign_id, next_attempt_at)
  WHERE status = 'pending';
CREATE INDEX campaign_contacts_phone ON campaign_contacts (tenant_id, phone)
  WHERE status = 'pending';

CREATE TABLE dial_attempts (
  id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id           uuid NOT NULL REFERENCES tenants (id),
  campaign_id         uuid NOT NULL,
  campaign_contact_id uuid NOT NULL,
  attempt             smallint NOT NULL CHECK (attempt > 0),
  phone               text NOT NULL CHECK (phone ~ '^\+[1-9][0-9]{6,14}$'),
  status              text NOT NULL DEFAULT 'started' CHECK (status IN (
                        'started', 'answered', 'no_answer', 'busy', 'voicemail', 'failed',
                        'not_placed')),
  provider_call_id    text,
  started_at          timestamptz NOT NULL,
  ended_at            timestamptz,
  UNIQUE (tenant_id, id),
  -- One row per attempt: a re-delivered job finds it and reconciles instead of dialing.
  UNIQUE (campaign_contact_id, attempt),
  FOREIGN KEY (tenant_id, campaign_id) REFERENCES campaigns (tenant_id, id),
  FOREIGN KEY (tenant_id, campaign_contact_id) REFERENCES campaign_contacts (tenant_id, id)
);
-- One live dial per number within a tenant, across campaigns.
CREATE UNIQUE INDEX dial_attempts_one_live ON dial_attempts (tenant_id, phone)
  WHERE ended_at IS NULL;
CREATE INDEX dial_attempts_live_campaign ON dial_attempts (tenant_id, campaign_id)
  WHERE ended_at IS NULL;
CREATE INDEX dial_attempts_phone_time ON dial_attempts (tenant_id, phone, started_at);

-- The phone always comes from the source record, so an arbitrary list cannot be loaded.
-- Not SECURITY DEFINER: the lookups below run under the caller's tenant context.
CREATE FUNCTION bind_campaign_contact() RETURNS trigger
  LANGUAGE plpgsql
  SET search_path = pg_catalog, public, pg_temp
  AS $$
DECLARE
  campaign_kind text;
  source_phone  text;
BEGIN
  SELECT c.kind INTO campaign_kind FROM campaigns c
  WHERE c.tenant_id = NEW.tenant_id AND c.id = NEW.campaign_id;

  IF campaign_kind IN ('confirmation', 'reminder') THEN
    SELECT a.contact_phone INTO source_phone FROM appointments_cache a
    WHERE a.tenant_id = NEW.tenant_id AND a.provider = NEW.appointment_provider
      AND a.external_id = NEW.appointment_external_id
      AND a.status = 'active' AND a.starts_at > now();
  ELSIF campaign_kind IN ('order_ready', 'callback') THEN
    SELECT cu.phone INTO source_phone
    FROM requests r
    JOIN calls ca ON ca.tenant_id = r.tenant_id AND ca.id = r.call_id
                 AND ca.started_at = r.call_started_at
    JOIN customers cu ON cu.tenant_id = ca.tenant_id AND cu.id = ca.customer_id
    WHERE r.tenant_id = NEW.tenant_id AND r.id = NEW.request_id AND r.status = 'open';
  END IF;

  IF source_phone IS NULL THEN
    RAISE EXCEPTION 'contact has no valid source' USING ERRCODE = 'check_violation';
  END IF;
  NEW.phone := source_phone;
  RETURN NEW;
END
$$;

CREATE TRIGGER campaign_contact_source BEFORE INSERT ON campaign_contacts
  FOR EACH ROW EXECUTE FUNCTION bind_campaign_contact();

DO $$
DECLARE
  table_name text;
BEGIN
  FOREACH table_name IN ARRAY ARRAY[
    'consents', 'suppression', 'campaigns', 'campaign_contacts', 'dial_attempts'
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

GRANT SELECT ON consents, suppression, campaigns, campaign_contacts, dial_attempts
  TO app_api, app_voice, app_jobs;

GRANT INSERT ON consents TO app_api, app_voice;
GRANT UPDATE (revoked_at) ON consents TO app_api, app_voice;
GRANT INSERT ON suppression TO app_api, app_voice;

-- kind, caller_name and the window cannot change after creation: only status can.
GRANT INSERT (tenant_id, location_id, kind, caller_name, timezone, window_start, window_end,
              max_attempts, retry_minutes, max_concurrent, daily_phone_limit)
  ON campaigns TO app_api;
GRANT UPDATE (status) ON campaigns TO app_api, app_jobs;

-- phone is absent: only the source trigger sets it.
GRANT INSERT (tenant_id, campaign_id, appointment_provider, appointment_external_id, request_id)
  ON campaign_contacts TO app_api, app_jobs;
GRANT UPDATE (status, closed_reason, attempts, next_attempt_at) ON campaign_contacts TO app_jobs;
GRANT UPDATE (status, closed_reason) ON campaign_contacts TO app_voice, app_api;

GRANT INSERT ON dial_attempts TO app_jobs;
GRANT UPDATE (status, provider_call_id, ended_at) ON dial_attempts TO app_jobs;
GRANT UPDATE (ended_at) ON dial_attempts TO app_voice;
