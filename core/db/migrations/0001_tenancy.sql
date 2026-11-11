-- Tenancy: roles, core tables, row level security, pre-context lookups, access journal.
-- app_owner has BYPASSRLS and no LOGIN: it only owns objects and runs SECURITY DEFINER
-- functions. Application roles can log in and never bypass RLS.

DO $$
DECLARE
  role_name text;
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_owner') THEN
    CREATE ROLE app_owner NOLOGIN BYPASSRLS;
  END IF;
  FOREACH role_name IN ARRAY ARRAY['app_api', 'app_voice', 'app_jobs', 'app_reaper'] LOOP
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = role_name) THEN
      EXECUTE format('CREATE ROLE %I LOGIN NOBYPASSRLS', role_name);
    END IF;
  END LOOP;
END
$$;

GRANT CREATE, USAGE ON SCHEMA public TO app_owner;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
-- Temp objects can shadow names inside SECURITY DEFINER functions.
DO $$
BEGIN
  EXECUTE format('REVOKE TEMPORARY ON DATABASE %I FROM PUBLIC', current_database());
END
$$;

SET LOCAL ROLE app_owner;

CREATE FUNCTION current_tenant() RETURNS uuid
  LANGUAGE sql STABLE
  SET search_path = pg_catalog
  AS $$ SELECT NULLIF(current_setting('app.tenant_id', true), '')::uuid $$;

CREATE TABLE tenants (
  id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  name           text NOT NULL,
  retention_days int NOT NULL DEFAULT 90 CHECK (retention_days > 0),
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE locations (
  id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id  uuid NOT NULL REFERENCES tenants (id),
  name       text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, id)
);

CREATE TABLE users (
  id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id     uuid NOT NULL REFERENCES tenants (id),
  email         text NOT NULL,
  password_hash text NOT NULL,
  role          text NOT NULL CHECK (role IN ('owner', 'manager', 'operator')),
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, id)
);
CREATE UNIQUE INDEX users_email ON users (lower(email));

CREATE TABLE phone_numbers (
  id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id   uuid NOT NULL REFERENCES tenants (id),
  location_id uuid NOT NULL,
  e164        text NOT NULL CHECK (e164 ~ '^\+[1-9][0-9]{6,14}$'),
  active      boolean NOT NULL DEFAULT true,
  created_at  timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (tenant_id, location_id) REFERENCES locations (tenant_id, id)
);
-- Global on purpose: an active number belongs to exactly one tenant.
CREATE UNIQUE INDEX phone_numbers_active ON phone_numbers (e164) WHERE active;

CREATE TABLE audit_log (
  id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id  uuid NOT NULL REFERENCES tenants (id),
  user_id    uuid,
  action     text NOT NULL,
  call_id    uuid,
  reason     text,
  created_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (tenant_id, user_id) REFERENCES users (tenant_id, id),
  -- Only system actions, such as retention deletes, have no acting user.
  CHECK (user_id IS NOT NULL OR action LIKE 'system.%')
);
CREATE INDEX audit_log_tenant_time ON audit_log (tenant_id, created_at);

DO $$
DECLARE
  table_name text;
  key_column text;
BEGIN
  FOR table_name, key_column IN
    VALUES ('tenants', 'id'), ('locations', 'tenant_id'), ('users', 'tenant_id'),
           ('phone_numbers', 'tenant_id'), ('audit_log', 'tenant_id')
  LOOP
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', table_name);
    EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', table_name);
    EXECUTE format(
      'CREATE POLICY tenant_isolation ON %I USING (%I = current_tenant()) '
      'WITH CHECK (%I = current_tenant())',
      table_name, key_column, key_column
    );
  END LOOP;
END
$$;

-- The API acts for people, so it cannot journal an action as the system.
CREATE POLICY no_forged_system_action ON audit_log AS RESTRICTIVE FOR INSERT TO app_api
  WITH CHECK (action NOT LIKE 'system.%');

GRANT SELECT ON tenants, locations, phone_numbers TO app_api, app_voice, app_jobs;
GRANT SELECT ON users TO app_api, app_jobs;
GRANT INSERT, UPDATE ON locations, phone_numbers, users TO app_api;
-- The journal is append-only for every application role.
GRANT INSERT ON audit_log TO app_api, app_jobs;
GRANT SELECT ON audit_log TO app_api;

CREATE FUNCTION resolve_number(number text)
  RETURNS TABLE (tenant_id uuid, location_id uuid)
  LANGUAGE sql STABLE SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    SELECT p.tenant_id, p.location_id FROM phone_numbers p WHERE p.e164 = number AND p.active
  $$;

CREATE FUNCTION login_lookup(login_email text)
  RETURNS TABLE (user_id uuid, tenant_id uuid, password_hash text, role text)
  LANGUAGE sql STABLE SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    SELECT u.id, u.tenant_id, u.password_hash, u.role
    FROM users u WHERE lower(u.email) = lower(login_email)
  $$;

REVOKE EXECUTE ON FUNCTION resolve_number(text), login_lookup(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION resolve_number(text) TO app_api, app_voice;
GRANT EXECUTE ON FUNCTION login_lookup(text) TO app_api;
