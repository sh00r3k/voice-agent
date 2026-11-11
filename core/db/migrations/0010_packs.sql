-- Vertical packs: the version catalog, and which version each tenant runs.
-- The composite foreign key makes the regression gate a database invariant: a tenant can
-- only point at a row whose regression_status is 'passed'. No trigger and no definer function.

SET LOCAL ROLE app_owner;

CREATE TABLE pack_versions (
  pack_id           text NOT NULL CHECK (pack_id ~ '^[a-z0-9_-]{1,64}$'),
  version           text NOT NULL CHECK (version ~ '^[0-9A-Za-z.+_-]{1,64}$'),
  manifest          jsonb NOT NULL,
  digest            text NOT NULL CHECK (digest ~ '^[0-9a-f]{64}$'),
  regression_status text NOT NULL DEFAULT 'pending'
                    CHECK (regression_status IN ('pending', 'passed', 'failed')),
  created_at        timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (pack_id, version),
  UNIQUE (pack_id, version, regression_status)
);

-- A shared catalog with no client data: every tenant may read it. The first decision on a
-- version is final, which keeps a passed row from being rewritten.
ALTER TABLE pack_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE pack_versions FORCE ROW LEVEL SECURITY;
CREATE POLICY catalog_read ON pack_versions FOR SELECT USING (true);
CREATE POLICY catalog_register ON pack_versions FOR INSERT
  WITH CHECK (regression_status = 'pending');
CREATE POLICY catalog_decide ON pack_versions FOR UPDATE
  USING (regression_status = 'pending')
  WITH CHECK (regression_status IN ('passed', 'failed'));

GRANT SELECT ON pack_versions TO app_api, app_voice, app_jobs;
GRANT INSERT (pack_id, version, manifest, digest) ON pack_versions TO app_jobs;
GRANT UPDATE (regression_status) ON pack_versions TO app_jobs;

CREATE TABLE tenant_pack_config (
  tenant_id        uuid NOT NULL REFERENCES tenants (id),
  pack_id          text NOT NULL,
  active_version   text NOT NULL,
  previous_version text,
  settings         jsonb NOT NULL DEFAULT '{}',
  updated_at       timestamptz NOT NULL DEFAULT now(),
  required_status  text GENERATED ALWAYS AS ('passed') STORED,
  PRIMARY KEY (tenant_id, pack_id),
  FOREIGN KEY (pack_id, active_version, required_status)
    REFERENCES pack_versions (pack_id, version, regression_status),
  FOREIGN KEY (pack_id, previous_version, required_status)
    REFERENCES pack_versions (pack_id, version, regression_status)
);

ALTER TABLE tenant_pack_config ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_pack_config FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON tenant_pack_config
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT ON tenant_pack_config TO app_api, app_voice, app_jobs;
GRANT INSERT (tenant_id, pack_id, active_version, previous_version, settings)
  ON tenant_pack_config TO app_api;
GRANT UPDATE (active_version, previous_version, settings, updated_at)
  ON tenant_pack_config TO app_api;
