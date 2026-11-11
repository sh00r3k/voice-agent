-- Billable bot minutes per call. Holds no call content, so it outlives call retention and has
-- no foreign key to the partitioned calls table.

SET LOCAL ROLE app_owner;

CREATE TABLE usage_minutes (
  tenant_id   uuid NOT NULL REFERENCES tenants (id),
  location_id uuid NOT NULL,
  call_id     uuid NOT NULL,
  started_at  timestamptz NOT NULL,
  bot_seconds int NOT NULL CHECK (bot_seconds >= 0),
  created_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, call_id),
  FOREIGN KEY (tenant_id, location_id) REFERENCES locations (tenant_id, id)
);
CREATE INDEX usage_minutes_period ON usage_minutes (tenant_id, location_id, started_at);

ALTER TABLE usage_minutes ENABLE ROW LEVEL SECURITY;
ALTER TABLE usage_minutes FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON usage_minutes
  USING (tenant_id = current_tenant()) WITH CHECK (tenant_id = current_tenant());

-- The console only reads: a billing figure cannot be edited through the API role.
GRANT SELECT ON usage_minutes TO app_api;
GRANT SELECT, INSERT ON usage_minutes TO app_voice, app_jobs;
