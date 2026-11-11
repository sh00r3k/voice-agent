-- One row per guardrail firing. Rule ids only: the fragment text never reaches this table.

SET LOCAL ROLE app_owner;

CREATE TABLE guardrail_hits (
  id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id   uuid NOT NULL REFERENCES tenants (id),
  call_id     uuid NOT NULL,
  rule_id     text NOT NULL CHECK (rule_id ~ '^G-[A-Z]{2,12}$'),
  action      text NOT NULL CHECK (action IN ('allow', 'rewrite', 'replace', 'log')),
  fail_closed boolean NOT NULL DEFAULT false,
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX guardrail_hits_tenant_call ON guardrail_hits (tenant_id, call_id);

ALTER TABLE guardrail_hits ENABLE ROW LEVEL SECURITY;
ALTER TABLE guardrail_hits FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON guardrail_hits
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT ON guardrail_hits TO app_api, app_jobs;
GRANT INSERT (tenant_id, call_id, rule_id, action, fail_closed) ON guardrail_hits TO app_voice;
