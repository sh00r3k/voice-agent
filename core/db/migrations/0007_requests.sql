-- Requests for a person to act, such as a callback after a failed transfer.

SET LOCAL ROLE app_owner;

CREATE TABLE requests (
  id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  tenant_id       uuid NOT NULL REFERENCES tenants (id),
  location_id     uuid NOT NULL,
  call_id         uuid,
  call_started_at timestamptz,
  kind            text NOT NULL CHECK (kind IN ('callback')),
  reason          text NOT NULL CHECK (reason ~ '^[a-z0-9_.]+$'),
  status          text NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'done')),
  created_at      timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (tenant_id, location_id) REFERENCES locations (tenant_id, id),
  -- Includes started_at, the partition key of calls.
  FOREIGN KEY (tenant_id, call_id, call_started_at) REFERENCES calls (tenant_id, id, started_at),
  CHECK ((call_id IS NULL) = (call_started_at IS NULL))
);
-- One callback per call, so a retried transfer branch cannot create a second request.
CREATE UNIQUE INDEX requests_one_callback_per_call ON requests (tenant_id, call_id)
  WHERE kind = 'callback' AND call_id IS NOT NULL;
CREATE INDEX requests_tenant_open ON requests (tenant_id, created_at) WHERE status = 'open';

ALTER TABLE requests ENABLE ROW LEVEL SECURITY;
ALTER TABLE requests FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON requests
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT, INSERT ON requests TO app_voice;
GRANT SELECT, UPDATE (status) ON requests TO app_api;
GRANT SELECT ON requests TO app_jobs;
