-- Inbound provider events. tenant_id is NULL until the event is attributed to a tenant.

SET LOCAL ROLE app_owner;

CREATE TABLE webhook_inbox (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id    uuid REFERENCES tenants (id),
  provider     text NOT NULL,
  event_id     text NOT NULL,
  payload      jsonb NOT NULL,
  received_at  timestamptz NOT NULL DEFAULT now(),
  processed_at timestamptz,
  UNIQUE (provider, event_id)
);

ALTER TABLE webhook_inbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE webhook_inbox FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON webhook_inbox
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT ON webhook_inbox TO app_api, app_jobs;

CREATE FUNCTION inbox_put(event_provider text, event text, body jsonb, event_tenant uuid)
  RETURNS boolean
  LANGUAGE sql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    WITH inserted AS (
      INSERT INTO webhook_inbox (provider, event_id, payload, tenant_id)
      VALUES (event_provider, event, body, event_tenant)
      ON CONFLICT (provider, event_id) DO NOTHING
      RETURNING 1
    )
    SELECT EXISTS (SELECT FROM inserted)
  $$;

REVOKE EXECUTE ON FUNCTION inbox_put(text, text, jsonb, uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION inbox_put(text, text, jsonb, uuid) TO app_api;
