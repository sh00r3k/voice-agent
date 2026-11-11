-- Daily retention jobs, one per tenant. Enumerating tenants needs no tenant context,
-- so this is a narrow function that exposes only a count.

SET LOCAL ROLE app_owner;

CREATE INDEX jobs_retention_key ON jobs (dedupe_key, tenant_id) WHERE kind = 'retention.sweep';

CREATE FUNCTION schedule_retention()
  RETURNS bigint
  LANGUAGE sql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    WITH inserted AS (
      INSERT INTO jobs (tenant_id, kind, dedupe_key)
      SELECT t.id, 'retention.sweep', k.key
      FROM tenants t
      -- to_char: a date cast to text would depend on the session DateStyle.
      CROSS JOIN (SELECT 'retention:' || to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS key) k
      WHERE NOT EXISTS (
        SELECT FROM jobs j
        WHERE j.kind = 'retention.sweep' AND j.dedupe_key = k.key AND j.tenant_id = t.id
      )
      ON CONFLICT (tenant_id, kind, dedupe_key)
        WHERE dedupe_key IS NOT NULL AND status IN ('ready', 'running')
        DO NOTHING
      RETURNING 1
    )
    SELECT count(*) FROM inserted
  $$;

REVOKE EXECUTE ON FUNCTION schedule_retention() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION schedule_retention() TO app_reaper;
