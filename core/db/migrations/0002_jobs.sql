-- Postgres job queue (ADR-0002). A lease token rejects late results from a lost lease,
-- including a re-claim by the same worker.

SET LOCAL ROLE app_owner;

CREATE TABLE jobs (
  id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  tenant_id    uuid REFERENCES tenants (id),
  kind         text NOT NULL,
  payload      jsonb NOT NULL DEFAULT '{}',
  status       text NOT NULL DEFAULT 'ready'
               CHECK (status IN ('ready', 'running', 'done', 'dead')),
  priority     smallint NOT NULL DEFAULT 100,
  run_at       timestamptz NOT NULL DEFAULT now(),
  attempts     int NOT NULL DEFAULT 0,
  max_attempts int NOT NULL DEFAULT 8 CHECK (max_attempts > 0),
  locked_by    text,
  locked_until timestamptz,
  lease_token  uuid,
  dedupe_key   text,
  last_error   text CHECK (last_error ~ '^[a-z0-9_.]+$'),
  created_at   timestamptz NOT NULL DEFAULT now()
) WITH (
  autovacuum_vacuum_scale_factor = 0.01,
  autovacuum_analyze_scale_factor = 0.02
);

CREATE INDEX jobs_ready ON jobs (priority, run_at) WHERE status = 'ready';
CREATE INDEX jobs_tenant_ready ON jobs (tenant_id, priority, run_at) WHERE status = 'ready';
CREATE INDEX jobs_tenant_running ON jobs (tenant_id) WHERE status = 'running';
CREATE INDEX jobs_lease ON jobs (locked_until) WHERE status = 'running';
-- NULLS NOT DISTINCT: system jobs have no tenant and must deduplicate too.
CREATE UNIQUE INDEX jobs_dedupe ON jobs (tenant_id, kind, dedupe_key) NULLS NOT DISTINCT
  WHERE dedupe_key IS NOT NULL AND status IN ('ready', 'running');

ALTER TABLE jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE jobs FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON jobs
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT ON jobs TO app_api, app_voice, app_jobs;
GRANT INSERT (tenant_id, kind, payload, priority, run_at, max_attempts, dedupe_key)
  ON jobs TO app_api, app_voice, app_jobs;

CREATE FUNCTION claim_jobs(worker text, batch int, lease_seconds int, tenant_limit int)
  RETURNS TABLE (job_id bigint, tenant_id uuid, kind text, payload jsonb, lease_token uuid,
                 attempts int)
  LANGUAGE plpgsql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
#variable_conflict use_column
DECLARE
  remaining int := batch;
  bucket    record;
  running   int;
  slots     int;
  claimed   int;
BEGIN
  -- Least-loaded tenants first, so one tenant's backlog cannot starve the others.
  FOR bucket IN
    SELECT r.tenant_id
    FROM (SELECT DISTINCT j.tenant_id FROM jobs j
          WHERE j.status = 'ready' AND j.run_at <= now()) r
    ORDER BY
      (SELECT count(*) FROM jobs x
       WHERE x.status = 'running' AND x.tenant_id IS NOT DISTINCT FROM r.tenant_id),
      (SELECT min(x.priority) FROM jobs x
       WHERE x.status = 'ready' AND x.run_at <= now()
         AND x.tenant_id IS NOT DISTINCT FROM r.tenant_id)
  LOOP
    EXIT WHEN remaining <= 0;
    -- Held to commit: concurrent claimers cannot both pass the tenant limit check.
    CONTINUE WHEN NOT pg_try_advisory_xact_lock(
      hashtextextended(COALESCE(bucket.tenant_id::text, 'system'), 7203));

    SELECT count(*) INTO running FROM jobs x
    WHERE x.status = 'running' AND x.tenant_id IS NOT DISTINCT FROM bucket.tenant_id;

    slots := LEAST(remaining, tenant_limit - running);
    CONTINUE WHEN slots <= 0;

    RETURN QUERY
    WITH picked AS (
      SELECT j.id FROM jobs j
      WHERE j.status = 'ready' AND j.run_at <= now()
        AND j.tenant_id IS NOT DISTINCT FROM bucket.tenant_id
      ORDER BY j.priority, j.run_at, j.id
      LIMIT slots
      FOR UPDATE SKIP LOCKED
    )
    UPDATE jobs j
    SET status = 'running',
        attempts = j.attempts + 1,
        locked_by = worker,
        locked_until = clock_timestamp() + make_interval(secs => lease_seconds),
        lease_token = gen_random_uuid()
    FROM picked
    WHERE j.id = picked.id
    RETURNING j.id, j.tenant_id, j.kind, j.payload, j.lease_token, j.attempts;

    GET DIAGNOSTICS claimed = ROW_COUNT;
    remaining := remaining - claimed;
  END LOOP;
END
$$;

-- These three accept only a live lease token. They are functions because system jobs have
-- no tenant and are invisible to app_jobs under RLS.
CREATE FUNCTION extend_lease(job bigint, token uuid, lease_seconds int)
  RETURNS boolean
  LANGUAGE sql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    WITH changed AS (
      UPDATE jobs SET locked_until = clock_timestamp() + make_interval(secs => lease_seconds)
      WHERE id = job AND status = 'running' AND lease_token = token
        AND locked_until > clock_timestamp()
      RETURNING 1
    )
    SELECT EXISTS (SELECT FROM changed)
  $$;

CREATE FUNCTION complete_job(job bigint, token uuid)
  RETURNS boolean
  LANGUAGE sql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    WITH changed AS (
      UPDATE jobs
      SET status = 'done', locked_by = NULL, locked_until = NULL, lease_token = NULL
      WHERE id = job AND status = 'running' AND lease_token = token
        AND locked_until > clock_timestamp()
      RETURNING 1
    )
    SELECT EXISTS (SELECT FROM changed)
  $$;

CREATE FUNCTION fail_job(job bigint, token uuid, error_code text, permanent boolean)
  RETURNS text
  LANGUAGE sql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    WITH changed AS (
      UPDATE jobs
      SET status = CASE WHEN permanent OR attempts >= max_attempts THEN 'dead' ELSE 'ready' END,
          run_at = clock_timestamp()
                   + make_interval(secs => LEAST(3600, 5 * power(2, attempts)::double precision)),
          last_error = left(error_code, 200),
          locked_by = NULL, locked_until = NULL, lease_token = NULL
      WHERE id = job AND status = 'running' AND lease_token = token
        AND locked_until > clock_timestamp()
      RETURNING status
    )
    SELECT status FROM changed
  $$;

CREATE FUNCTION reap_expired(batch int)
  RETURNS TABLE (requeued bigint, dead bigint)
  LANGUAGE sql SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    WITH expired AS (
      SELECT id FROM jobs
      WHERE status = 'running' AND locked_until <= clock_timestamp()
      ORDER BY locked_until
      LIMIT batch
      FOR UPDATE SKIP LOCKED
    ), changed AS (
      UPDATE jobs j
      SET status = CASE WHEN j.attempts >= j.max_attempts THEN 'dead' ELSE 'ready' END,
          run_at = clock_timestamp(),
          last_error = 'lease_expired',
          locked_by = NULL, locked_until = NULL, lease_token = NULL
      FROM expired
      WHERE j.id = expired.id
      RETURNING j.status
    )
    SELECT count(*) FILTER (WHERE status = 'ready'), count(*) FILTER (WHERE status = 'dead')
    FROM changed
  $$;

REVOKE EXECUTE ON FUNCTION
  claim_jobs(text, int, int, int), extend_lease(bigint, uuid, int), complete_job(bigint, uuid),
  fail_job(bigint, uuid, text, boolean), reap_expired(int)
  FROM PUBLIC;
GRANT EXECUTE ON FUNCTION
  claim_jobs(text, int, int, int), extend_lease(bigint, uuid, int), complete_job(bigint, uuid),
  fail_job(bigint, uuid, text, boolean)
  TO app_jobs;
GRANT EXECUTE ON FUNCTION reap_expired(int) TO app_reaper;
