-- Post-call QA results. call_id has no foreign key: calls is partitioned and owned by M2.
-- A queue never moves down: see save_result, and the trigger below for exhausted jobs.

SET LOCAL ROLE app_owner;

CREATE FUNCTION qa_queue_rank(queue text) RETURNS int
  LANGUAGE sql IMMUTABLE
  SET search_path = pg_catalog
  AS $$ SELECT CASE queue WHEN 'urgent' THEN 2 WHEN 'human_review' THEN 1 ELSE 0 END $$;

CREATE TABLE qa_results (
  tenant_id      uuid NOT NULL REFERENCES tenants (id),
  call_id        uuid NOT NULL,
  status         text NOT NULL CHECK (status IN ('scored', 'failed')),
  queue          text NOT NULL CHECK (queue IN ('auto_pass', 'human_review', 'urgent')),
  score_pct      numeric(5, 1),
  flags          jsonb NOT NULL DEFAULT '[]',
  reasons        text[] NOT NULL DEFAULT '{}',
  reason_codes   text[] NOT NULL DEFAULT '{}',
  error_codes    text[] NOT NULL DEFAULT '{}',
  intent         text,
  resolution     text,
  booked         boolean NOT NULL DEFAULT false,
  transferred    boolean NOT NULL DEFAULT false,
  synthetic      boolean NOT NULL DEFAULT false,
  provider       text,
  policy_version text,
  started_at     timestamptz NOT NULL DEFAULT now(),
  updated_at     timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant_id, call_id)
);

CREATE INDEX qa_results_queue ON qa_results (tenant_id, queue, started_at);
CREATE INDEX qa_results_time ON qa_results (tenant_id, started_at);

ALTER TABLE qa_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE qa_results FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON qa_results
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT, INSERT, UPDATE, DELETE ON qa_results TO app_jobs;
GRANT SELECT ON qa_results TO app_api;

-- Not SECURITY DEFINER: only fail_job and reap_expired move a job to dead, and both already
-- run as app_owner, which bypasses RLS. That covers reaped jobs, which have no tenant context.
CREATE FUNCTION qa_job_dead() RETURNS trigger
  LANGUAGE plpgsql
  SET search_path = pg_catalog, public, pg_temp
  AS $$
DECLARE
  raw_id text := NEW.payload ->> 'call_id';
BEGIN
  IF raw_id IS NULL OR raw_id !~* '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'
  THEN
    RETURN NEW;
  END IF;
  INSERT INTO qa_results AS r (tenant_id, call_id, status, queue, reasons, reason_codes)
  VALUES (
    NEW.tenant_id, raw_id::uuid, 'failed', 'human_review',
    ARRAY['Оценка не выполнена, нужна ручная проверка: ' || COALESCE(NEW.last_error, 'unknown')],
    ARRAY['qa_failed']
  )
  ON CONFLICT (tenant_id, call_id) DO UPDATE SET
    queue = CASE WHEN qa_queue_rank(r.queue) > qa_queue_rank('human_review')
                 THEN r.queue ELSE 'human_review' END,
    reasons = r.reasons || EXCLUDED.reasons,
    reason_codes = array_append(array_remove(r.reason_codes, 'qa_failed'), 'qa_failed'),
    updated_at = now();
  RETURN NEW;
END
$$;

CREATE TRIGGER qa_job_dead AFTER UPDATE OF status ON jobs
  FOR EACH ROW
  WHEN (NEW.status = 'dead' AND OLD.status <> 'dead'
        AND NEW.kind = 'qa.score' AND NEW.tenant_id IS NOT NULL)
  EXECUTE FUNCTION qa_job_dead();
