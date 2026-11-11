-- Listing abandoned calls needs no tenant context, so a narrow function exposes only their
-- identifiers. Closing them happens in the owning tenant's own transaction.

SET LOCAL ROLE app_owner;

CREATE FUNCTION stale_calls(batch int, older_than_seconds int)
  RETURNS TABLE (call_id uuid, tenant_id uuid, started_at timestamptz, worker_id text,
                 telephony_ended boolean)
  LANGUAGE sql STABLE SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$
    SELECT c.id, c.tenant_id, c.started_at, c.worker_id, c.telephony_ended_at IS NOT NULL
    FROM calls c
    WHERE c.status = 'active'
      AND c.started_at < now() - make_interval(secs => older_than_seconds)
    ORDER BY c.started_at
    LIMIT batch
  $$;

REVOKE EXECUTE ON FUNCTION stale_calls(int, int) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION stale_calls(int, int) TO app_reaper;

-- The reaper closes a call together with its follow-up job, exactly as a worker does.
GRANT SELECT ON jobs TO app_reaper;
GRANT INSERT (tenant_id, kind, payload, priority, run_at, max_attempts, dedupe_key)
  ON jobs TO app_reaper;
