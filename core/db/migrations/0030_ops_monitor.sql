-- Monitoring role. It sees the queue only through two columns and needs no definer function:
-- no payload, kind or tenant is readable, so metrics cannot carry call data (SR-1).

DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_monitor') THEN
    CREATE ROLE app_monitor LOGIN NOBYPASSRLS;
  END IF;
END
$$;

-- Needed for backend_xmin of other sessions in pg_stat_activity.
GRANT pg_read_all_stats TO app_monitor;

SET LOCAL ROLE app_owner;

GRANT SELECT (status, run_at) ON jobs TO app_monitor;
CREATE POLICY monitor_queue_age ON jobs FOR SELECT TO app_monitor USING (true);
