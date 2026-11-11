-- Calls, partitioned by month from the first migration: AR-4 forbids rebuilding the table.
-- Partitions are created ahead by this migration; a call outside them lands in the default
-- partition, so a late partition never loses a call. The reaper alerts when coverage runs low.

SET LOCAL ROLE app_owner;

CREATE TABLE calls (
  id                 uuid NOT NULL,
  tenant_id          uuid NOT NULL REFERENCES tenants (id),
  location_id        uuid NOT NULL,
  customer_id        uuid,
  started_at         timestamptz NOT NULL,
  ended_at           timestamptz,
  status             text NOT NULL DEFAULT 'active'
                     CHECK (status IN ('active', 'completed', 'transferred', 'dropped')),
  worker_id          text,
  returning_call     boolean NOT NULL DEFAULT false,
  telephony_ended_at timestamptz,
  transfer_reason    text CHECK (transfer_reason ~ '^[a-z0-9_.]+$'),
  end_reason         text CHECK (end_reason ~ '^[a-z0-9_.]+$'),
  transcript         jsonb,
  -- Set when the Redis turn buffer was lost during the call.
  buffer_degraded    boolean NOT NULL DEFAULT false,
  created_at         timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (id, started_at),
  UNIQUE (tenant_id, id, started_at),
  FOREIGN KEY (tenant_id, location_id) REFERENCES locations (tenant_id, id),
  FOREIGN KEY (tenant_id, customer_id) REFERENCES customers (tenant_id, id)
) PARTITION BY RANGE (started_at);

CREATE INDEX calls_tenant_started ON calls (tenant_id, started_at);
CREATE INDEX calls_active ON calls (started_at) WHERE status = 'active';

ALTER TABLE calls ENABLE ROW LEVEL SECURITY;
ALTER TABLE calls FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON calls
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

DO $$
DECLARE
  month_start timestamptz := date_trunc('month', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC';
  partition_name text;
  lower_bound timestamptz;
  upper_bound timestamptz;
BEGIN
  -- One month back covers calls that started just before a month boundary.
  FOR offset_month IN -1..36 LOOP
    lower_bound := month_start + make_interval(months => offset_month);
    upper_bound := month_start + make_interval(months => offset_month + 1);
    partition_name := 'calls_' || to_char(lower_bound AT TIME ZONE 'UTC', 'YYYY_MM');
    EXECUTE format(
      'CREATE TABLE %I PARTITION OF calls FOR VALUES FROM (%L) TO (%L)',
      partition_name, lower_bound, upper_bound
    );
    EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', partition_name);
    EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', partition_name);
  END LOOP;
END
$$;

CREATE TABLE calls_default PARTITION OF calls DEFAULT;
ALTER TABLE calls_default ENABLE ROW LEVEL SECURITY;
ALTER TABLE calls_default FORCE ROW LEVEL SECURITY;

GRANT SELECT, INSERT ON calls TO app_api;
GRANT UPDATE (telephony_ended_at) ON calls TO app_api;
GRANT SELECT ON calls TO app_voice, app_jobs, app_reaper;
GRANT UPDATE (status, ended_at, transfer_reason, end_reason, transcript, buffer_degraded)
  ON calls TO app_voice, app_reaper;
