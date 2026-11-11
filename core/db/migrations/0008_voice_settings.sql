-- Per-location call settings. The transfer target must differ from the forwarded number,
-- otherwise a handed-over call rings the bot again.

SET LOCAL ROLE app_owner;

CREATE TABLE voice_settings (
  location_id       uuid PRIMARY KEY,
  tenant_id         uuid NOT NULL REFERENCES tenants (id),
  forwarded_number  text NOT NULL CHECK (forwarded_number ~ '^\+[1-9][0-9]{6,14}$'),
  transfer_target   text NOT NULL CHECK (transfer_target ~ '^\+[1-9][0-9]{6,14}$'),
  forwarding_mode   text NOT NULL
                    CHECK (forwarding_mode IN ('busy', 'no_answer', 'after_hours', 'always')),
  greeting          text NOT NULL,
  disclosure        text NOT NULL,
  timezone          text NOT NULL DEFAULT 'Europe/Moscow',
  work_start        time NOT NULL DEFAULT '09:00',
  work_end          time NOT NULL DEFAULT '21:00',
  whisper_supported boolean NOT NULL DEFAULT false,
  updated_at        timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (tenant_id, location_id) REFERENCES locations (tenant_id, id),
  CONSTRAINT transfer_target_differs CHECK (transfer_target <> forwarded_number)
);

ALTER TABLE voice_settings ENABLE ROW LEVEL SECURITY;
ALTER TABLE voice_settings FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON voice_settings
  USING (tenant_id = current_tenant())
  WITH CHECK (tenant_id = current_tenant());

GRANT SELECT, INSERT, UPDATE ON voice_settings TO app_api;
GRANT SELECT ON voice_settings TO app_voice;
