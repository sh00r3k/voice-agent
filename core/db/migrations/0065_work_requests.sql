-- Intakes and orders reach the console through `requests`, with a contact and a topic.
-- `reason` stays a machine code; the free text lives in `topic`.

SET LOCAL ROLE app_owner;

ALTER TABLE requests
  DROP CONSTRAINT requests_kind_check,
  ADD CONSTRAINT requests_kind_check CHECK (kind IN ('callback', 'intake', 'order')),
  ADD COLUMN contact_phone text CHECK (contact_phone ~ '^\+[1-9][0-9]{6,14}$'),
  ADD COLUMN contact_name text CHECK (char_length(contact_name) <= 200),
  ADD COLUMN topic text CHECK (char_length(topic) <= 1000),
  ADD COLUMN callback_promised text CHECK (char_length(callback_promised) <= 200),
  ADD COLUMN urgent boolean NOT NULL DEFAULT false,
  ADD COLUMN dedupe_key text,
  ADD CONSTRAINT requests_work_has_contact
    CHECK (kind = 'callback' OR (contact_phone IS NOT NULL AND topic IS NOT NULL));

-- A retried tool call (AR-5) returns the first row instead of a second request.
CREATE UNIQUE INDEX requests_dedupe ON requests (tenant_id, dedupe_key)
  WHERE dedupe_key IS NOT NULL;

GRANT UPDATE (dedupe_key) ON requests TO app_voice;
GRANT DELETE ON requests TO app_jobs;
