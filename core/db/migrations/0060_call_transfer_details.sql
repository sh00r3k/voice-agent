-- What the call handed to a person: the moment of the transfer (it ends billable bot time),
-- the operator's summary, and the facts the guardrail used, kept for post-call QA.

SET LOCAL ROLE app_owner;

ALTER TABLE calls
  ADD COLUMN transferred_at timestamptz,
  ADD COLUMN transfer_summary text CHECK (char_length(transfer_summary) <= 500),
  ADD COLUMN facts jsonb;

GRANT UPDATE (transferred_at, transfer_summary, facts) ON calls TO app_voice, app_reaper;
