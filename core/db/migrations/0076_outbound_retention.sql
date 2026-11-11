-- The retention job erases webhook bodies and the numbers kept by outbound dialing. The
-- consents journal is not a target: it is the proof of the right to call.

SET LOCAL ROLE app_owner;

GRANT UPDATE (payload) ON webhook_inbox TO app_jobs;
GRANT DELETE ON dial_attempts, campaign_contacts TO app_jobs;
