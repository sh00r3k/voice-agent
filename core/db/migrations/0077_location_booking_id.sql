-- The caches hold the booking provider's own location ids. This maps a branch to its id there,
-- so a call offers only its own branch's slots. NULL on a single-branch tenant means no filter.

SET LOCAL ROLE app_owner;

ALTER TABLE locations ADD COLUMN booking_location_id text;
