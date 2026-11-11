-- Assigning branches to a console user during onboarding.

SET LOCAL ROLE app_owner;

GRANT INSERT, DELETE ON user_locations TO app_api;
