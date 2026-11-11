-- Pack activation leaves the internet-facing role (WR-4, spec production-operations).
-- Which pack version a tenant runs decides whether real calls are taken, so only app_admin,
-- the role of the activation tool (apps/admin), may write it. That tool checks the legal-gates
-- registry first. app_api keeps the settings column the console edits.

DO $$
BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_admin') THEN
    CREATE ROLE app_admin LOGIN NOBYPASSRLS;
  END IF;
END
$$;

SET LOCAL ROLE app_owner;

REVOKE INSERT ON tenant_pack_config FROM app_api;
REVOKE UPDATE (active_version, previous_version) ON tenant_pack_config FROM app_api;

GRANT SELECT ON tenants, pack_versions, tenant_pack_config TO app_admin;
GRANT INSERT (tenant_id, pack_id, active_version, previous_version)
  ON tenant_pack_config TO app_admin;
GRANT UPDATE (active_version, previous_version, updated_at) ON tenant_pack_config TO app_admin;
