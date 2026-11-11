-- Listing which tenants have integrations needs no tenant context, so a narrow function
-- exposes only tenant and provider. The sync jobs themselves are enqueued per tenant.

SET LOCAL ROLE app_owner;

CREATE FUNCTION integration_sync_targets()
  RETURNS TABLE (tenant_id uuid, provider text)
  LANGUAGE sql STABLE SECURITY DEFINER
  SET search_path = pg_catalog, public, pg_temp
  AS $$ SELECT c.tenant_id, c.provider FROM integration_credentials c ORDER BY 1, 2 $$;

REVOKE EXECUTE ON FUNCTION integration_sync_targets() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION integration_sync_targets() TO app_jobs;
