-- ADR-0005 allows a callback only on the subscriber's own request. A request of kind
-- 'callback' is filed by the system after a failed transfer, so it is not a basis to call.

SET LOCAL ROLE app_owner;

CREATE OR REPLACE FUNCTION bind_campaign_contact() RETURNS trigger
  LANGUAGE plpgsql
  SET search_path = pg_catalog, public, pg_temp
  AS $$
DECLARE
  campaign_kind text;
  source_phone  text;
BEGIN
  SELECT c.kind INTO campaign_kind FROM campaigns c
  WHERE c.tenant_id = NEW.tenant_id AND c.id = NEW.campaign_id;

  IF campaign_kind IN ('confirmation', 'reminder') THEN
    SELECT a.contact_phone INTO source_phone FROM appointments_cache a
    WHERE a.tenant_id = NEW.tenant_id AND a.provider = NEW.appointment_provider
      AND a.external_id = NEW.appointment_external_id
      AND a.status = 'active' AND a.starts_at > now();
  ELSIF campaign_kind IN ('order_ready', 'callback') THEN
    SELECT cu.phone INTO source_phone
    FROM requests r
    JOIN calls ca ON ca.tenant_id = r.tenant_id AND ca.id = r.call_id
                 AND ca.started_at = r.call_started_at
    JOIN customers cu ON cu.tenant_id = ca.tenant_id AND cu.id = ca.customer_id
    WHERE r.tenant_id = NEW.tenant_id AND r.id = NEW.request_id AND r.status = 'open'
      AND r.kind IN ('intake', 'order');
  END IF;

  IF source_phone IS NULL THEN
    RAISE EXCEPTION 'contact has no valid source' USING ERRCODE = 'check_violation';
  END IF;
  NEW.phone := source_phone;
  RETURN NEW;
END
$$;
