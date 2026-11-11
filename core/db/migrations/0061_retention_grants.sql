-- The retention job erases personal data as the tenant it serves. Usage and audit rows stay.

SET LOCAL ROLE app_owner;

GRANT UPDATE (transcript, transfer_summary, customer_id) ON calls TO app_jobs;
GRANT DELETE ON customers, bookings, booking_requests, appointments_cache TO app_jobs;
