#!/usr/bin/env bash
# Start the disposable local Postgres used by integration tests. Synthetic data only.
# Bound to loopback with trust auth, so there is no password to manage.
set -euo pipefail

name=voice-agent-test-pg
port=55432
image=docker.io/library/postgres:16-alpine

if podman container exists "$name"; then
  podman start "$name" >/dev/null
else
  podman run -d --name "$name" \
    -p "127.0.0.1:${port}:5432" \
    -e POSTGRES_HOST_AUTH_METHOD=trust \
    "$image" >/dev/null
fi

for _ in $(seq 1 60); do
  if podman exec "$name" pg_isready -U postgres -q; then
    echo "postgresql://postgres@127.0.0.1:${port}/postgres"
    exit 0
  fi
  sleep 0.5
done

echo "postgres did not become ready" >&2
exit 1
