#!/usr/bin/env bash
# Run compose with the contour overlay chosen by APP_ENV from deploy/.env.
set -euo pipefail

root="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
env_file="${DEPLOY_ENV_FILE:-$root/deploy/.env}"
contour="${APP_ENV:-$(sed -n 's/^APP_ENV=\([a-z]*\).*/\1/p' "$env_file")}"

case "$contour" in
  stage | prod) ;;
  *) echo "APP_ENV must be stage or prod, got: ${contour:-empty}" >&2; exit 2 ;;
esac

exec ${COMPOSE_BIN:-podman compose} \
  --project-directory "$root/deploy" \
  --env-file "$env_file" \
  -f "$root/deploy/compose.yaml" \
  -f "$root/deploy/compose.$contour.yaml" \
  "$@"
