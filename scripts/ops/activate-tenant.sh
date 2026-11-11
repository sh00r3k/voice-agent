#!/usr/bin/env bash
# Put a tenant on a pack version, or roll it back, through the legal-gates check (WR-4).
#   scripts/ops/activate-tenant.sh activate --tenant <uuid> --pack <id> --version <v>
#   scripts/ops/activate-tenant.sh rollback --tenant <uuid> --pack <id>
# Exit codes are those of apps/admin/activate.py: 3 means open legal blockers.
set -euo pipefail

here="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
compose="${COMPOSE:-$here/compose.sh}"

[ $# -gt 0 ] || { echo "usage: $0 activate|rollback --tenant <uuid> --pack <id> [--version <v>]" >&2; exit 2; }
exec "$compose" --profile tools run --rm admin python -m apps.admin.activate "$@"
