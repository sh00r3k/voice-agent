#!/usr/bin/env bash
# Roll the voice workers: start the idle colour, wait until healthy, then stop the old one.
# The old worker withdraws from the registry on SIGTERM and finishes its calls (up to 1 h).
# Usage: rollout.sh <blue|green>   (the colour to bring up; the other is drained)
set -euo pipefail

new="${1:?usage: rollout.sh <blue|green>}"
case "$new" in
  blue) old=green ;;
  green) old=blue ;;
  *) echo "colour must be blue or green" >&2; exit 2 ;;
esac

CDPATH= cd -- "$(dirname "$0")"
# Same runtime as scripts/ops/compose.sh: one host, one compose.
compose=(${COMPOSE_BIN:-podman compose})

"${compose[@]}" up -d --no-deps "voice-$new"
for _ in $(seq 1 60); do
  status="$("${compose[@]}" ps --format '{{.Health}}' "voice-$new" 2>/dev/null || true)"
  if [ "$status" = "healthy" ]; then
    # Not `down`: stop runs the SIGTERM drain under stop_grace_period.
    "${compose[@]}" stop "voice-$old"
    exit 0
  fi
  sleep 2
done

echo "voice-$new did not become healthy; voice-$old keeps serving" >&2
exit 1
