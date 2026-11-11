#!/usr/bin/env bash
# Roll out one image after green CI, smoke it, roll back on a red smoke.
# Usage: CI_GREEN=1 deploy.sh <image>
set -euo pipefail

here="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
image="${1:?usage: deploy.sh <image>}"
state_dir="${DEPLOY_STATE_DIR:-/var/lib/voice-agent/deploy}"
compose="${COMPOSE:-$here/compose.sh}"
smoke="${SMOKE:-$here/smoke.sh}"
voice_rollout="${VOICE_ROLLOUT:-$root/deploy/voice/rollout.sh}"
services=(jobs-worker exporter)

if [[ "${CI_GREEN:-}" != 1 ]]; then
  echo "refusing to deploy: CI_GREEN=1 is set only by the CI deploy job" >&2
  exit 3
fi
if [[ ! -x "$voice_rollout" ]]; then
  echo "refusing to deploy: voice rollout not found at $voice_rollout" >&2
  exit 4
fi

mkdir -p "$state_dir"
previous="$(cat "$state_dir/current-image" 2>/dev/null || true)"

colour="$(cat "$state_dir/current-colour" 2>/dev/null || echo green)"
other() { if [[ "$1" == blue ]]; then echo green; else echo blue; fi; }

# $1 image, $2 voice colour to bring up; the other colour drains its calls.
roll_out() {
  IMAGE="$1" "$compose" up -d --no-deps "${services[@]}"
  VOICE_AGENT_IMAGE="$1" "$voice_rollout" "$2"
}

# Before the switch a failure leaves the running version untouched.
export IMAGE="$image"
"$compose" pull "${services[@]}"
"$compose" run --rm migrate

new_colour="$(other "$colour")"
if roll_out "$image" "$new_colour" && "$smoke"; then
  echo "$image" >"$state_dir/current-image"
  echo "$new_colour" >"$state_dir/current-colour"
  echo "deployed $image"
  exit 0
fi

echo "smoke or rollout failed for $image" >&2
if [[ -z "$previous" ]]; then
  echo "no previous image to roll back to" >&2
  exit 1
fi
if roll_out "$previous" "$colour" && "$smoke"; then
  echo "rolled back to $previous" >&2
else
  echo "rollback to $previous is red too, see deploy/runbook/incidents.md" >&2
fi
exit 1
