#!/usr/bin/env bash
# Post-deploy smoke. Every URL in SMOKE_URLS must answer 2xx within the timeout.
set -euo pipefail

urls="${SMOKE_URLS:-http://127.0.0.1:9108/metrics}"
attempts="${SMOKE_ATTEMPTS:-30}"

for url in $urls; do
  ok=0
  for _ in $(seq 1 "$attempts"); do
    if curl --fail --silent --show-error --max-time 3 --output /dev/null "$url"; then
      ok=1
      break
    fi
    sleep "${SMOKE_DELAY:-2}"
  done
  if [[ "$ok" != 1 ]]; then
    echo "smoke failed: $url" >&2
    exit 1
  fi
done
echo "smoke ok"
