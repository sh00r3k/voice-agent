#!/usr/bin/env bash
# Local voice stand on the GPU machine (ADR-0009). Development only, synthetic data only.
#   scripts/dev/stand.sh setup    # venvs for the product and model-gpu (idempotent)
#   scripts/dev/stand.sh up       # postgres+redis in docker, migrate, seed, start processes
#   scripts/dev/stand.sh down     # stop processes and containers (data volume kept)
#   scripts/dev/stand.sh status   # what runs, where it listens
# Everything listens on 127.0.0.1. Open the phone from another machine through ssh:
#   ssh -L 8090:127.0.0.1:8090 -L 8100:127.0.0.1:8100 <gpu-host>   then http://localhost:8090
set -euo pipefail

repo="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
home="${STAND_HOME:-$HOME/voice-stand}"
envfile="$home/stand.env"
logs="$home/logs"
run="$home/run"
app_venv="$home/app-venv"
model_venv="$home/venv"
pg_port=55433
redis_port=56379
mkdir -p "$logs" "$run"

secret() { python3 -c 'import secrets; print(secrets.token_urlsafe(32))'; }

ensure_env() {
  if [ ! -f "$envfile" ]; then
    umask 077
    cat >"$envfile" <<EOF
# Local stand secrets. Never commit. LLM_API_KEY is your OpenRouter key.
LLM_API_KEY=
LLM_MODEL=openai/gpt-4o-mini
MODEL_GPU_TOKEN=$(secret)
TELEPHONY_WEBHOOK_SECRET=$(secret)
MEDIA_TOKEN_SECRET=$(secret)
TTS_SPEAKER=xenia
EOF
    echo "created $envfile: put your OpenRouter key into LLM_API_KEY" >&2
  fi
  set -a
  # shellcheck disable=SC1090
  . "$envfile"
  set +a
  export APP_ENV=development PYTHONPATH="$repo"
  local pg="postgresql://%s@127.0.0.1:$pg_port/postgres"
  export DATABASE_URL_MIGRATE="$(printf "$pg" postgres)"
  export DATABASE_URL_API="$(printf "$pg" app_api)"
  export DATABASE_URL_VOICE="$(printf "$pg" app_voice)"
  export DATABASE_URL_JOBS="$(printf "$pg" app_jobs)"
  export DATABASE_URL_REAPER="$(printf "$pg" app_reaper)"
  export REDIS_URL="redis://127.0.0.1:$redis_port/0"
  export VOICE_PROVIDERS=local VOICE_WORKER_ID=127.0.0.1:8100 VOICE_BIND_HOST=127.0.0.1
  export API_BIND_HOST=127.0.0.1 API_PORT=8000 API_URL=http://127.0.0.1:8000
  export MEDIA_URL_TEMPLATE='ws://{worker}/media'
  export MODEL_GPU_URL=http://127.0.0.1:8300
  export BOOKING_ADAPTER_FACTORY=apps.devphone.demo:adapters
}

setup() {
  [ -x "$app_venv/bin/python" ] || python3 -m venv "$app_venv"
  "$app_venv/bin/pip" install --quiet --upgrade pip
  "$app_venv/bin/pip" install --quiet -e "$repo"
  "$repo/deploy/model-gpu/setup.sh" "$model_venv"
}

start() { # name, command...
  local name="$1"; shift
  if [ -f "$run/$name.pid" ] && kill -0 "$(cat "$run/$name.pid")" 2>/dev/null; then
    echo "$name already running"; return
  fi
  nohup "$@" >>"$logs/$name.log" 2>&1 &
  echo $! >"$run/$name.pid"
  echo "started $name (pid $!, log $logs/$name.log)"
}

wait_http() { # url, seconds
  for _ in $(seq 1 "$2"); do curl -fsS --max-time 3 "$1" >/dev/null 2>&1 && return 0; sleep 1; done
  echo "timeout waiting for $1" >&2; return 1
}

up() {
  ensure_env
  [ -n "${LLM_API_KEY:-}" ] || { echo "LLM_API_KEY is empty in $envfile" >&2; exit 2; }
  docker container inspect voice-stand-pg >/dev/null 2>&1 || docker run -d --name voice-stand-pg \
    -p "127.0.0.1:$pg_port:5432" -e POSTGRES_HOST_AUTH_METHOD=trust \
    -v voice-stand-pg:/var/lib/postgresql/data postgres:16-alpine >/dev/null
  docker container inspect voice-stand-redis >/dev/null 2>&1 || docker run -d \
    --name voice-stand-redis -p "127.0.0.1:$redis_port:6379" redis:7-alpine >/dev/null
  docker start voice-stand-pg voice-stand-redis >/dev/null
  for _ in $(seq 1 60); do docker exec voice-stand-pg pg_isready -U postgres -q && break; sleep 1; done

  local py="$app_venv/bin/python"
  "$py" -m apps.devphone.seed
  start model-gpu env MODEL_GPU_TOKEN="$MODEL_GPU_TOKEN" "$model_venv/bin/python" \
    "$repo/deploy/model-gpu/server.py"
  if [ -x "$home/xtts-venv/bin/python" ]; then
    # XTTS-v2 voices: CPML, non-commercial only; local stand only (ADR-0009).
    start xtts env MODEL_GPU_TOKEN="$MODEL_GPU_TOKEN" COQUI_TOS_AGREED=1 \
      "$home/xtts-venv/bin/python" "$repo/deploy/model-gpu/xtts_server.py"
  fi
  start api "$py" -m apps.api
  start voice "$py" -m apps.voice
  start reaper "$py" -m apps.voice.reaper
  start worker "$py" -m apps.worker
  start devphone "$py" -m apps.devphone.app
  wait_http http://127.0.0.1:8000/healthz 30
  echo "waiting for models to load (first start downloads them)…"
  for _ in $(seq 1 600); do
    curl -fsS --max-time 3 http://127.0.0.1:8300/healthz 2>/dev/null | grep -q '"ok"' && break; sleep 1
  done
  status
}

down() {
  for pidfile in "$run"/*.pid; do
    [ -f "$pidfile" ] || continue
    kill "$(cat "$pidfile")" 2>/dev/null || true
    rm -f "$pidfile"
  done
  docker stop voice-stand-pg voice-stand-redis >/dev/null 2>&1 || true
  echo "stopped"
}

status() {
  for pidfile in "$run"/*.pid; do
    [ -f "$pidfile" ] || continue
    local name; name="$(basename "$pidfile" .pid)"
    if kill -0 "$(cat "$pidfile")" 2>/dev/null; then echo "up    $name"; else echo "DOWN  $name (see $logs/$name.log)"; fi
  done
  curl -fsS --max-time 3 http://127.0.0.1:8300/healthz 2>/dev/null && echo
  echo "phone: http://127.0.0.1:8090  (media ws on 127.0.0.1:8100)"
}

case "${1:-}" in
  setup) setup ;;
  up) up ;;
  down) down ;;
  status) ensure_env >/dev/null; status ;;
  *) echo "usage: $0 setup|up|down|status" >&2; exit 2 ;;
esac
