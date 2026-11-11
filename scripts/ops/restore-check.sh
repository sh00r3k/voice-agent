#!/usr/bin/env bash
# Restore the newest backup into a throwaway database and check it. The outcome is a metric,
# so a failure raises the RestoreCheckFailed alert. Run on a server that has the app_* roles.
set -uo pipefail

: "${RESTORE_ADMIN_URL:?set RESTORE_ADMIN_URL}"
: "${BACKUP_DIR:?set BACKUP_DIR}"
: "${OPS_TEXTFILE_DIR:?set OPS_TEXTFILE_DIR}"
pg_restore="${PG_RESTORE:-pg_restore}"
psql="${PSQL:-psql}"
min_migrations="${RESTORE_MIN_MIGRATIONS:-1}"
database="restore_check_$(date -u +%Y%m%d%H%M%S)_$$"
decrypted=""

report() {
  mkdir -p "$OPS_TEXTFILE_DIR"
  {
    echo "ops_restore_check_ok $1"
    echo "ops_restore_check_last_run_timestamp_seconds $(date +%s)"
  } >"$OPS_TEXTFILE_DIR/restore.prom.tmp"
  mv "$OPS_TEXTFILE_DIR/restore.prom.tmp" "$OPS_TEXTFILE_DIR/restore.prom"
}

admin() { $psql "$RESTORE_ADMIN_URL" -v ON_ERROR_STOP=1 -qAt -c "$1"; }

fail() {
  echo "restore check failed: $1" >&2
  report 0
  exit 1
}

cleanup() {
  admin "DROP DATABASE IF EXISTS $database WITH (FORCE)" >/dev/null 2>&1
  [[ -n "$decrypted" ]] && rm -f "$decrypted"
}
trap cleanup EXIT

latest="$(find "$BACKUP_DIR" -maxdepth 1 -name 'voice-agent-*.dump*' ! -name '*.partial' \
  -printf '%f\n' | sort -r | head -n 1)"
[[ -n "$latest" ]] || fail "no backup found"
dump="$BACKUP_DIR/$latest"

if [[ "$dump" == *.gpg ]]; then
  decrypted="$BACKUP_DIR/.restore-check-$$.dump"
  gpg --batch --yes --quiet --decrypt --output "$decrypted" "$dump" || fail "cannot decrypt"
  dump="$decrypted"
fi

admin "CREATE DATABASE $database" >/dev/null || fail "cannot create database"
target_url="$(python3 -c '
import sys
from urllib.parse import urlsplit, urlunsplit
parts = urlsplit(sys.argv[1])
print(urlunsplit(parts._replace(path="/" + sys.argv[2])))
' "$RESTORE_ADMIN_URL" "$database")"

$pg_restore --exit-on-error --no-owner --dbname="$target_url" <"$dump" \
  || fail "pg_restore failed"

count="$($psql "$target_url" -v ON_ERROR_STOP=1 -qAt -c 'SELECT count(*) FROM schema_migrations')" \
  || fail "schema_migrations is unreadable"
[[ "$count" -ge "$min_migrations" ]] || fail "only $count migrations restored"

report 1
echo "restore check ok: $latest, $count migrations"
