#!/usr/bin/env bash
# Daily Postgres backup. Prod dumps are always encrypted: they hold personal data.
# Pass the password via PGPASSWORD, never inside BACKUP_DATABASE_URL (it is visible in ps).
set -euo pipefail

: "${BACKUP_DATABASE_URL:?set BACKUP_DATABASE_URL}"
: "${BACKUP_DIR:?set BACKUP_DIR}"
: "${OPS_TEXTFILE_DIR:?set OPS_TEXTFILE_DIR}"
pg_dump="${PG_DUMP:-pg_dump}"
keep="${BACKUP_KEEP:-14}"
recipient="${BACKUP_GPG_RECIPIENT:-}"

if [[ "${APP_ENV:-}" == prod && -z "$recipient" ]]; then
  echo "BACKUP_GPG_RECIPIENT is required in prod" >&2
  exit 2
fi

mkdir -p "$BACKUP_DIR" "$OPS_TEXTFILE_DIR"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
target="$BACKUP_DIR/voice-agent-$stamp.dump"
partial="$target.partial"
trap 'rm -f "$partial"' EXIT

if [[ -n "$recipient" ]]; then
  target="$target.gpg"
  $pg_dump --format=custom --dbname="$BACKUP_DATABASE_URL" \
    | gpg --batch --yes --trust-model always --encrypt --recipient "$recipient" --output "$partial"
else
  $pg_dump --format=custom --dbname="$BACKUP_DATABASE_URL" --file=- >"$partial"
fi
[[ -s "$partial" ]] || { echo "backup is empty" >&2; exit 1; }
mv "$partial" "$target"

if [[ -n "${BACKUP_UPLOAD_CMD:-}" ]]; then
  # The destination must be storage in Russia (SR-2).
  $BACKUP_UPLOAD_CMD "$target"
fi

# Newest first; everything past the retained count goes.
find "$BACKUP_DIR" -maxdepth 1 -name 'voice-agent-*.dump*' -printf '%f\n' | sort -r \
  | tail -n "+$((keep + 1))" | while read -r old; do rm -f "$BACKUP_DIR/$old"; done

metric="$OPS_TEXTFILE_DIR/backup.prom"
echo "ops_backup_last_success_timestamp_seconds $(date +%s)" >"$metric.tmp"
mv "$metric.tmp" "$metric"
echo "backup ok: $(basename "$target")"
