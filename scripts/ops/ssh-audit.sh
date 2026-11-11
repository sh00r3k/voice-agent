#!/usr/bin/env bash
# PAM session hook: one JSON line per SSH session open and close (DEBT-005, SR-5).
# Called by pam_exec, which supplies PAM_USER, PAM_RHOST, PAM_TTY, PAM_TYPE, PAM_SERVICE.
set -uo pipefail

log="${SSH_AUDIT_LOG:-/var/log/voice-agent/ssh-access.log}"

# PAM values can come from the client, so nothing outside this set reaches the journal.
clean() { LC_ALL=C tr -cd 'A-Za-z0-9._:/@-' <<<"$1" | cut -c1-128; }

case "${PAM_TYPE:-}" in
  open_session | close_session) ;;
  *) exit 0 ;;
esac

line="$(printf '{"ts":"%s","event":"%s","user":"%s","rhost":"%s","tty":"%s","service":"%s"}' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(clean "$PAM_TYPE")" "$(clean "${PAM_USER:-}")" \
  "$(clean "${PAM_RHOST:-}")" "$(clean "${PAM_TTY:-}")" "$(clean "${PAM_SERVICE:-}")")"

if ! printf '%s\n' "$line" >>"$log"; then
  # A lost line must stay visible, and a full disk must not lock the operator out.
  logger -t voice-agent-ssh-audit "write failed: $line" 2>/dev/null
fi
exit 0
