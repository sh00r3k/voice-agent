#!/usr/bin/env bash
# Install the SSH session journal on the production VM. Run as root. Safe to repeat.
set -euo pipefail

root="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
pam=/etc/pam.d/sshd
hook=/usr/local/sbin/voice-agent-ssh-audit
line="session optional pam_exec.so quiet $hook"
log=/var/log/voice-agent/ssh-access.log

install -m 0755 "$root/scripts/ops/ssh-audit.sh" "$hook"
install -m 0644 "$root/deploy/ssh/sshd-voice-agent.conf" /etc/ssh/sshd_config.d/50-voice-agent.conf
install -d -m 0700 "$(dirname "$log")"
touch "$log"
chmod 0600 "$log"
# Append-only: even root has to clear the attribute first, and that leaves a trace.
chattr +a "$log"

if ! grep -qF "$line" "$pam"; then
  cp -a "$pam" "$pam.bak-$(date +%F)"
  echo "$line" >>"$pam"
fi

sshd -t
systemctl reload sshd
echo "ssh audit installed: $log"
