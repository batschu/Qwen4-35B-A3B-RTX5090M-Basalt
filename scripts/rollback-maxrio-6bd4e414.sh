#!/usr/bin/env bash
# Restore Maxrio9/basalt Wave-8 (6bd4e414) from the on-box rollback snapshot.
set -euo pipefail

ROLLBACK=/opt/basalt-qwen4-maxrio-rollback-6bd4e414
ROOT=/opt/basalt-qwen4-maxrio

[[ -x "$ROLLBACK/basalt" ]] || { echo "missing $ROLLBACK/basalt" >&2; exit 1; }
[[ -f "$ROLLBACK/basalt-qwen4.service" ]] || { echo "missing unit backup" >&2; exit 1; }

echo "Restoring binary + unit from $ROLLBACK"
sudo cp -a "$ROLLBACK/basalt" "$ROOT/bin/basalt"
sudo cp -a "$ROLLBACK/basalt-qwen4.service" /etc/systemd/system/basalt-qwen4.service
sudo systemctl daemon-reload
sudo systemctl restart basalt-qwen4.service

API_KEY=$(cat /etc/llama/api-key)
for i in $(seq 1 60); do
  if curl -fsS -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    echo "Rolled back to 6bd4e414 — READY after ${i}s"
    exit 0
  fi
  sleep 1
done
echo "Rollback service failed to become ready" >&2
exit 1
