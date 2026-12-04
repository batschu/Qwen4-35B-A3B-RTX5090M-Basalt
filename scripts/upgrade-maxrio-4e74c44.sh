#!/usr/bin/env bash
# Upgrade Maxrio9/basalt qwen4-nvfp4 on olares-70e3 with rollback artifacts.
# Assumes a BEFORE benchmark has already been captured.
set -euo pipefail

export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

ROOT=/opt/basalt-qwen4-maxrio
STOCK=/opt/basalt-qwen4
TARGET_REF="${TARGET_REF:-origin/qwen4-nvfp4}"
ROLLBACK_DIR=/opt/basalt-qwen4-maxrio-rollback-6bd4e414

echo "=== [0/4] Snapshot rollback artifacts for 6bd4e414 ==="
sudo mkdir -p "$ROLLBACK_DIR"
if [[ ! -f "$ROLLBACK_DIR/basalt" ]]; then
  sudo cp -a "$ROOT/bin/basalt" "$ROLLBACK_DIR/basalt"
fi
sudo cp -a /etc/systemd/system/basalt-qwen4.service "$ROLLBACK_DIR/basalt-qwen4.service"
git -C "$ROOT" rev-parse HEAD | sudo tee "$ROLLBACK_DIR/COMMIT" >/dev/null
git -C "$STOCK" diff -- serve/config.py serve/server.py | sudo tee "$ROLLBACK_DIR/before-load.patch" >/dev/null
ls -lh "$ROLLBACK_DIR"

echo "=== [1/4] Fetch + hard reset to ${TARGET_REF} ==="
cd "$ROOT"
# Preserve local before-load edits by resetting clean, then re-applying from stock.
git checkout -- serve/config.py serve/server.py 2>/dev/null || true
git fetch --depth 40 origin qwen4-nvfp4
git reset --hard "$TARGET_REF"
git log -5 --oneline
NEW_SHA=$(git rev-parse --short HEAD)

echo "=== [2/4] Re-apply Olares --before-load patch ==="
git -C "$STOCK" diff -- serve/config.py serve/server.py | git apply

echo "=== [3/4] Incremental Ninja build ==="
cmake --build build --target basalt -j "$(nproc --ignore=2)"
ls -lh "$ROOT/bin/basalt"

echo "=== [4/4] Point service at ${NEW_SHA} and restart ==="
sudo sed -i "s/Maxrio9 [^:)]*/Maxrio9 ${NEW_SHA}/" /etc/systemd/system/basalt-qwen4.service
sudo systemctl daemon-reload
sudo systemctl restart basalt-qwen4.service

API_KEY=$(cat /etc/llama/api-key)
for i in $(seq 1 90); do
  if curl -fsS -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    echo "Service READY after ${i}s on ${NEW_SHA}"
    exit 0
  fi
  sleep 1
done
echo "Service failed to become ready" >&2
sudo systemctl status basalt-qwen4.service --no-pager | head -40 >&2
exit 1
