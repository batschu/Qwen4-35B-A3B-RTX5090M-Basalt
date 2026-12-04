#!/usr/bin/env bash
set -euo pipefail

HOST="${HOST:-http://127.0.0.1:8080}"
API_KEY_FILE="${API_KEY_FILE:-/etc/llama/api-key}"
API_KEY="${API_KEY:-$(cat "$API_KEY_FILE")}"

echo "==> 1. Checking /v1/models (expect n_ctx=1048576 and image modality)"
curl -fsS -H "Authorization: Bearer $API_KEY" "$HOST/v1/models" | python3 -m json.tool

echo ""
echo "==> 2. Checking Python decode throughput (reasoning_effort=none, t=0.0)"
python3 - "$HOST" "$API_KEY" <<'PY'
import json, sys, time, urllib.request

host, key = sys.argv[1], sys.argv[2]
payload = {
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a concise thread-safe Python LRU cache class with TTL support and 4 unit tests. Code only."}],
    "max_tokens": 500,
    "temperature": 0.0,
    "reasoning_effort": "none",
}
req = urllib.request.Request(
    f"{host}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
)
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=120) as resp:
    data = json.loads(resp.read().decode())
dt = time.perf_counter() - t0
u = data["usage"]
ct = u["completion_tokens"]
print(f"prompt_tokens={u['prompt_tokens']} completion_tokens={ct} wall={dt:.2f}s ({ct/dt:.1f} tok/s)")

print("\n==> 3. Checking reasoning_effort=low separation")
payload2 = {
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "A server has 24 GiB VRAM and weights take 18.4 GiB. How many GiB remain? Reply briefly."}],
    "max_tokens": 300,
    "temperature": 0.0,
    "reasoning_effort": "low",
}
req2 = urllib.request.Request(
    f"{host}/v1/chat/completions",
    data=json.dumps(payload2).encode(),
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
)
with urllib.request.urlopen(req2, timeout=120) as resp:
    d2 = json.loads(resp.read().decode())
m2 = d2["choices"][0]["message"]
r = m2.get("reasoning_content") or m2.get("reasoning") or ""
print(f"reasoning_chars={len(r)} content_preview={m2.get('content','')[:100]!r}")
PY
