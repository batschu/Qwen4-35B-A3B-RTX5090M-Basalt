#!/usr/bin/env bash
# A/B the three Basalt levers on olares-70e3 without leaving production broken.
# Arms run on :8089; basalt-qwen4.service is stopped for the sweep and restored after.
set -euo pipefail

BIN=/opt/basalt-qwen4-maxrio/bin/basalt
PY=/opt/basalt-qwen4/.venv/bin/python
PACK=/srv/models/basalt/Qwen4-35B-A3B-NVFP4.basalt
DFLASH2=/srv/models/hf/Qwen4-35B-A3B-Dflash2
PORT=8089
OUT_DIR=${OUT_DIR:-/tmp/basalt_levers_ab}
mkdir -p "$OUT_DIR"

COMMON=(
  serve "$PACK"
  --python "$PY"
  --alias qwen4-35b-a3b
  --host 127.0.0.1 --port "$PORT"
  --vision dynamic
  --max-context 1048576
  --max-running 8
  --resident-experts
  --pool-affinity auto
  --vram-reserve-mib 600
  --conversation-cache-mib 16384
  --answer-room 0
  --spec 8
  --dflash2 "$DFLASH2"
)

# name|extra args after COMMON (space-separated, use ;; for empty)
ARMS=(
  "baseline|--kv int8 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1"
  "down65|--kv int8 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1,a3b_down_stream_min=65"
  "down1m|--kv int8 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1,a3b_down_stream_min=1000000"
  "ple_ram|--kv int8 --ple-io ram --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1"
  "k8v4|--kv k8v4 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1"
  "nvfp4kv|--kv nvfp4 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1"
)

cleanup() {
  if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Stopping basalt-qwen4.service for A/B sweep..."
sudo systemctl stop basalt-qwen4.service
sleep 1

run_arm() {
  local name="$1"; shift
  local log="$OUT_DIR/${name}.srv.log"
  local bench="$OUT_DIR/${name}.bench.log"
  echo ""
  echo "============================================================"
  echo "ARM: $name"
  echo "ARGS: $*"
  echo "============================================================"
  cleanup
  "$BIN" "${COMMON[@]}" "$@" >"$log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 90); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "READY after ${i}s"
      break
    fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "SERVER DIED"; tail -n 50 "$log"; return 1
    fi
    sleep 1
  done
  LABEL="$name" PORT="$PORT" /opt/basalt-qwen4/.venv/bin/python - <<'PY' | tee "$bench"
import concurrent.futures, hashlib, json, os, subprocess, time, urllib.request
PORT = int(os.environ["PORT"]); LABEL = os.environ["LABEL"]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
PROMPTS = [
    ("German Prose", "Erkläre ausführlich die Architektur moderner Hybrid-Transformer mit Gated DeltaNet und Sparse Attention, warum sie bei 1M Kontext deutlich weniger KV-Cache brauchen und welche praktischen Vorteile das auf Consumer-GPUs hat. Schreibe ca. 350 Wörter."),
    ("Python Code", "Write a production-grade thread-safe Python LRU cache class with per-entry TTL expiration, hit/miss statistics, decorator support, and 6 concise pytest unit tests covering edge cases. Output clean code only."),
    ("Structured JSON", "Return a valid JSON array of 12 distinct local AI workstation hardware configurations with fields: id, name, gpu, vram_gb, ram_gb, tdp_w, best_models (array of 3 strings), notes. Output strictly JSON only, no markdown fences."),
]
MATH = "A local server has 24 GiB VRAM. Model weights use 18.4 GiB and overhead is 0.6 GiB. Each 1K tokens of INT8 KV cache takes 2.2 MiB. How many 1K-token chunks fit, and if a request uses 256K tokens, does it fit without swapping? Show exact arithmetic."

def gpu():
    o = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,power.draw,temperature.gpu","--format=csv,noheader,nounits"], text=True).strip().split(",")
    return int(o[0].strip()), float(o[1].strip()), int(o[2].strip())

def sync(payload, timeout=180):
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode())
    return obj, time.perf_counter()-t0

def stream(payload, timeout=180):
    payload = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    t0 = time.perf_counter(); ttft=None; content=[]; reasoning=[]; usage={}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line=line.decode("utf-8","replace").strip()
            if not line.startswith("data: "): continue
            body=line[6:]
            if body=="[DONE]": break
            obj=json.loads(body)
            if obj.get("usage"): usage=obj["usage"]
            ch=obj.get("choices") or []
            if ch:
                d=ch[0].get("delta") or {}
                c=d.get("content") or ""; r=d.get("reasoning_content") or d.get("reasoning") or ""
                if (c or r) and ttft is None: ttft=time.perf_counter()-t0
                if c: content.append(c)
                if r: reasoning.append(r)
    dt=time.perf_counter()-t0
    return {"ttft": ttft or dt, "gen_s": max(dt-(ttft or 0),1e-4), "content":"".join(content), "reasoning":"".join(reasoning), "usage":usage}

print(f"=== ARM {LABEL} ===", flush=True)
sync({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hi"}],"max_tokens":8,"temperature":0.0,"reasoning_effort":"none"})
v,p,t=gpu(); print(f"Warm: {v}MiB {p:.0f}W {t}C", flush=True)
speeds=[]
for pname,prompt in PROMPTS:
    mt=1600 if pname=="Structured JSON" else 700
    res=stream({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":prompt}],"max_tokens":mt,"temperature":0.0,"reasoning_effort":"none"})
    ct=res["usage"].get("completion_tokens",0); tps=ct/res["gen_s"] if ct else 0; speeds.append(tps)
    h=hashlib.sha256(res["content"].encode()).hexdigest()[:10]
    v,p,t=gpu()
    print(f"  {pname:16s} | ct={ct:4d} | decode={tps:6.1f} | hash={h} | {v}MiB {p:.0f}W {t}C", flush=True)
print(f"  >> GREEDY MEAN: {sum(speeds)/len(speeds):.1f}", flush=True)
for eff in ["none","low","high"]:
    res=stream({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":MATH}],"max_tokens":1200,"temperature":0.0,"reasoning_effort":eff})
    ct=res["usage"].get("completion_tokens",0); tps=ct/res["gen_s"] if ct else 0
    print(f"  effort={eff:5s} | decode={tps:6.1f} | r={len(res['reasoning']):4d} c={len(res['content']):4d}", flush=True)
c_prompt="Explain 8 practical Linux performance tuning tips for local AI inference servers in clear bullet points."
for n in [1,4,8]:
    ts=time.perf_counter()
    def one(i):
        return sync({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":f"[{i}] {c_prompt}"}],"max_tokens":256,"temperature":0.0,"reasoning_effort":"none"})
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results=list(ex.map(one, range(n)))
    wall=time.perf_counter()-ts
    tot=sum(r[0]["usage"]["completion_tokens"] for r in results)
    v,p,t=gpu()
    print(f"  n={n} | agg={tot/wall:6.1f} | per={tot/wall/n:5.1f} | {v}MiB {p:.0f}W {t}C", flush=True)
print(f"=== DONE {LABEL} ===", flush=True)
PY
  cleanup
}

for arm in "${ARMS[@]}"; do
  name="${arm%%|*}"
  args="${arm#*|}"
  # shellcheck disable=SC2086
  run_arm "$name" $args
done

echo "Restoring basalt-qwen4.service..."
sudo systemctl start basalt-qwen4.service
for i in $(seq 1 60); do
  if curl -fsS -H "Authorization: Bearer $(cat /etc/llama/api-key)" http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    echo "Production READY after ${i}s"; break
  fi
  sleep 1
done

echo "==== SUMMARY ===="
grep -E "ARM |GREEDY MEAN|n=8 |DONE " "$OUT_DIR"/*.bench.log || true
echo "Logs in $OUT_DIR"
