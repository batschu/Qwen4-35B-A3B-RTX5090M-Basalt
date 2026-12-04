#!/usr/bin/env bash
# Live decode benchmark against the production basalt-qwen4 service (:8080).
# Same prompts/flags as the Wave-8 (6bd4e414) A/B harness.
set -euo pipefail

API_KEY="${API_KEY:-$(cat /etc/llama/api-key)}"
LABEL="${1:-live}"
OUT="${2:-/tmp/bench_${LABEL}.log}"

/opt/basalt-qwen4/.venv/bin/python - "$API_KEY" "$LABEL" <<'PYEOF' 2>&1 | tee "$OUT"
import concurrent.futures, hashlib, json, subprocess, sys, time, urllib.request

API_KEY, LABEL = sys.argv[1], sys.argv[2]
URL = "http://127.0.0.1:8080/v1/chat/completions"

PROMPTS = [
    ("German Prose", "Erkläre ausführlich die Architektur moderner Hybrid-Transformer mit Gated DeltaNet und Sparse Attention, warum sie bei 1M Kontext deutlich weniger KV-Cache brauchen und welche praktischen Vorteile das auf Consumer-GPUs hat. Schreibe ca. 350 Wörter."),
    ("Python Code", "Write a production-grade thread-safe Python LRU cache class with per-entry TTL expiration, hit/miss statistics, decorator support, and 6 concise pytest unit tests covering edge cases. Output clean code only."),
    ("Structured JSON", "Return a valid JSON array of 12 distinct local AI workstation hardware configurations with fields: id, name, gpu, vram_gb, ram_gb, tdp_w, best_models (array of 3 strings), notes. Output strictly JSON only, no markdown fences."),
]
MATH_PROMPT = "A local server has 24 GiB VRAM. Model weights use 18.4 GiB and overhead is 0.6 GiB. Each 1K tokens of INT8 KV cache takes 2.2 MiB. How many 1K-token chunks fit, and if a request uses 256K tokens, does it fit without swapping? Show exact arithmetic."

def gpu_stats():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    return int(out[0].strip()), float(out[1].strip()), int(out[2].strip())

def chat_sync(payload, timeout=180):
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode())
    return obj, time.perf_counter() - t0

def chat_stream(payload, timeout=180):
    payload = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content, reasoning = [], []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for line in resp:
            line = line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    dt = time.perf_counter() - t0
    return {
        "ttft": ttft or dt,
        "total_s": dt,
        "gen_s": max(dt - (ttft or 0), 1e-4),
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage,
    }

print(f"=== BENCH LABEL: {LABEL} ===", flush=True)
chat_sync({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0.0, "reasoning_effort": "none"})
v0, p0, t0 = gpu_stats()
print(f"Loaded & Warm: VRAM={v0}MiB {p0:.0f}W {t0}C", flush=True)

for mode_label, extra in [
    ("Greedy (t=0.0)", {"temperature": 0.0, "reasoning_effort": "none"}),
    ("Default (t=1.0)", {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "reasoning_effort": "none"}),
]:
    speeds = []
    print(f"--- {mode_label} ---", flush=True)
    for pname, prompt in PROMPTS:
        mt = 1600 if pname == "Structured JSON" and extra["temperature"] == 0.0 else 700
        res = chat_stream({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": mt, **extra})
        ct = res["usage"].get("completion_tokens", 0)
        tps = ct / res["gen_s"] if ct else 0
        speeds.append(tps)
        h = hashlib.sha256(res["content"].encode()).hexdigest()[:10]
        v, p, t = gpu_stats()
        print(f"  {pname:16s} | ct={ct:4d} | TTFT={res['ttft']*1000:4.0f}ms | decode={tps:6.1f} tok/s | hash={h} | {v}MiB {p:.0f}W {t}C", flush=True)
    print(f"  >> MEAN ({mode_label}): {sum(speeds)/len(speeds):.1f} tok/s", flush=True)

print("--- Reasoning Effort (t=0.0) ---", flush=True)
for eff in ["none", "low", "high"]:
    res = chat_stream({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": MATH_PROMPT}], "max_tokens": 1200, "temperature": 0.0, "reasoning_effort": eff})
    ct = res["usage"].get("completion_tokens", 0)
    tps = ct / res["gen_s"] if ct else 0
    print(f"  effort={eff:5s} | ct={ct:4d} | decode={tps:6.1f} tok/s | r_chars={len(res['reasoning']):4d} | c_chars={len(res['content']):4d}", flush=True)

print("--- Concurrency (256 tok greedy) ---", flush=True)
c_prompt = "Explain 8 practical Linux performance tuning tips for local AI inference servers in clear bullet points."
for n in [1, 4, 8]:
    ts = time.perf_counter()

    def one(idx):
        return chat_sync({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": f"[{idx}] {c_prompt}"}], "max_tokens": 256, "temperature": 0.0, "reasoning_effort": "none"})

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(one, range(n)))
    wall = time.perf_counter() - ts
    tot_ct = sum(r[0]["usage"]["completion_tokens"] for r in results)
    agg = tot_ct / wall
    v, p, t = gpu_stats()
    print(f"  n={n} | wall={wall:.2f}s | agg={agg:6.1f} tok/s | per={agg/n:5.1f} tok/s | {v}MiB {p:.0f}W {t}C", flush=True)

print(f"=== DONE: {LABEL} ===", flush=True)
PYEOF
