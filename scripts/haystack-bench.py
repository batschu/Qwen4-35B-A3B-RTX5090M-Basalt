#!/usr/bin/env python3
"""Needle-in-a-haystack on the live basalt-qwen4 service.

Unique synthetic logs, one [VERIFIED_ARCHIVE] passphrase at 50% depth,
no shared prefix. Depths: 64K, 256K, 512K, ~980K, then a short reclaim.
"""
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
QUESTION = (
    "The logs contain exactly one [VERIFIED_ARCHIVE] passphrase. "
    "Reply with only that passphrase, nothing else."
)
TARGETS = [
    ("64K", 64_000, "MAPLE-ORBIT-4418"),
    ("256K", 262_144, "CEDAR-RIDGE-2207"),
    ("512K", 524_288, "BIRCH-LANTERN-8831"),
    ("~1M", 980_000, "ASPEN-VECTOR-1190"),
]


def api_key():
    with open("/etc/llama/api-key", encoding="utf-8") as f:
        return f.read().strip()


KEY = api_key()


def gpu_ram():
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().split(",")
    mem = subprocess.check_output(["awk", "/MemTotal|MemAvailable/ {print $2}", "/proc/meminfo"], text=True)
    total_kb, avail_kb = [int(x) for x in mem.split()]
    used_gib = (total_kb - avail_kb) / 1024 / 1024
    return int(gpu[0]), float(gpu[1]), int(gpu[2]), used_gib


def stamp():
    return subprocess.check_output(["date", "+%Y-%m-%d %H:%M:%S"], text=True).strip()


def journal_since(since):
    return subprocess.check_output(
        ["sudo", "journalctl", "-u", "basalt-qwen4.service", "--since", since, "--no-pager", "-o", "cat"],
        text=True,
        errors="replace",
    )


def archive(n_lines, needle, salt):
    mid = n_lines // 2
    lines = []
    for i in range(n_lines):
        if i == mid:
            lines.append(f"[VERIFIED_ARCHIVE] {needle}")
            continue
        digest = hashlib.sha1(f"{salt}-{i}".encode()).hexdigest()[:12]
        lines.append(
            f"[{salt}] ts={i:08d} host=n{i % 97:02d} svc=archive-worker level=INFO "
            f"sector={i * 17 % 100000:05d} crc={digest} status=ok"
        )
    return "\n".join(lines) + "\n\n" + QUESTION


def chat(content, timeout):
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 48,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("error"):
                raise RuntimeError(json.dumps(obj["error"])[:500])
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
            if piece and ttft is None:
                ttft = time.perf_counter() - t0
            if delta.get("content"):
                parts.append(delta["content"])
    wall = time.perf_counter() - t0
    return {
        "ttft": ttft if ttft is not None else wall,
        "wall": wall,
        "text": "".join(parts).strip(),
        "usage": usage,
    }


def parse_prefill(log):
    last = ""
    for line in log.splitlines():
        if "prefill " in line and "tokens in" in line:
            last = line
    if not last:
        return None
    # prefill N tokens in C chunks, MS ms (TPS tok/s); experts streamed S (D by DMA, host H ms), resident R, on the CPU U (share F)
    def grab(after, until):
        i = last.find(after)
        if i < 0:
            return None
        i += len(after)
        j = last.find(until, i)
        return last[i:j].strip()

    try:
        tokens = int(grab("prefill ", " tokens"))
        ms = float(grab("chunks, ", " ms"))
        streamed = int(grab("experts streamed ", " ("))
        resident = int(grab("resident ", ","))
        cpu = int(grab("on the CPU ", " ("))
    except (TypeError, ValueError):
        return {"raw": last}
    total = resident + streamed + cpu
    hit = 100.0 * resident / total if total else 0.0
    pcie = 100.0 * streamed / total if total else 0.0
    eng = 1000.0 * tokens / ms if ms else 0.0
    return {
        "raw": last.strip(),
        "tokens": tokens,
        "ms": ms,
        "eng_tps": eng,
        "streamed": streamed,
        "resident": resident,
        "cpu": cpu,
        "hit": hit,
        "pcie": pcie,
    }


def run_one(label, n_lines, needle, salt, timeout):
    since = stamp()
    text = archive(n_lines, needle, salt)
    print(f"--- {label} lines={n_lines} chars={len(text)} ---", flush=True)
    try:
        res = chat(text, timeout)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:800]
        print(f"  HTTP {e.code}: {body}", flush=True)
        return None
    log = journal_since(since)
    pref = parse_prefill(log)
    pt = res["usage"].get("prompt_tokens", 0)
    ct = res["usage"].get("completion_tokens", 0)
    gen = max(res["wall"] - res["ttft"], 1e-4)
    wall_prefill = pt / res["ttft"] if res["ttft"] else 0
    decode = ct / gen if ct else 0
    vram, power, temp, ram = gpu_ram()
    ok = needle in res["text"]
    eng = f"{pref['eng_tps']:.0f}" if pref and "eng_tps" in pref else "n/a"
    hit = f"{pref['hit']:.1f}% hit / {pref['pcie']:.1f}% streamed" if pref and "hit" in pref else "n/a"
    print(
        f"  pt={pt} ct={ct} TTFT={res['ttft']:.2f}s prefill_wall={wall_prefill:.0f} eng={eng} tok/s "
        f"decode={decode:.1f} tok/s {hit} | {vram}MiB {power:.0f}W {temp}C RAM={ram:.1f}GiB "
        f"| {'PASS' if ok else 'FAIL'} reply={res['text'][:120]!r}",
        flush=True,
    )
    if pref and "raw" in pref:
        print(f"  log: {pref['raw'][-300:]}", flush=True)
    return {"pt": pt, "ok": ok}


def main():
    print("=== HAYSTACK 96d5198d ===", flush=True)
    print("warmup", flush=True)
    chat("Reply with the single word ready.", 300)
    vram, power, temp, ram = gpu_ram()
    print(f"Loaded: {vram}MiB {power:.0f}W {temp}C RAM={ram:.1f}GiB", flush=True)

    a = run_one("cal500", 500, "CALIB-ALPHA-0001", "calA", 180)
    b = run_one("cal2000", 2000, "CALIB-BETA-0002", "calB", 180)
    if not a or not b or b["pt"] <= a["pt"]:
        print("calibration failed", flush=True)
        return 1
    per_line = (b["pt"] - a["pt"]) / 1500
    overhead = a["pt"] - 500 * per_line
    print(f"calibration: {per_line:.3f} tok/line overhead={overhead:.1f}", flush=True)

    for label, target, needle in TARGETS:
        n_lines = max(100, int(round((target - overhead) / per_line)))
        timeout = 180 if target < 100_000 else 300 if target < 300_000 else 480 if target < 600_000 else 900
        run_one(label, n_lines, needle, f"hs{target}", timeout)

    print("--- reclaim ---", flush=True)
    since = stamp()
    res = chat("Reply with exactly PINE-RECLAIM-7712 and nothing else.", 180)
    ct = res["usage"].get("completion_tokens", 0)
    pt = res["usage"].get("prompt_tokens", 0)
    gen = max(res["wall"] - res["ttft"], 1e-4)
    vram, power, temp, ram = gpu_ram()
    ok = "PINE-RECLAIM-7712" in res["text"]
    print(
        f"  pt={pt} ct={ct} TTFT={res['ttft']:.2f}s decode={ct / gen:.1f} tok/s "
        f"| {vram}MiB {power:.0f}W {temp}C RAM={ram:.1f}GiB | {'PASS' if ok else 'FAIL'} reply={res['text'][:80]!r}",
        flush=True,
    )
    tail = journal_since(since)
    pref = parse_prefill(tail)
    if pref and "raw" in pref:
        print(f"  log: {pref['raw'][-300:]}", flush=True)
    print("=== HAYSTACK DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FATAL {type(exc).__name__}: {exc}", flush=True)
        sys.exit(1)
