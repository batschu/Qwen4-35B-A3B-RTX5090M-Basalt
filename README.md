# Qwen4-35B-A3B on RTX 5090M (24 GB) — Basalt v0.7.2+ · Hybrid MXFP8L4 + GPTQ-NVFP4 · 159 tok/s @ 1M Context

Production recipe for running **`Qwen4-35B-A3B`** on a single **24 GB NVIDIA RTX 5090 Laptop GPU** (tested on an Olares One — applies directly to 24 GB Blackwell laptops & compact 5090M workstations) using upstream **[`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.2+`** (`a7c9476`, Dec 10, 2026) with **FP4 prompt prefill**, **`--ple-io ram`**, **Hadamard-rotated `--kv nvfp4`**, **Dynamic Vision**, and bundled **DFlash 2 + Dec-07 MTP** drafters.

- **Live Recipe Page:** https://batschu.com/recipes/qwen4-35b-a3b-rtx5090m/
- **Engine:** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.7.2+` (`a7c9476`, `sm_120` CUDA 13.1)
- **Two Verified Drop-In `v0.7.2` Packs (100% GPU-Resident in 24 GB VRAM):**
  1. **Daily-Driver / German & Intelligence Champion (Recommended):** [`sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt) — `Qwen4-35B-A3B-Unbound-v1.2-GPTQ-NVFP4-MXFP8L4-DFlash2-v072.basalt` (`33.43 GiB`) — **8-bit MXFP8 on layers `0, 1, 38, 39`** + 2,900-conv GPTQ-NVFP4 on `2–37` (`0.0311` KLD, **`1.000018` PPL**), integrated multilingual/German hygiene fix (`0/6` Hanzi leaks), `-64%` less `effort=low` think bloat.
  2. **Official Stock Alibaba Max-Speed Champion:** [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) — `Qwen4-35B-A3B-NVFP4.basalt` (`32.02 GiB`) — built directly from official BF16 `Qwen/Qwen4-35B-A3B` with GPTQ error-feedback scales + Dec-07 MTP + DFlash 2. Hits **583.7 tok/s** Python and **772.3 tok/s** across 8 parallel streams at just **135–141 W**.

*(Legacy v0.6.x pre-converted pack remains archived at [`batschu/Qwen4-35B-A3B-NVFP4-Basalt`](https://huggingface.co/batschu/Qwen4-35B-A3B-NVFP4-Basalt).)*

---

## Headline Measured Results (Single RTX 5090M · 24 GB · 135–141 W!)

| Metric | Previous (`Maxrio9 6bd4e414`) | **Basalt `v0.7.2+` + Unbound v1.2 `MXFP8L4`** | **Basalt `v0.7.2+` + Official `jesdga` NVFP4** |
| --- | ---: | ---: | ---: |
| **Python Code (`t=0.0` / `t=1.0`)** | 514.7 / 461.4 tok/s | **544.4 / 548.0 tok/s** (36 ms TTFT) | **583.7 / 511.5 tok/s** (31 ms TTFT) |
| **3-Prompt Mean (`t=0.0` / `t=1.0`)** | 353.7 / 327.6 tok/s | **357.3 / 348.8 tok/s** | **389.9 / 360.4 tok/s** |
| **4 Parallel Streams (`c=4`)** | 447.6 tok/s | **507.1 tok/s** (`126.8` / stream) | **591.0 tok/s** (`147.7` / stream, **+32%**) |
| **8 Parallel Streams (`c=8`)** | 563.1 tok/s | **682.9 tok/s** (`85.4` / stream, **+21%**) | **772.3 tok/s** (`96.5` / stream, **+37%**) |
| **63K / 257K / 515K Prefill (FP4)** | 8.2K / 7.5K / 6.4K tok/s | **13,466 / 12,274 / 10,805 tok/s** (**+64–68%**) | Same FP4 prompt kernels |
| **257K / 515K Live Decode** | 189 / 180 tok/s | **333.8 / 232.3 tok/s** (PASS) | — |
| **989K (~1M) Prefill + Decode (`--kv nvfp4`)** | 5,063 pp / 106.0 dec | **9,347 tok/s pp (106 s) · 159.4 tok/s dec** (**92.3% hit · PASS**) | — |
| **VRAM (10,240/10,240 Experts Resident)** | 21.37 GiB | **22.98 GiB** (4 layers in 8-bit MXFP8) | **21.63 GiB** |
| **Power Draw (Decode)** | 153–158 W | **136–141 W** (**-17 W**) | **135–141 W** (**-18 W**) |
| **German Everyday Audit (`effort=low`)** | — | **0/6 CJK leaks** (`int8`) · concise thinking · `Logik-DE` 330 tok | 0/6 ans (1 think CJK) · heavy think bloat (`Logik-DE` 763 tok) |
| **Dynamic Vision (DE) & Tool Calling** | 360 ms / 434 ms | **Tool 253 ms · 0 spurious · Vision DE 553 ms (PASS)** | Identical |

---

## Why `Basalt v0.7.2+` + `MXFP8L4` + `--kv nvfp4` is a Gamechanger on 24 GB

1. **Higher Intelligence Without Losing 24 GB Residency (`MXFP8L4`):**
   Keeping the 4 most quantization-sensitive MoE layers (`0, 1, 38, 39`) in **8-bit `MXFP8`** and calibrating layers `2–37` with 2,900-conversation GPTQ (`smoltalk` + `aya_dataset` non-English + code + tool calling) drops perplexity ratio to **`1.000018`** vs BF16 while still fitting all **10,240/10,240 routed experts** inside **22.98 GiB VRAM**.
2. **Real German Everyday Hygiene & Zero Think Bloat (`Unbound v1.2`):**
   In our 6-prompt German everyday audit (`Mietrecht § 556 BGB`, `Finanzamt` email, cooking recipe, fiber vs. DSL without anglicisms, German idioms, and a multi-step German logic puzzle at `effort=low`):
   - `Unbound v1.2 MXFP8L4` (`--kv int8`) produced **0/6 CJK/Hanzi leaks** (0 stray characters in answers AND thinking), solved the German logic puzzle cleanly in **330 tokens**, and finished the math `effort=low` prompt with **881 reasoning chars + 1,542 answer chars**.
   - Official `jesdga` stock weights had 1 stray CJK char in thinking and hit `effort=low` think bloat (burning **2,494 reasoning chars** and hitting the 1,200-token cap with 0 answer chars on math, and taking **763 tokens** — 2.3× more — on the exact same German logic puzzle).
3. **`--ple-io ram` + `IQ4_NL` PLE (`10.7 GiB`):**
   In `v0.7.2`, the 10M-row PLE n-gram table shrinks from `20.3 GiB` (`Q8_0`) to **`10.7 GiB` (`IQ4_NL`)**, fitting comfortably in DDR5 system RAM (`--ple-io ram`) with zero NVMe I/O stalls and dropping TTFT to **31–36 ms**!
4. **CRITICAL `xhigh` Quality Finding (`--kv int8` vs. `--kv nvfp4`):**
   Do **NOT** trade quality for speed! We ran a strict 5-task **`reasoning_effort="xhigh"`** (`max_tokens=6144`, `t=0.0`) quality & accuracy audit (modular arithmetic `7^2026 mod 100`, executable O(n log n) Python algorithm verified against 4 unit tests, a German 4×4 logic puzzle with a built-in contradiction trap, German tenancy law § 556 Abs. 3 BGB + objection letter, and a clean German technical writeup):

| Setup (`Basalt v0.7.2+`, `xhigh`, `max_tokens=6144`) | Score | Avg Decode | Total Wall | CJK Leaks (Ans / Think) | Verdict |
| --- | :---: | ---: | ---: | :---: | --- |
| **`Unbound v1.2 MXFP8L4` + `--kv int8`** | **5 / 5 PASS** | **337.2 tok/s** | 51.3 s | **0 / 0** | **Production Winner** — passed all 5 incl. contradiction trap & § 556 BGB |
| `Official jesdga v0.7.2` + `--kv int8` | 4 / 5 | 357.8 tok/s | 49.8 s | **2 / 0** | Think-bloat timeout on `Mietrecht_DE` (0 answer chars) + 2 stray Hanzi in German tech text |
| `Unbound v1.2 MXFP8L4` + `--kv nvfp4` | 3 / 5 | 362.6 tok/s | 51.5 s | 0 / 0 | **Failed 2/5 under `xhigh`:** 4-bit KV noise caused thinking loops (`20.9K–23.4K` think chars, 0 answer) |

   - **Production rule:** Always keep **`--kv int8`** as your default (full quality up to 512K at `232–334 tok/s`, **5/5 `xhigh` PASS**, **0 CJK leaks**). Only use `--kv nvfp4` opt-in for non-`xhigh` 512K–1M document scans (`9,347 tok/s` prefill, `159.4 tok/s` decode at 989K).

---

## Detailed Long-Context Prefill & Needle-in-a-Haystack (`Basalt v0.7.2+` + `Unbound v1.2 MXFP8L4`)

Unique synthetic log archives with a single `[VERIFIED_ARCHIVE]` passphrase at 50% depth (`0` reused prefix tokens, `--max-context 1048576`, `--ple-io ram`):

| Prompt Tokens | KV Format | TTFT (Wall) | Prefill (Engine / Wall) | Decode (Wall / Engine) | Expert Cache Hit | VRAM / RAM | Needle Result |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **63,357** (64K) | `int8` | **4.78 s** | **13,466 / 13,254 tok/s** | **253.4 / 213.5 tok/s** | **100.0%** (0% PCIe) | 23.3 / 39.5 GiB | **PASS** (`COPPER-FALCON-7491`) |
| **257,346** (256K) | `int8` | **21.14 s** | **12,274 / 12,174 tok/s** | **333.8 / 277.5 tok/s** | **97.8%** (0% PCIe) | 23.3 / 39.5 GiB | **PASS** (`OBSIDIAN-COMET-3824`) |
| **514,609** (512K) | `int8` | **48.19 s** | **10,805 / 10,679 tok/s** | **232.3 / 194.5 tok/s** | **90.4%** (0% PCIe) | 23.3 / 40.2 GiB | **PASS** (`GRANITE-VECTOR-9156`) |
| **989,443** (~1M) | `int8` | 194.02 s | 5,142 / 5,100 tok/s | 24.1 / 23.8 tok/s | 55.1% (KV pressure) | 23.3 / 49.2 GiB | **PASS** (`QUARTZ-HARBOR-6042`) |
| **989,472** (~1M) | **`nvfp4`** | **106.29 s** | **9,347 / 9,309 tok/s** | **159.4 / 143.2 tok/s** | **92.3%** (0% PCIe!) | **23.3 / 39.6 GiB** | **PASS** (`QUARTZ-HARBOR-6042`, 72 °C) |

---

## Setup Instructions

### 1. (Olares One only) Unlock 175 W GPU Power Mode
```bash
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service
```

### 2. Build Upstream `jesdga95/basalt` `v0.7.2+` (CUDA 13+ `sm_120`)
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-v072
cd /opt/basalt-v072
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r serve/requirements.txt

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=qwen4exp
cmake --build build --target basalt -j "$(nproc --ignore=2)"
```

### 3. Download a Self-Contained `v0.7.2` Pack (Bundled DFlash 2 + MTP + Vision — Zero Conversion!)

**Option A — Daily-Driver / German & Intelligence Champion (`Unbound v1.2 MXFP8L4`, `33.43 GiB`):**
```bash
curl -fL -C - -o /srv/models/basalt/Qwen4-35B-A3B-Unbound-v1.2-GPTQ-NVFP4-MXFP8L4-DFlash2-v072.basalt \
  "https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt/resolve/main/Qwen4-35B-A3B-Unbound-v1.2-GPTQ-NVFP4-MXFP8L4-DFlash2-v072.basalt"
echo "8bfbda2d1149b4e3cb1262d438a114b5adfea276d40dd062f1b5390d3f298df3  /srv/models/basalt/Qwen4-35B-A3B-Unbound-v1.2-GPTQ-NVFP4-MXFP8L4-DFlash2-v072.basalt" | sha256sum -c -
```

**Option B — Official Stock Alibaba Max-Speed Pack (`jesdga/Qwen4-35B-A3B-Basalt`, `32.02 GiB`, 584 tok/s Python / 772 tok/s 8-Stream):**
```bash
curl -fL -C - -o /srv/models/basalt/Qwen4-35B-A3B-NVFP4-v072.basalt \
  "https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/main/Qwen4-35B-A3B-NVFP4.basalt"
echo "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0  /srv/models/basalt/Qwen4-35B-A3B-NVFP4-v072.basalt" | sha256sum -c -
```

### 4. Generate API Key, Install Systemd Service & Smoke Test
```bash
sudo mkdir -p /etc/llama
openssl rand -hex 24 | sudo tee /etc/llama/api-key >/dev/null
sudo chown olares:olares /etc/llama/api-key && sudo chmod 600 /etc/llama/api-key

sudo cp configs/basalt-qwen4.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now basalt-qwen4.service

chmod +x scripts/smoke-test.sh
./scripts/smoke-test.sh
```

---

## Credits

- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- **Inference Engine & Official `v0.7.2` Pack:** Jesus Gulfo ([`jesdga95/basalt`](https://github.com/jesdga95/basalt), [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt))
- **Unbound v1.2 Weights (Multilingual Hygiene & Concise Thinking):** [`nokeepai/Qwen4-35B-A3B-Unbound`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) (Apache 2.0)
- **Calibrated GPTQ + Hybrid `MXFP8L4` `v0.7.2` Pack:** [`sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt`](https://huggingface.co/sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt)
- **DFlash 2 Block Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into Claude Code, Codex, or Hermes:

```text
Set up Qwen4-35B-A3B (Basalt v0.7.2+ + Unbound v1.2 GPTQ-NVFP4 + MXFP8L4 + bundled DFlash 2 + 1M NVFP4 KV + Dynamic Vision) on this 24 GB NVIDIA Blackwell machine (Olares One / RTX 5090M laptop / RTX 5090 running Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen4-35B-A3B-RTX5090M-Basalt

Steps:
1. If running on Olares One, install ioport and enable configs/olares-perfmode.service to unlock 175 W GPU TGP.
2. Clone https://github.com/jesdga95/basalt into /opt/basalt-v072, create its Python venv (.venv/bin/pip install -r serve/requirements.txt), and build bin/basalt with CUDA 13+ (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp).
3. Download the self-contained v0.7.2 pack (bundled DFlash 2 + MTP + Vision, no conversion needed):
   - Recommended (German/daily-driver & MXFP8L4): sandpies/Qwen4-35B-A3B-Unbound-Calib-NVFP4-Basalt -> Qwen4-35B-A3B-Unbound-v1.2-GPTQ-NVFP4-MXFP8L4-DFlash2-v072.basalt (33.43 GiB, verify SHA-256 8bfbda2d...)
   - Or official stock Alibaba max-speed: jesdga/Qwen4-35B-A3B-Basalt -> Qwen4-35B-A3B-NVFP4.basalt (32.02 GiB, verify SHA-256 09bc931b...)
4. Generate /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-qwen4.service to /etc/systemd/system/basalt-qwen4.service (keep --vision dynamic --max-context 1048576 --kv int8 --ple-io ram --max-running 8 --resident-experts --conversation-cache-mib 16384 --answer-room 0 --reasoning-effort xhigh; only use --kv nvfp4 opt-in for non-xhigh >512K scans), reload systemd, and start the service.
6. Run scripts/smoke-test.sh to confirm n_ctx=1048576, image modality, ~540+ tok/s Python decode, and clean reasoning_effort separation.
```
