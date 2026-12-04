# Qwen4-35B-A3B on RTX 5090M (24 GB) — Basalt NVFP4 + DFlash 2 + Full 1M Context

Production recipe for running **`Qwen4-35B-A3B`** (NVFP4 + graphed **DFlash 2** block drafter + Dynamic Vision + 1,048,576-token Elastic INT8 KV) **100% GPU-resident** on a **24 GB NVIDIA RTX 5090 Laptop GPU** (tested on an Olares One — applies directly to 24 GB Blackwell laptops & compact 5090M workstations).

- **Live Recipe Page:** https://batschu.com/recipes/qwen4-35b-a3b-rtx5090m/
- **Pre-Converted `.basalt` Pack (Hugging Face):** [`batschu/Qwen4-35B-A3B-NVFP4-Basalt`](https://huggingface.co/batschu/Qwen4-35B-A3B-NVFP4-Basalt) (`42.26 GiB`, ready to run — no conversion needed)
- **DFlash 2 Block Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`)
- **Engine:** [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) branch `qwen4-nvfp4` (`4e74c44`, includes Wave-8 `6bd4e414` plus upstream DFlash 2 `commit_window` batching from [`jesdga95/basalt#1303`](https://github.com/jesdga95/basalt/pull/1303) / `9de6226`, A3B expert-width fixes, and QSA prompt-attention tiles)

---

## Headline Measured Results (Single RTX 5090M · 24 GB · 148–158 W)

| Metric | Stock Basalt (MTP) | `Maxrio9` `4e74c44` + DFlash 2 (`t=8`) | Delta |
| --- | ---: | ---: | ---: |
| **Peak Code Decode (`t=0.0`)** | 340.8 tok/s | **512–515 tok/s** (158 W) | **+50–51%** |
| **3-Prompt Mean Decode (Greedy `t=0.0`)** | 291.5 tok/s | **354 tok/s** | **+21%** |
| **3-Prompt Mean Decode (Default `t=1.0`)** | 304.3 tok/s | **325–333 tok/s** | **+7–9%** |
| **Reasoning (`none` / `low` / `high`)** | 335 / 329 / 321 tok/s | **511 / 439 / 479 tok/s** | **+33–52%** |
| **4 / 8 Parallel Streams (`c=4` / `c=8`)** | 395.3 / 557.3 tok/s | **446 / 569 tok/s** (`112 / 71` per stream) | **+13% / +2%** |
| **63K Needle-in-a-Haystack** | 243.5 tok/s (`8,169` pp) | **281.7 tok/s** (`8,192` pp · PASS) | **+15.7%** |
| **257K Needle-in-a-Haystack** | 164.5 tok/s (`99.8%` hit) | **189.0 tok/s** (**`100.0%` hit** · PASS) | **+14.9%** |
| **515K Needle-in-a-Haystack** | 144.4 tok/s (`97.8%` hit) | **180.1 tok/s** (`98.6%` hit · PASS) | **+24.7%** |
| **989K (~1M) Needle-in-a-Haystack** | 89.0 tok/s (`5,057` pp) | **106.0 tok/s** (`5,063` pp · PASS · 68 °C) | **+19.1%** |
| **Post-1M Reclaim Speed** | 346.0 tok/s | **487.7 tok/s** (`dl=5.0`, `5.1 s` offload) | **+40.9%** |
| **VRAM (10,240/10,240 Experts Resident)** | 22.15 GiB | **21.37 GiB** | **-778 MiB** |
| **Bit-Exact Greedy Parity (SHA-256)** | Reference | **100% Identical** (`bb3f32d650`, `56189b7c76`, `caff6644ae`) | **0 drift** |
| **Dynamic Vision & Tool Calling** | 355 ms / 0 spurious | **360 ms / 0 spurious** (PASS) | Identical |

> **Why `df2_max_t=8` beats `df2_max_t=40` on 24 GB / 175 W laptops:** We also tested `df2_max_t=40` (the 32 GB RTX 5090 desktop setting). Single-stream speed was identical (`346.7` vs `346.8 tok/s`), but at 8 concurrent streams `df2_max_t=40` hit the 171 W laptop power cap and dropped to `521.8 tok/s`, whereas `df2_max_t=8` hit **`570.8 tok/s`** at 157 W and used less VRAM.

### 2026-12-04 live A/B on olares-70e3 (`6bd4e414` → `4e74c44`)

Same prompts, same service flags, same machine. Greedy SHA-256 hashes stayed bit-exact (`bb3f32d650`, `56189b7c76`, `caff6644ae`). Solo decode stayed within noise; 8-stream aggregate picked up the DFlash 2 batch-window work:

| Workload | `6bd4e414` (before) | `4e74c44` (after) | Delta |
| --- | ---: | ---: | ---: |
| Greedy 3-prompt mean | 354.4 tok/s | 354.1 tok/s | −0.3 |
| Python greedy | 513.1 tok/s | 512.0 tok/s | −1.1 |
| Concurrency `c=8` | 558.3 tok/s | **569.4 tok/s** | **+11.1 (+2.0%)** |
| VRAM warm | 21.37 GiB | 21.37 GiB | 0 |

Rollback artifacts on the box: `/opt/basalt-qwen4-maxrio-rollback-6bd4e414/` (binary + unit + `--before-load` patch). Recipe helpers: `scripts/bench-live-decode.sh`, `scripts/upgrade-maxrio-4e74c44.sh`, `patches/before-load.patch`.

### 2026-12-04 Basalt levers A/B (same `4e74c44` binary, production flags)

| Arm | Greedy mean | Python greedy | `c=8` agg | Bit-exact vs baseline | Verdict |
| --- | ---: | ---: | ---: | :---: | --- |
| baseline (`--kv int8`) | 353.3 | 510.0 | 559.6 | yes | control |
| `a3b_down_stream_min=65` | 353.8 | 510.9 | 566.1 | yes | noise |
| `a3b_down_stream_min=1000000` | 352.3 | 508.9 | 567.3 | yes | noise |
| **`--ple-io ram`** | **363.0** | **522.8** | **571.5** | **yes** | **SHIP** (+2.7% mean) |
| `--kv k8v4` | 338.0 | 493.4 | 21.5 | no | no (multi-stream collapses; no shared-window kernel) |
| `--kv nvfp4` | 358.2 | **530.0** | 24.0 | no | solo-only; keep for later 1M/solo profile, not `--max-running 8` |

Live confirm after enabling `--ple-io ram`: greedy mean **361.8**, Python **521.0**, `c=8` **572.9**, hashes unchanged (`bb3f32d650` / `56189b7c76` / `caff6644ae`).

---

## Why a 42.3 GiB Pack Fits 100% Resident in 21.4 GiB VRAM

`Qwen4-35B-A3B` is a **40-layer hybrid MoE** (`30 × Gated DeltaNet` + `10 × Qwen Sparse Attention` with 2 KV heads of 256, `256` routed experts per layer / `top-8` + `1` shared expert, `1M` native context, native vision encoder) plus a **10,000,000-row Per-Layer n-gram Embedding (PLE)** table at layer 2:

- **On disk (`42.26 GiB`):** Over half of `Qwen4-35B-A3B-NVFP4.basalt` is the Q8_0 PLE n-gram table, streamed directly from your NVMe SSD (0 GiB VRAM).
- **In VRAM (`21.38 GiB / 24.46 GiB`, >2.7 GiB free!):**
  - All **10,240 / 10,240 routed NVFP4 experts:** `16.88 GiB` (**100% VRAM resident — zero-doorbell CUDA graph**!)
  - Switching from the `1,467 MiB` MTP drafter + draft KV to the `754 MiB` graphed **DFlash 2** block drafter actually **saves `776 MiB` of VRAM**, which is why even a **257,346-token prompt stays 100.0% expert-cache resident** (`0.2%` PCIe traffic)!
- **In DDR5 RAM (`--resident-experts` + `--conversation-cache-mib 16384`):** When pushing all the way to **989,443 tokens (~1M)**, elastic INT8 KV grows dynamically by `+11.3 GiB` while evicted experts swap from page-locked DDR5 RAM (`86.6%` VRAM cache hit, **`106.0 tok/s` live decode**, `68 °C`). On the next short request, the idle 989K conversation offloads to RAM in `5.12 s` and decode jumps straight back to **`487.7 tok/s`**.

---

## Detailed Benchmarks (`Maxrio9/basalt` Wave-8 family + DFlash 2 `t=8`)

### 1. Single-Stream Decode & Reasoning Effort

| Workload | Sampling | TTFT | Decode Speed | Notes / Power |
| --- | --- | ---: | ---: | --- |
| **Python LRU Cache + Pytest** (`700 tok`) | Greedy (`t=0.0`) | 104 ms | **514.7 tok/s** | 158 W · 55 °C · SHA-256 `56189b7c76` |
| **Structured JSON** (`1,193 tok`, 12/12 valid) | Greedy (`t=0.0`) | 113 ms | **314.4 tok/s** | 153 W · 56 °C · SHA-256 `caff6644ae` |
| **German Prose** (`539 tok`) | Greedy (`t=0.0`) | 233 ms | **232.0 tok/s** | 148 W · 53 °C · SHA-256 `bb3f32d650` |
| **3-Prompt Mean (Greedy)** | `t=0.0` | 150 ms | **353.7 tok/s** | 100% bit-exact parity vs stock MTP |
| **Python LRU Cache + Pytest** (`700 tok`) | Default (`t=1.0, p=0.95, k=20`) | 102 ms | **461.4 tok/s** | 157 W · 58 °C |
| **Structured JSON** (`700 tok` slice) | Default (`t=1.0, p=0.95, k=20`) | 113 ms | **297.0 tok/s** | 153 W · 58 °C |
| **German Prose** (`591 tok`) | Default (`t=1.0, p=0.95, k=20`) | 110 ms | **224.6 tok/s** | 150 W · 56 °C |
| **3-Prompt Mean (Default Sampling)** | `t=1.0` | 108 ms | **327.6 tok/s** | +7.7% vs stock MTP |
| **Reasoning `effort=none`** (`541 tok`) | Greedy (`t=0.0`) | 110 ms | **500.1 tok/s** | 0 reasoning chars, 1,285 answer chars |
| **Reasoning `effort=low`** (`1,200 tok`) | Greedy (`t=0.0`) | 110 ms | **437.1 tok/s** | 2,038 reasoning chars, 320 answer chars |
| **Reasoning `effort=high`** (`1,200 tok`) | Greedy (`t=0.0`) | 115 ms | **484.7 tok/s** | 1,561 reasoning chars, 829 answer chars |

### 2. Long-Context Prefill & Needle-in-a-Haystack (63K → 989K Tokens!)

Unique synthetic log archives with a single `[VERIFIED_ARCHIVE]` passphrase at 50% depth (`0` reused prefix tokens, `--kv int8`, `--max-context 1048576`):

| Prompt Tokens | TTFT (Wall) | Prefill (Engine / Wall) | Decode (Wall / Engine) | Expert Cache Hit | VRAM / RAM | Needle Result |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **63,357** (64K) | 7.73 s | **8,192 tok/s** | **281.7 tok/s** | **100.0%** (0% PCIe) | 22.6 / 29.6 GiB | **PASS** (`COPPER-FALCON-7491`) |
| **257,346** (256K) | 34.78 s | **7,486 / 7,400 tok/s** | **189.0 / 185.5 tok/s** | **100.0%** (0.2% PCIe) | 23.3 / 30.2 GiB | **PASS** (`OBSIDIAN-COMET-3824`) |
| **514,609** (512K) | 81.14 s | **6,446 / 6,342 tok/s** | **180.1 / 175.4 tok/s** | **98.6%** (4.4% PCIe) | 23.3 / 33.2 GiB | **PASS** (`GRANITE-VECTOR-9156`) |
| **989,443** (~1M) | 198.18 s | **5,063 / 4,993 tok/s** | **106.0 / 103.6 tok/s** | **86.6%** (`dl=3.0`) | 23.3 / 39.3 GiB | **PASS** (`QUARTZ-HARBOR-6042`, 68 °C) |
| **Post-1M Reclaim** (38 pt) | 5.12 s* | 675 tok/s | **487.7 / 487.6 tok/s** | **100.0%** restored | 21.4 GiB | **PASS** (`dl=5.0`, zero-doorbell) |

*\*Includes one-time offload of the idle 989K conversation from VRAM to RAM conversation cache.*

### 3. Multi-Stream Concurrency (`--max-running 8`, 256-Token Greedy Prompts)

| Parallel Streams | Wall Time | Aggregate Throughput | Per-Stream Speed | VRAM / Power / Temp |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.98 s | **261.4 tok/s** | 261.4 tok/s | 22.2 GiB · 153 W · 59 °C |
| **4** | 2.29 s | **447.6 tok/s** | **111.9 tok/s** | 22.2 GiB · 156 W · 60 °C |
| **8** | 3.64 s | **563.1 tok/s** | **70.4 tok/s** | 22.2 GiB · 153 W · 60 °C |

---

## Setup Instructions

### 1. (Olares One only) Unlock 175 W GPU Power Mode
```bash
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service
```

### 2. Build `Maxrio9/basalt` (`qwen4-nvfp4`, CUDA 13+ `sm_120`)
```bash
git clone -b qwen4-nvfp4 https://github.com/Maxrio9/basalt.git /opt/basalt-qwen4-maxrio
cd /opt/basalt-qwen4-maxrio
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt huggingface_hub

export PATH="/usr/local/cuda/bin:$PATH"
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=qwen4exp
cmake --build build --target basalt -j "$(nproc --ignore=2)"
```

### 3. Download Pre-Converted `.basalt` Pack + DFlash 2 Drafter
```bash
# 1. Pre-converted Qwen4-35B-A3B NVFP4 pack (42.26 GiB, ready to run)
hf download batschu/Qwen4-35B-A3B-NVFP4-Basalt Qwen4-35B-A3B-NVFP4.basalt \
  --local-dir /srv/models/basalt

# 2. RadixArk DFlash 2 block drafter (754 MiB)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir /srv/models/hf/Qwen4-35B-A3B-Dflash2
```

*(Optional alternative: download [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) built directly from BF16, or convert [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) / [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) using `patches/fp8-weight-scale-inv.patch`.)*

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

## Gotchas & Honest Notes

1. **Blackwell (`sm_120`) + CUDA 13.0+ Required:** Basalt's native NVFP4 tensor-core kernels target NVIDIA Blackwell (`RTX 5090M`, `RTX 5090`, `RTX 5080`, `RTX 5070 Ti`, `RTX 5060 Ti`).
2. **DFlash 2 vs. MTP Trade-off:** DFlash 2 (`df2_max_t=8,df2_solo_policy=0,q80p_2048=1`) gives **+30–51%** on coding and reasoning, **+13%** at `c=4`, **+19%** at 989K context, and **saves 776 MiB VRAM**. On unconstrained German prose it is ~3% slower than MTP (`225.8` vs `233.0 tok/s`). Remove `--dflash2` and `--exp` if you prefer pure MTP.
3. **Pass `--answer-room 0` for HTTP benchmarks:** Avoids Basalt's `--answer-room auto` prematurely truncating reasoning runs and triggering a re-prefill.
4. **Fast NVMe Required for PLE:** The 10M-row PLE n-gram table is streamed directly from NVMe SSD.
5. **Video Modality:** Images work out of the box (`--vision dynamic`). Video decoding additionally requires FFmpeg shared libraries (`libavcodec`, `libavformat`, `libavutil`, `libswscale`).

---

## Credits

- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- **Upstream Inference Engine:** Jesus Gulfo ([`jesdga95/basalt`](https://github.com/jesdga95/basalt), PR `#1263`)
- **Optimized `qwen4-nvfp4` Blackwell Kernels & DFlash 2 Graph Engine:** Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`) & Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`) via [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt) & [`Maxrio9/Qwen4-Basalt-NVFP4`](https://github.com/Maxrio9/Qwen4-Basalt-NVFP4)
- **DFlash 2 Block Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into Claude Code, Codex, or Hermes:

```text
Set up Qwen4-35B-A3B (Maxrio9/basalt qwen4-nvfp4 + NVFP4 + graphed DFlash 2 + Dynamic Vision + 1M Elastic INT8 KV) on this 24 GB NVIDIA Blackwell machine (Olares One / RTX 5090M laptop / RTX 5090 running Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen4-35B-A3B-RTX5090M-Basalt

Steps:
1. If running on Olares One, install ioport and enable configs/olares-perfmode.service to unlock 175 W GPU TGP.
2. Clone https://github.com/Maxrio9/basalt -b qwen4-nvfp4 into /opt/basalt-qwen4-maxrio, create its Python venv, and build bin/basalt with CUDA 13+ (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp).
3. Download the pre-converted pack and DFlash 2 drafter from Hugging Face (no conversion required):
   - hf download batschu/Qwen4-35B-A3B-NVFP4-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir /srv/models/basalt
   - hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /srv/models/hf/Qwen4-35B-A3B-Dflash2
4. Generate /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-qwen4.service to /etc/systemd/system/basalt-qwen4.service (keep --vision dynamic --max-context 1048576 --kv int8 --max-running 8 --resident-experts --conversation-cache-mib 16384 --answer-room 0 --spec 8 --dflash2 /srv/models/hf/Qwen4-35B-A3B-Dflash2 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1), reload systemd, and start the service.
6. Run scripts/smoke-test.sh to confirm n_ctx=1048576, image modality, ~450-500 tok/s Python decode, and clean reasoning_effort separation.
```
