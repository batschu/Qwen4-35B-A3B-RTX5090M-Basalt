# Qwen4-35B-A3B on RTX 5090M (24 GB) — Basalt NVFP4 + Built-in MTP + Full 1M Context

Production recipe for running **`Qwen4-35B-A3B`** (NVFP4 + built-in MTP drafter + Dynamic Vision + 1,048,576-token Elastic INT8 KV) **100% GPU-resident** on a **24 GB NVIDIA RTX 5090 Laptop GPU** (tested on an Olares One — applies directly to 24 GB Blackwell laptops & compact 5090M boxes, and scales down to 16 GB Blackwell cards with RAM expert tiering).

- **Live Recipe Page:** https://batschu.com/recipes/qwen4-35b-a3b-rtx5090m/
- **Pre-Converted `.basalt` Pack (Hugging Face):** [`batschu/Qwen4-35B-A3B-NVFP4-Basalt`](https://huggingface.co/batschu/Qwen4-35B-A3B-NVFP4-Basalt) (`42.26 GiB`, ready to serve — no conversion needed)
- **Upstream Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) / [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)
- **Engine:** [Basalt](https://github.com/jesdga95/basalt) `0.6.2` (`da89c7ca`, `sm_120` Blackwell NVFP4 kernels)

---

## Headline Measured Results (Single RTX 5090M · 24 GB · 150–155 W)

| Metric | Measured Result | Notes |
| --- | --- | --- |
| **Mean Decode (Default Sampling `t=1.0`)** | **304.3 tok/s** | 3-prompt suite (German prose, Python code, JSON) |
| **Mean Decode (Greedy `t=0.0`)** | **291.5 tok/s** | Full 12/12 valid JSON (`301.0 tok/s` @ 700-tok cap) |
| **Peak Python Code Decode** | **346.0 tok/s** | `acc=80%`, `dl=2.5` · `342.1 tok/s` @ `t=1.0` |
| **Reasoning Mode (`low` / `high`)** | **328.6 / 321.0 tok/s** | Clean `reasoning_content` separation (`effort=none/low/high`) |
| **63K Context Needle-in-a-Haystack** | **PASS · 8,169 tok/s prefill** | `243.5 tok/s` decode · `7.81 s` TTFT · 100% VRAM resident |
| **257K Context Needle-in-a-Haystack** | **PASS · 7,492 tok/s prefill** | `191.7 tok/s` engine decode (`99.8%` expert cache hit) |
| **515K Context Needle-in-a-Haystack** | **PASS · 6,444 tok/s prefill** | `140.8 tok/s` engine decode (`97.8%` expert cache hit) |
| **989K (~1M) Context Needle-in-a-Haystack** | **PASS · 5,057 tok/s prefill** | **`86.4–89.0 tok/s` decode** · `198.9 s` TTFT · `85.8%` cache hit · 68 °C |
| **8-Way Concurrency (`--max-running 8`)** | **557.3 tok/s aggregate** | `69.7 tok/s` per stream across 8 parallel clients (153 W, 59 °C) |
| **Dynamic Vision (`--vision dynamic`)** | **PASS · 355 ms total** | Borrows up to 3.53 GiB cache slots while encoding, 0 permanent VRAM hold |
| **Tool Calling (`qwen4` native encoder)** | **PASS · 0 spurious calls** | Exact JSON function args in 339 ms; clean German chat reply |

---

## Why a 42.3 GiB Pack Fits 100% Resident in 24 GB VRAM

`Qwen4-35B-A3B` is a **40-layer hybrid MoE** (`30 × Gated DeltaNet` + `10 × Qwen Sparse Attention` with 2 KV heads of 256, `256` routed experts per layer / `top-8` + `1` shared expert, `1M` native context, native vision encoder, and built-in MTP drafter) plus a **10,000,000-row Per-Layer n-gram Embedding (PLE)** table at layer 2:

- **On disk (`42.26 GiB`):** Over half of `Qwen4-35B-A3B-NVFP4.basalt` is the Q8_0 PLE n-gram table, which Basalt reads directly from the NVMe SSD on demand (0 GiB VRAM).
- **In VRAM (`22.15 GiB / 24.46 GiB`, `1,928 MiB` still free):**
  - All **10,240 / 10,240 routed NVFP4 experts:** `16.88 GiB` (**100% VRAM resident — zero-doorbell CUDA graph** with 199 programmatic dependent launches!)
  - Dense projections (`Q6_K`/`Q8_0`), 8-bit hyper-connection copies (`360 MiB`), and MTP drafter (`1,467 MiB`, Q2_0 experts + 106,568-token draft vocab)
  - 8 concurrent 1M-ready elastic KV slot bases (`0.57 GiB` idle)
- **In DDR5 RAM (`--resident-experts` + `--conversation-cache-mib 16384`):** Basalt keeps a `17.55 GiB` page-locked RAM mirror of the experts plus a `16 GiB` conversation cache. When a massive prompt (like our **989,443-token** test) dynamically grows INT8 KV cache by `+11.3 GiB`, Basalt temporarily lends expert-cache slots (`10,240 → 4,190`) and swaps cold experts over PCIe from page-locked RAM (still hitting `85.8%` VRAM cache hit and `89 tok/s` decode!). On the next short request, the idle 989K conversation spills to RAM in `5.18 s`, restoring **10,240/10,240 resident experts** and jumping straight back to **346.0 tok/s**.

---

## Reference Hardware

- **Machine Tested:** Olares One (also applies to 24 GB RTX 5090M laptops & Blackwell desktop cards)
- **GPU:** NVIDIA GeForce RTX 5090 Laptop GPU (24 GB GDDR7, `sm_120`, 175 W EC performance mode)
- **CPU / RAM:** Intel Core Ultra 9 275HX (8 P-cores + 16 E-cores) · 96 GB DDR5 (64 GB works well; 48 GB+ recommended if pushing 512K–1M context + `--resident-experts`)
- **Storage:** Fast NVMe SSD (required for low-latency PLE n-gram table reads)
- **OS:** Ubuntu 26.04.1 LTS (NVIDIA 590+ / CUDA 13+)

---

## Detailed Benchmarks

### 1. Standard 3-Prompt Decode Suite (`reasoning_effort=none`, 100% VRAM Resident)

| Prompt | Mode | Prompt / Gen Tokens | TTFT | Decode Speed | Engine MTP `acc` / `dl` | GPU Power / Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **German Prose** | Greedy (`t=0.0`) | 81 / 539 | 233 ms | **233.0 tok/s** | 58% / 1.5 | 150 W · 50 °C |
| **Python LRU + Pytest** | Greedy (`t=0.0`) | 64 / 700 | 101 ms | **340.8 tok/s** | 79% / 2.6 | 153 W · 51 °C |
| **12-Item Structured JSON** (valid 12/12) | Greedy (`t=0.0`) | 78 / 1,071 | 132 ms | **300.8 tok/s** | 69% / 2.1 | 153 W · 52 °C |
| **3-Prompt Mean (Greedy)** | `t=0.0` | — | 155 ms | **291.5 tok/s** | 68.7% | ~152 W |
| **German Prose** | Default (`t=1.0, p=0.95, k=20`) | 81 / 700 | 111 ms | **245.0 tok/s** | 64% / 1.6 | 151 W · 53 °C |
| **Python LRU + Pytest** | Default (`t=1.0, p=0.95, k=20`) | 64 / 700 | 98 ms | **342.1 tok/s** | 77% / 2.6 | 153 W · 54 °C |
| **Structured JSON** (700-tok slice) | Default (`t=1.0, p=0.95, k=20`) | 74 / 700 | 108 ms | **325.8 tok/s** | 73% / 2.5 | 153 W · 55 °C |
| **3-Prompt Mean (Default Sampling)** | `t=1.0` | — | 106 ms | **304.3 tok/s** | 71.3% | ~152 W |

### 2. Reasoning Effort Separation (`t=0.0`, VRAM arithmetic prompt)

| `reasoning_effort` | Completion Tokens | TTFT | Decode Speed | Reasoning Chars | Answer Chars | MTP `acc` / `dl` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `none` | 541 | 125 ms | **335.1 tok/s** | 0 | 1,285 | 78% / 2.5 |
| `low` | 1,130 | 125 ms | **328.6 tok/s** | 1,428 | 831 | 65% / 2.5 |
| `high` | 1,200 | 130 ms | **321.0 tok/s** | 1,503 | 910 | 70% / 2.4 |

### 3. Long-Context Prefill & Needle-in-a-Haystack (63K → 989K Tokens!)

Unique synthetic log archives with a single `[VERIFIED_ARCHIVE]` passphrase at 50% depth (`0` reused prefix tokens, `--kv int8`, `--max-context 1048576`):

| Prompt Tokens | TTFT (Wall) | Prefill Speed (Engine / Wall) | Decode Speed (Engine / Wall) | Expert Cache Hit | VRAM / RAM Used | Needle Result |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **63,357** | 7.81 s | **8,169 / 8,110 tok/s** | **238.0 / 243.5 tok/s** | 100.0% (10,240 slots) | 23.2 GiB / 29.2 GiB | **PASS** (`COPPER-FALCON-7491`) |
| **257,346** | 34.79 s | **7,492 / 7,398 tok/s** | **191.7 / 164.5 tok/s** | 99.8% (1.4% PCIe) | 23.3 GiB / 30.2 GiB | **PASS** (`OBSIDIAN-COMET-3824`) |
| **514,609** | 81.55 s | **6,444 / 6,310 tok/s** | **140.8 / 144.4 tok/s** | 97.8% (5.8% PCIe) | 23.3 GiB / 33.5 GiB | **PASS** (`GRANITE-VECTOR-9156`) |
| **989,443** (~1M) | 198.86 s | **5,057 / 4,976 tok/s** | **86.4 / 89.0 tok/s** | 85.8% (4,190 slots) | 23.3 GiB / 40.1 GiB | **PASS** (`QUARTZ-HARBOR-6042`) |
| **Post-1M Reclaim** (38 pt) | 5.8 s* | 675 tok/s | **346.0 tok/s** | 100.0% (10,240 slots) | 22.3 GiB / 65 °C | **PASS** (zero-doorbell restored) |

*\*Includes 5.18 s one-time offload of the idle 989K conversation (`12.3 GiB`) from VRAM to RAM conversation cache.*

### 4. Multi-Stream Concurrency (`--max-running 8`, 256-Token Greedy Prompts)

| Parallel Streams | Wall Time | Total Tokens | Aggregate Throughput | Per-Stream Speed | VRAM / Power / Temp |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.98 s | 256 | **260.3 tok/s** | 260.3 tok/s | 23.0 GiB · 155 W · 57 °C |
| 2 | 1.75 s | 512 | **292.0 tok/s** | 146.0 tok/s | 23.0 GiB · 149 W · 57 °C |
| 4 | 2.59 s | 1,024 | **395.3 tok/s** | 98.8 tok/s | 23.0 GiB · 154 W · 58 °C |
| **8** | 3.68 s | 2,048 | **557.3 tok/s** | **69.7 tok/s** | 23.0 GiB · 153 W · 59 °C |

---

## Setup Instructions

### 1. (Olares One only) Unlock 175 W GPU Power Mode
```bash
sudo apt-get update && sudo apt-get install -y ioport
sudo cp configs/olares-perfmode.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now olares-perfmode.service
```

### 2. Build Basalt with Blackwell (`sm_120`) Support
```bash
git clone https://github.com/jesdga95/basalt.git /opt/basalt-qwen4
cd /opt/basalt-qwen4
# Tested on commit da89c7ca (engine 0.6.2, includes qwen4-35b + qwen4-cpu-width)
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r tools/convert/requirements.txt -r serve/requirements.txt
# Follow Basalt's build script / CMake instructions for your CUDA toolkit to build bin/basalt
```

### 3. Get the `.basalt` Pack (`42.26 GiB`)

**Option 1 — Direct Download from Hugging Face (Fastest — Ready to Run):**
Pull the exact pre-converted pack benchmarked in this repo directly from [`batschu/Qwen4-35B-A3B-NVFP4-Basalt`](https://huggingface.co/batschu/Qwen4-35B-A3B-NVFP4-Basalt) (SHA-256: `8b547b03c5be28f8738545cfe82d5b02ebd0a337368b39ffb30310f2c7de94c5`):
```bash
hf download batschu/Qwen4-35B-A3B-NVFP4-Basalt Qwen4-35B-A3B-NVFP4.basalt \
  --local-dir /srv/models/basalt
```

**Option 2 — Convert Yourself (Optional):**
Convert [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (calibrated NVFP4 scales — KLD `0.0196`, Top-1 `95.69%` vs BF16) or official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (BF16) with stock Basalt:
```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir /srv/models/hf/Qwen4-35B-A3B-NVFP4
/opt/basalt-qwen4/.venv/bin/python /opt/basalt-qwen4/tools/convert/convert.py \
  --checkpoint /srv/models/hf/Qwen4-35B-A3B-NVFP4 \
  --out /srv/models/basalt/Qwen4-35B-A3B-NVFP4.basalt
```

Or convert from [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) by applying the included 2-line patch (`patches/fp8-weight-scale-inv.patch`) first:
```bash
git -C /opt/basalt-qwen4 apply /path/to/patches/fp8-weight-scale-inv.patch
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /srv/models/hf/Qwen4-35B-A3B-FP8
/opt/basalt-qwen4/.venv/bin/python /opt/basalt-qwen4/tools/convert/convert.py \
  --checkpoint /srv/models/hf/Qwen4-35B-A3B-FP8 \
  --out /srv/models/basalt/Qwen4-35B-A3B-NVFP4.basalt
```

### 4. Generate API Key & Install Systemd Service
```bash
sudo mkdir -p /etc/llama
openssl rand -hex 24 | sudo tee /etc/llama/api-key >/dev/null
sudo chown olares:olares /etc/llama/api-key && sudo chmod 600 /etc/llama/api-key

sudo cp configs/basalt-qwen4.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now basalt-qwen4.service
```

### 5. Verify with Smoke Test
```bash
chmod +x scripts/smoke-test.sh
./scripts/smoke-test.sh
```

---

## Gotchas & Honest Notes

1. **Blackwell (`sm_120`) Required:** Basalt's native NVFP4 tensor-core kernels target NVIDIA Blackwell (`RTX 5090M`, `RTX 5090`, `RTX 5080`, `RTX 5070 Ti`, `RTX 5060 Ti`). Older Ada/Ampere GPUs should use a GGUF/llama.cpp path instead.
2. **FP8 Checkpoint Conversion Patch:** If converting `Qwen/Qwen4-35B-A3B-FP8` on Basalt `da89c7ca`, you must apply `patches/fp8-weight-scale-inv.patch` (2 lines in `tools/convert/checkpoint.py`) or use `RadixArk/Qwen4-35B-A3B-NVFP4` / `Qwen/Qwen4-35B-A3B` directly.
3. **Fast NVMe Required for PLE:** The 10M-row PLE n-gram table is streamed directly from SSD. Putting the `.basalt` pack on a spinning disk or slow USB drive will bottle-neck token latency.
4. **Video Modality:** `--vision dynamic` enables images out of the box (`images=on`). Video decoding additionally requires FFmpeg shared libraries (`libavcodec`, `libavformat`, `libavutil`, `libswscale`) installed on the host.
5. **Idle Unload Behavior:** `configs/basalt-qwen4.service` includes `--idle-unload 600` and `--min-free-vram-mib 20000` so the GPU frees 22 GB VRAM automatically when idle for 10 minutes (reloads in `~6.8 s` on the next request). Remove `--idle-unload 600` if you want it permanently pinned in VRAM.

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into Claude Code, Codex, or Hermes:

```text
Set up Qwen4-35B-A3B (Basalt NVFP4 + built-in MTP drafter + Dynamic Vision + 1M Elastic INT8 KV) on this 24 GB NVIDIA Blackwell machine (Olares One / RTX 5090M laptop / RTX 5090 running Ubuntu) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen4-35B-A3B-RTX5090M-Basalt

Steps:
1. If running on Olares One, install ioport and enable configs/olares-perfmode.service to unlock 175 W GPU TGP.
2. Clone https://github.com/jesdga95/basalt into /opt/basalt-qwen4, create its Python venv, and build bin/basalt with Blackwell sm_120 CUDA support.
3. Download the pre-converted pack directly from Hugging Face (no conversion required):
   `hf download batschu/Qwen4-35B-A3B-NVFP4-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir /srv/models/basalt` (42.26 GiB).
4. Generate /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-qwen4.service to /etc/systemd/system/basalt-qwen4.service (keep --vision dynamic --max-context 1048576 --kv int8 --max-running 8 --resident-experts --conversation-cache-mib 16384), reload systemd, and start the service.
6. Run scripts/smoke-test.sh to confirm n_ctx=1048576, image modality, ~300+ tok/s Python decode, and clean reasoning_effort separation.
```
