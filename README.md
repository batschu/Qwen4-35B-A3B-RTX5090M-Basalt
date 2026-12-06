# Qwen4-35B-A3B on RTX 5090M (24 GB) — Basalt NVFP4 + DFlash 2 + Full 1M Context

Production recipe for running **`Qwen4-35B-A3B`** (NVFP4 + graphed **DFlash 2** block drafter + Dynamic Vision + 1,048,576-token Elastic INT8 KV) **100% GPU-resident** on a **24 GB NVIDIA RTX 5090 Laptop GPU** (tested on an Olares One — applies directly to 24 GB Blackwell laptops & compact 5090M workstations).

- **Live Recipe Page:** https://batschu.com/recipes/qwen4-35b-a3b-rtx5090m/
- **Pre-Converted `.basalt` Pack (Hugging Face):** [`batschu/Qwen4-35B-A3B-NVFP4-Basalt`](https://huggingface.co/batschu/Qwen4-35B-A3B-NVFP4-Basalt) (`42.26 GiB`, ready to run — no conversion needed)
- **DFlash 2 Block Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`754 MiB`)
- **Engine (measured pin):** [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt/commit/96d5198dce32ed8c315bca29c5dfb467d818a5bc) `qwen4-nvfp4-rtx5090` @ **`96d5198dce32ed8c315bca29c5dfb467d818a5bc`** (RC3 `sm_120` stack on `d3ddafb4` + CallitaCrushes MIT `q80p_center_seed` / `batch_vhead_screen` `3e617cbf` + conversation-cache budget enforcement `c3727867` + `d72817f5` reduction-order alignment). Same laptop flags (`df2_max_t=8`, `--ple-io ram`, external DFlash 2). On 2026-12-06 this replaced `d3ddafb4` after a same-box A/B on `olares-70e3` (also deployed & smoke-tested on `olares-6da0`): greedy mean **371.9 → 396.6 tok/s** (repeat **399.2**, **+6.6–7.3%**), Python **540.9 → 560.3 tok/s** (repeat **557.3**), German prose **242.2 → 268.3 tok/s** (repeat **273.4**), `c=4` **480.6 → 518.5** (repeat **524.7**), `c=8` **594.5 → 650.6 tok/s** (repeat **668.5**, **+9.4–12.4%**), VRAM unchanged (`21,370 MiB`). Self-consistency (`96d5198d` DFlash 2 vs `96d5198d --spec 0`): **100% bit-exact** on all 3 solo prompts and `8/8` `c=8` streams (`d314878080` / `6019d75c1e` / `f2862c7dce`; shifted vs `d3ddafb4` due to `d72817f5`'s 82-SM `dense_tc` one-tile alignment). Apply `patches/before-load.patch` after checkout; RC3 still does not expose `--before-load` on its own.
- **Upstream recipe set:** [`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4) (Lasse & Niklas Lenz). The 24 GB laptop deltas are in [How this differs](#how-this-differs-from-aktor-labqwen4-basalt-nvfp4).
- **Production PLE path:** `--ple-io ram` on the Olares One (96 GB DDR5). Same-box confirm after the flag flip: greedy mean **361.8 tok/s**, Python **521.0 tok/s**, `c=8` **572.9 tok/s**, SHA-256 unchanged (`bb3f32d650`, `56189b7c76`, `caff6644ae`).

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

## How this differs from aktor-lab/Qwen4-Basalt-NVFP4

[`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4) is the multi-tier Blackwell recipe (16 GB through DGX Spark) by the same engine authors. Checked against that README, `ENGINE_PIN.json`, and `aktor.json` on 2026-12-06. Their desktop numbers below are **their** receipts on a 32 GB RTX 5090 (450 W power limit), not re-runs on this 24 GB / 175 W laptop.

| Topic | aktor-lab (2026-12-06) | This 5090M recipe |
| --- | --- | --- |
| Engine | Desktop RTX 5090 moved to `qwen4-nvfp4-rtx5090` @ **`96d5198d`** (RC3 `sm_120` stack on `d3ddafb4`: CallitaCrushes MIT `q80p_center_seed` + `batch_vhead_screen` `3e617cbf`, conversation-cache budget enforcement `c3727867`, wide-card `df2_c4_cap=16` on `>=160` SMs `250fdaa9`, and `d72817f5` reduction-order alignment). `ENGINE_PIN.json` and `aktor.json` keep `"RTX 5090 Laptop"`, RTX PRO 4000–5000, and RTX PRO 6000 on **`d3ddafb4`** (PRO 6000 regressed 1.22–2.37% on DF2 prose `c=1` E2E; narrow 82-SM cards were not gated yet). 16 GB rolled back to `6278d542` (no auto-DF2 default); DGX Spark GB10 moved to `8554b537`. | **Gated and pinned to `96d5198d` (`qwen4-nvfp4-rtx5090`)** on this 82-SM 5090M, same laptop flags. Because `250fdaa9` only activates at `>=160` SMs, the 5090M gets `q80p_center_seed` + `batch_vhead_screen` plus `d72817f5`'s 128-tile Q6_K one-tile kernel without the narrow-card `c=4` cap regression: **+6.6–7.3%** greedy mean (**371.9 → 396.6 / 399.2 tok/s**), **+10.8–12.9%** German prose (**242.2 → 268.3 / 273.4**), and **+9.4–12.4%** at `c=8` (**594.5 → 650.6 / 668.5**). Greedy hashes shift vs `d3ddafb4` (as predicted by `aktor-lab`'s `d72817f5_sm120_audit.md`) and match `96d5198d --spec 0` **100% bit-exact** (`3/3` solo + `8/8` `c=8`). Our FP8 pack has no bundled drafter, so `--dflash2` stays. RC3 still needs `patches/before-load.patch` for `--before-load`. |
| Launcher tier | `--tier 32gb-5090` is the 32 GB desktop card (`df2_max_t=40` at 8K). The agent prompt sends **15–24 GB** VRAM to `--tier 16gb` (`--mmap-experts`, partial residency, `6278d542`). | A 5090M reports ~24 GB and still holds **10,240/10,240** experts resident (`21.37 GiB`). Do not use `--tier 16gb` or `--mmap-experts`. Do not copy `df2_max_t=40`: single-stream was a tie (`346.7` vs `346.8 tok/s`), but at `c=8` it hit the 171 W cap (`521.8` vs **`570.8 tok/s`** at 157 W for `t=8`). |
| PLE | `--ple-io ram` when host `MemTotal >= 60 GiB` (lever from [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) `132aba88`). Stages ~20.3 GiB in host RAM, ~3–9 s extra load, bit-exact. Their 32 GB 5090 saw **+0.5–1.1%**. | **Shipped**, and larger on this box: levers A/B **363.0 / 522.8 / 571.5** vs `direct` **353.3 / 510.0 / 559.6** (mean / Python / `c=8`), then live **361.8 / 521.0 / 572.9**. `a3b_down_stream_min=65` and `1000000` were noise here; leave them off (they use `65` on 16 GB and PRO 6000). |
| Pack & `aktor-verify` | Official `jesdga/Qwen4-35B-A3B-Basalt` rev **`85d2c8607e`** (46,176,601,478 bytes, SHA-256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`) bundles DFlash2, so RC2/RC3 drop `--dflash2`. Legacy `4c3f4dbf3b` (45,373,384,493 bytes) still needs the external drafter. `aktor-verify 0.1.6` checks `aktor.json` (which currently maps `"RTX 5090 Laptop"` to `d3ddafb4` + official `jesdga` pack hashes). | Keep [`batschu/Qwen4-35B-A3B-NVFP4-Basalt`](https://huggingface.co/batschu/Qwen4-35B-A3B-NVFP4-Basalt): **42.26 GiB**, SHA-256 `8b547b03c5be28f8738545cfe82d5b02ebd0a337368b39ffb30310f2c7de94c5`, converted from FP8, **no bundled DFlash2**. Keep `--dflash2`. Do not re-download the 43 GiB bundled pack for this recipe. (If you run upstream `aktor-verify` against this setup, expect an expected mismatch on both weight hash and the `RTX 5090 Laptop` engine pin.) |
| Drafter vs MTP | On their 32 GB 5090 `community-1` preset, built-in MTP still wins prose (**502.8** vs DFlash2 **454.2**) and cold conv (**539.3** vs **531.2**). DFlash2 wins struct (**1,190.9** vs **691.0**). | Same shape on earlier builds; on RC3 `96d5198d`, greedy German prose jumped to **268.3–273.4 tok/s** (+11–13% vs `d3ddafb4`). Code, JSON, reasoning, and the 1M needle stay on DFlash2 `t=8`. Drop `--dflash2` and `--exp` only for a prose-only chat box. |
| Context | Desktop 5090 long-context receipts they publish go to **512K** (`335.41 tok/s` on an older Wave-4 `df2_max_t=8` run, `26.5 GiB`); RC3 `96d5198d` passed 16K/64K/127K retrieval (`18/18`) and 900 s `c=8` 32K soak on PRO 6000. | Measured here on `96d5198d` through **987,306** tokens (**5,180 tok/s** prefill, `23.3 GiB` VRAM, 63 °C, **PASS**), and earlier **989,443** tokens at **106.0 tok/s** (`--max-context 1048576`, elastic INT8 KV). |
| KV | Their promoted cards use `--kv int8`. | Same. `--kv k8v4` and `--kv nvfp4` broke `c=8` on this GPU (no shared-window kernel; aggregate fell to ~22–24 tok/s) and were not bit-exact. |

### 2026-12-06 live A/B on olares-70e3 (`d3ddafb4` → `96d5198d`, RC3 `qwen4-nvfp4-rtx5090`)

Same script (`scripts/bench-live-decode.sh`), same production flags (`df2_max_t=8,df2_solo_policy=0,q80p_2048=1`, `--ple-io ram`, external DFlash 2), model loaded fresh for A1 (`d3ddafb4`) and B1 (`96d5198d`), plus immediate warm repeat B2 (`96d5198d`). Rollback binary on both Olares One boxes (`olares-70e3` and `olares-6da0`): `/opt/basalt-qwen4-maxrio-rollback-d3ddafb4/basalt`.

| Workload | `d3ddafb4` (A1) | `96d5198d` (B1 cold) | `96d5198d` (B2 repeat) | Delta (B1–B2 vs A1) |
| --- | ---: | ---: | ---: | ---: |
| **Greedy 3-prompt mean** | 371.9 tok/s | **396.6** | **399.2** | **+6.6% / +7.3%** |
| German prose greedy | 242.2 | **268.3** | **273.4** | **+10.8% / +12.9%** |
| Python greedy | 540.9 | **560.3** | **557.3** | **+3.6% / +3.0%** |
| Structured JSON greedy (`12/12` valid) | 332.6 | **361.2** | **366.9** | **+8.6% / +10.3%** |
| Default `t=1.0` mean | 331.4 | 336.9 | 326.9 | sampling variance |
| Reasoning `none` / `low` / `high` | 541.5 / 465.9 / 509.2 | **556.1** / 460.2 / **510.4** | **546.4** / 457.8 / 507.1 | +0.9–2.7% (`none`), ~flat |
| Concurrency `c=1` | 270.2 | **289.9** | **289.6** | **+7.3% / +7.2%** |
| Concurrency `c=4` | 480.6 | **518.5** | **524.7** | **+7.9% / +9.2%** |
| **Concurrency `c=8`** | 594.5 | **650.6** | **668.5** | **+9.4% / +12.4%** (`81–84` / stream) |
| VRAM after load | 21,370 MiB | **21,370 MiB** | warm (22,220 MiB) | **0 MiB** |

- **Bit-exact self-consistency check (`96d5198d` DFlash 2 vs `96d5198d --spec 0`):** **PASS** — `3/3` solo greedy prompts (`d314878080`, `6019d75c1e`, `f2862c7dce`; Structured JSON `12/12` valid) **and** `8/8` concurrent `c=8` streams matched `96d5198d --spec 0` bit-for-bit (`0` drift). The hash shift vs `d3ddafb4` (`bb3f32d650` / `56189b7c76` / `caff6644ae`) matches `aktor-lab`'s `d72817f5_sm120_audit.md` prediction for 82-SM cards (`dense_tc` `one_ok` raised from `plan_sms` to `160`, moving 128-tile Q6_K `attn_output`/`ssm_out` onto the one-tile reduction order used on 170–188 SM cards and GB10).
- **Second Olares One (`olares-6da0`) verification:** deployed identical `96d5198d` binary (`sha256: 329dd61b…`), `smoke-test.sh` passed warm at **520.8 tok/s** wall (`500` tok in `0.96 s`, `n_ctx=1048576`, `image` modality, clean `reasoning_effort=low` split).

### 2026-12-06 needle-in-a-haystack on `96d5198d`

Same protocol as the 2026-12-05 run (`scripts/haystack-bench.py`, one `[VERIFIED_ARCHIVE]` passphrase at 50% depth, unique log lines, greedy, `max_tokens 48`; `64K–512K` after calibration, `~1M` fresh service start). All four needles + reclaim passed:

| Prompt tokens | TTFT | Engine prefill | Engine decode (short reply) | Expert cache | VRAM / RAM | Needle |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| **69,232** | 8.7 s | **8,475 tok/s** | 267.0 tok/s (`310.6` wall) | all resident (`dl=2.2`) | 22.2 / 49.9 GiB | **PASS** `MAPLE-ORBIT-4418` |
| **289,163** | 38.9 s | **7,505 tok/s** | 209.6 tok/s (`246.8` wall) | **99.9%** hit, 0.6% PCIe | 23.3 / 50.7 GiB | **PASS** `CEDAR-RIDGE-2207` |
| **578,259** | 92.6 s | **6,345 tok/s** | 160.6 tok/s (`186.4` wall) | **97.2%** hit, 6.5% PCIe | 23.3 / 53.9 GiB | **PASS** `BIRCH-LANTERN-8831` |
| **987,306** | 190.9 s | **5,180 tok/s** | 23.7 tok/s (`10` tok reply) | **85.9%** hit, 24.3% PCIe | 23.3 GiB, 63 °C / 48.5 GiB | **PASS** `ASPEN-VECTOR-1190` |
| **Reclaim** (40 pt) | 5.1 s | — | 316.1 tok/s (`480.4` wall) | `dl=3.7`, `acc=100%` | 21.6 GiB | **PASS** `PINE-RECLAIM-7712` |

### 2026-12-05 live A/B on olares-70e3 (`4e74c440` → `d3ddafb4`)

Same script (`scripts/bench-live-decode.sh`), same service flags, model loaded fresh for each arm. Greedy SHA-256 stayed `bb3f32d650`, `56189b7c76`, `caff6644ae`. Reasoning character counts matched too (`0/1285`, `2038/320`, `1561/829`). `t=1.0` hashes differ by sampling and are not a parity check. Rollback binary: `/opt/basalt-qwen4-maxrio-rollback-4e74c440/basalt`.

| Workload | `4e74c440` | `d3ddafb4` | `d3ddafb4` repeat |
| --- | ---: | ---: | ---: |
| Greedy 3-prompt mean | 365.5 tok/s | **370.0** | **376.8** |
| German prose greedy | 240.1 | 244.6 | 247.2 |
| Python greedy | 528.5 | 530.4 | 548.0 |
| Structured JSON greedy | 328.0 | 334.9 | 335.2 |
| Reasoning `none` / `low` / `high` | 519.8 / 452.9 / 500.0 | 539.9 / 459.3 / 508.3 | 538.8 / 466.8 / 508.3 |
| Concurrency `c=8` | 581.1 | **596.8** | **592.4** |
| VRAM after load | 21,374 MiB | 21,370 MiB | already warm |

The older headline table (514.7 tok/s peak Python, 353.7 greedy mean) is the 4 December suite, not this paired run. Today's `4e74c440` arm was already faster than that writeup, so only the two columns above are the RC2 delta.

### 2026-12-05 needle-in-a-haystack on `d3ddafb4`

Same shape as the table above: one `[VERIFIED_ARCHIVE]` passphrase at 50% depth, unique log lines, greedy, `max_tokens 48`. All four needles came back exactly. Engine prefill is the `pp=` line from the service log. The 64K–512K rows ran after two short calibration prompts; the ~1M row is a fresh service start. Answers were 10–12 tokens, so the decode column is a short reply, not the longer generation from 4 December.

| Prompt tokens | TTFT | Engine prefill | Engine decode | Expert cache | VRAM / RAM | Needle |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| **69,232** | 8.7 s | **8,466 tok/s** | 354.8 tok/s | not printed (`dl=2.8`) | 21.7 / 49.9 GiB | **PASS** `MAPLE-ORBIT-4418` |
| **289,163** | 38.9 s | **7,505 tok/s** | 212.8 tok/s | **99.9%** hit, 0.7% PCIe | 22.7 / 50.6 GiB | **PASS** `CEDAR-RIDGE-2207` |
| **578,259** | 92.3 s | **6,368 tok/s** | 158.9 tok/s | **97.4%** hit, 6.5% PCIe | 22.7 / 53.9 GiB | **PASS** `BIRCH-LANTERN-8831` |
| **987,121** | 191.6 s | **5,161 tok/s** | 89.4 tok/s | **85.9%** hit, 25.3% PCIe | 22.8 GiB, 63 °C / 48.5 GiB | **PASS** `ASPEN-VECTOR-1190` |
| **Reclaim** (40 pt) | 5.0 s | — | 412.0 tok/s | `dl=3.7` | 20.9 GiB | **PASS** `PINE-RECLAIM-7712` |

---

## Why a 42.3 GiB Pack Fits 100% Resident in 21.4 GiB VRAM

`Qwen4-35B-A3B` is a **40-layer hybrid MoE** (`30 × Gated DeltaNet` + `10 × Qwen Sparse Attention` with 2 KV heads of 256, `256` routed experts per layer / `top-8` + `1` shared expert, `1M` native context, native vision encoder) plus a **10,000,000-row Per-Layer n-gram Embedding (PLE)** table at layer 2:

- **On disk (`42.26 GiB`):** Over half of `Qwen4-35B-A3B-NVFP4.basalt` is the Q8_0 PLE n-gram table. It never occupies VRAM. Production `--ple-io ram` stages that ~20.3 GiB table in host RAM at startup. `--ple-io direct` is the NVMe-stream path, and it was the slower arm on this 96 GB machine.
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

### 2. Build `Maxrio9/basalt` (`qwen4-nvfp4-rtx5090`, CUDA 13+ `sm_120`)
```bash
git clone -b qwen4-nvfp4-rtx5090 https://github.com/Maxrio9/basalt.git /opt/basalt-qwen4-maxrio
cd /opt/basalt-qwen4-maxrio
git checkout 96d5198dce32ed8c315bca29c5dfb467d818a5bc
test "$(git rev-parse HEAD)" = "96d5198dce32ed8c315bca29c5dfb467d818a5bc"
git apply /PATH/TO/Qwen4-35B-A3B-RTX5090M-Basalt/patches/before-load.patch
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

echo "8b547b03c5be28f8738545cfe82d5b02ebd0a337368b39ffb30310f2c7de94c5  /srv/models/basalt/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c -

# 2. RadixArk DFlash 2 block drafter (754 MiB) — required for this pack (no bundled drafter section)
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir /srv/models/hf/Qwen4-35B-A3B-Dflash2
```

This file is the FP8-converted batschu pack, not `jesdga` revision `85d2c8607e`. Keep it if it is already on disk. *(Optional other sources, not what the table above was measured on: [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), or convert [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) / [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) using `patches/fp8-weight-scale-inv.patch`. A self-converted pack still needs `--dflash2`.)*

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
4. **`--ple-io ram` wants ≥64 GB host RAM (and unfragmented pages):** This unit stages the ~20.3 GiB PLE table in RAM (Olares One has 96 GB; `LimitMEMLOCK=infinity` is set). Under 64 GB host RAM, switch the flag to `--ple-io direct` and put the pack on a fast NVMe. PLE stays out of the 24 GB VRAM budget either way. If heavy burst workloads leave host RAM fragmented (very few order-9/10 blocks in `/proc/buddyinfo`), `cudaHostRegister` can stall in kernel `compact_zone`; run `sync && echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory` before loading.
5. **Video Modality:** Images work out of the box (`--vision dynamic`). Video decoding additionally requires FFmpeg shared libraries (`libavcodec`, `libavformat`, `libavutil`, `libswscale`).

---

## Credits

- **Base Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0)
- **Upstream Inference Engine:** Jesus Gulfo ([`jesdga95/basalt`](https://github.com/jesdga95/basalt), PR `#1263`)
- **Optimized `qwen4-nvfp4` / `qwen4-nvfp4-rtx5090` Blackwell Kernels & DFlash 2 Graph Engine:** Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`) & Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`) via [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt) & [`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)
- **`--ple-io ram` lever & `q80p_center_seed` / `batch_vhead_screen` pair:** [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, `132aba88` / `3e617cbf`), measured and adopted on this 5090M
- **DFlash 2 Block Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

---

## Copy-Paste AI-Agent Install Prompt

Paste this directly into Claude Code, Codex, or Hermes:

```text
Set up Qwen4-35B-A3B (Maxrio9/basalt qwen4-nvfp4-rtx5090 pinned at 96d5198d + NVFP4 + graphed DFlash 2 + Dynamic Vision + 1M Elastic INT8 KV + --ple-io ram) on this 24 GB NVIDIA RTX 5090 Laptop GPU (Olares One or another 24 GB Blackwell laptop) using the batschu AI Lab recipe:
https://github.com/batschu/Qwen4-35B-A3B-RTX5090M-Basalt

This is not the aktor-lab desktop recipe (https://github.com/aktor-lab/Qwen4-Basalt-NVFP4). Do not use --tier 16gb or --mmap-experts (a 24 GB 5090M holds all 10,240 experts resident). Do not use --tier 32gb-5090 defaults (df2_max_t=40 is the 32 GB / 450 W desktop setting and lost at 8 streams under the 175 W laptop cap). Do build 96d5198dce32ed8c315bca29c5dfb467d818a5bc from branch qwen4-nvfp4-rtx5090; that is the measured RC3 pin on the 82-SM 5090M (396.6-399.2 greedy mean, 650.6-668.5 c=8, 100% bit-exact vs --spec 0). Keep df2_max_t=8, --ple-io ram, and the external DFlash 2 drafter.

Steps:
1. If running on Olares One, install ioport and enable configs/olares-perfmode.service to unlock 175 W GPU TGP.
2. Clone https://github.com/Maxrio9/basalt -b qwen4-nvfp4-rtx5090 into /opt/basalt-qwen4-maxrio, git checkout 96d5198dce32ed8c315bca29c5dfb467d818a5bc, verify git rev-parse HEAD, and git apply patches/before-load.patch from this recipe (the unit passes --before-load, which RC3 does not accept without that patch). Create its Python venv, and build bin/basalt with CUDA 13+ (-DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=qwen4exp).
3. Download the pre-converted pack and the external DFlash 2 drafter (no conversion). Pack SHA-256 is 8b547b03c5be28f8738545cfe82d5b02ebd0a337368b39ffb30310f2c7de94c5 (42.26 GiB, converted from FP8, no bundled DFlash2). Do not replace it with jesdga revision 85d2c8607e.
   - hf download batschu/Qwen4-35B-A3B-NVFP4-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir /srv/models/basalt
   - hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /srv/models/hf/Qwen4-35B-A3B-Dflash2
4. Generate /etc/llama/api-key (chmod 600) if missing.
5. Install configs/basalt-qwen4.service to /etc/systemd/system/basalt-qwen4.service (keep --vision dynamic --max-context 1048576 --kv int8 --ple-io ram --max-running 8 --resident-experts --conversation-cache-mib 16384 --answer-room 0 --spec 8 --dflash2 /srv/models/hf/Qwen4-35B-A3B-Dflash2 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1), reload systemd, and start the service.
6. Run scripts/smoke-test.sh to confirm n_ctx=1048576, image modality, ~500-520 tok/s Python decode, and clean reasoning_effort separation.
```
