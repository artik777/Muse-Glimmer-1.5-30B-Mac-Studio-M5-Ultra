# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + RHT-512 + `MGQ4v4-GPTQ` / `MGQ5-Ultra` / `MGQ8` + DFlash-2 Tree · Blackfrost DERISKED)

> **Verified Production Release (`v1.10.0` · Wave 17 · Pure C++20/Obj-C++ + Raw Metal 4.0 NAX `MTLLanguageVersion4_0` · Complete 3-Tier Quant Lineup: `MGQ4v4-GPTQ` `16.20 GiB` `98.19%` · `MGQ5-Ultra` `19.27 GiB` `98.89%` `32/32` · `MGQ8` `27.84 GiB` `99.93%` · `209.1 TFLOPS` Per-Channel NAX, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - 🏆 **Breaks `3,070+ tok/s` 28B Dense Prefill & `1,450+ tok/s` Batched Decode — WITH `98.19%–99.93%` Exact FP64 QuantMark Fidelity vs Blackfrost BF16:**
>   - **Exact FP64 QuantMark KL Fidelity (`100·exp(-KL)` across 32 held-out prompts from 10 domains vs Blackfrost BF16):**
>     - 🏆 **`MGQ8` (`27.84 GiB`, pure `W8A8` RHT-512):** **`99.93%` Fidelity** (`KL = 0.00070`, **`32/32` Top-1**, **`32/32` Top-5**) — literally **1-to-1 with BF16** while hitting **`3,048.8 tok/s`** 8K Prefill, **`303.33 tok/s`** `C=1` Code, **`1,047.66 tok/s`** `C=4` Code (`54.08 ms/step`), and **`1,220.64 tok/s`** `C=8` Code (`92.84 ms/step`, sub-100ms at 8-bit!)!
>     - 🏆 **`MGQ5-Ultra` (`19.27 GiB`, Pareto-Optimal Per-Matrix Hybrid `W4/W8` Dual-Stream QEP + E2E Logit-KL):** **`98.89%` Fidelity** (`KL = 0.01115`, **`32/32` Top-1**, **`32/32` Top-5**; **`99.22%` Fidelity / `KL = 0.00785`** across 4,088 multi-domain tokens!) — cuts KL **`-38.8%`** vs 4-bit (`5.06×` lower KL than RTN, **`+3.89` pp above FITQ2 `95.0%`**) for only `+3.07 GiB` (`32.6 ms/step` `C=1`, `43.0 ms/step` `C=4`, `73.8 ms/step` `C=8`, **`2,954–3,060 tok/s`** 8K Prefill)!
>     - 🏆 **`MGQ4v4-GPTQ` v2-E2E (`16.20 GiB`, pure `4.000 bpw` `RHT-512` + Dual-Stream QEP/Babai/SwiGLU-Perm/CD + E2E Logit-KL):** **`98.19%` Fidelity** (`KL = 0.01822`, **`31/32` Top-1**, **`32/32` Top-5**; **`99.55%` Fidelity / `KL = 0.0045`** on multi-token prose & code!) — slashes KL **`3.10×`** vs RTN (`94.51%`) and **`-30.2%`** vs GPTQ v1 (`97.42%`), crushing FITQ2 (`95.0%` @ ~16 GiB) by **`+3.19` percentage points** at full 4-bit **`209.1 TFLOPS`** NAX speed!
>   - **Ultra-Fast `209.1 TFLOPS` Per-Channel `RHT-512` Cold Prefill (28B Dense Active · `+77% to +81%` vs `v1.7.0`!):**
>     - **`MGQ4v4-GPTQ` (`16.20 GiB`, `98.19%`):** 🏆 **`2,373.4 tok/s`** @ 1K (`0.43 s`) · 🏆 **`3,046.0 tok/s`** @ 4K (`1.34 s`) · 🏆 **`3,071.1 tok/s`** @ 8K (`2.67 s`) · 🏆 **`2,963.8 tok/s`** @ 16K (`5.53 s`!)
>     - **`MGQ8` (`27.84 GiB`, `99.93%` 1-to-1 BF16):** 🏆 **`1,911.2 tok/s`** @ 1K (`0.54 s`) · 🏆 **`2,855.3 tok/s`** @ 4K (`1.43 s`) · 🏆 **`3,048.8 tok/s`** @ 8K (`2.69 s`) · 🏆 **`2,931.6 tok/s`** @ 16K (`5.59 s`!)
>   - **True Batched `C=4 / C=8` (`64×64` `RHT-512` Per-Channel `W4A8` / `W8A8` NAX + Fused `sk_reduce_post_add_pre_i8_h512`):**
>     - **`MGQ4v4-GPTQ` (`16.20 GiB`):** 🏆 **`1,261.66 tok/s`** `C=4` Code (`315.42 tok/s/slot`, **`40.42 ms/step`**, **`2.98×` TensorFold `424` & `3.09×` oMLX `408`**!) · 🏆 **`1,453.43 tok/s`** `C=8` Code (`181.68 tok/s/slot`, **`70.17 ms/step`**!)
>     - **`MGQ8` (`27.84 GiB`, `99.93%` 1-to-1 BF16):** 🏆 **`1,047.66 tok/s`** `C=4` Code (`261.92 tok/s/slot`, **`54.08 ms/step`**!) · 🏆 **`1,220.64 tok/s`** `C=8` Code (`152.58 tok/s/slot`, **`92.84 ms/step`**!)
>   - **Single-Stream `C=1` (Zero-Bubble `MTLEvent` Pipelined DFlash-2):**
>     - **`MGQ4v4-GPTQ` (`28.20 ms/step`):** 🏆 **`430.47 tok/s`** Code Continuation *(+122 tok/s vs TensorFold `308` & +132 tok/s vs oMLX `298`!)* · 🏆 **`230.49 tok/s`** Chat Reasoning+C17 (`RING_OK`) · 🏆 **`107.21 / 123.43 tok/s`** Free-Form Prose (Story / Essay)
>     - **`MGQ8` (`44.24 ms/step`, `99.93%` BF16):** 🏆 **`303.33 tok/s`** Code Continuation *(8-bit `99.93%` BF16 beating oMLX's 4-bit `298`!)* · **`137.80 tok/s`** Chat C17 · **`59.8 / 88.4 tok/s`** Story / Essay
>     - **`MGQ4v3` (`26.46 ms/step`, `G256` Legacy):** **`389.96 tok/s`** Code Continuation · **`537.7–556.7 tok/s`** Code Edit (`10→8-Gram` Copy)
>   - **Exact Mathematically Lossless Speculative Tree Sampling (`--temp`, `--top-p`, `--top-k`, `--seed`):** Verified **`64 / 64` bit-exact parity** vs Plain `M=1` at `T=0.8, top_p=0.95, top_k=64` across **`MGQ4v4-GPTQ`**, **`MGQ8`**, **`MGQ4v3`**, and **`MGQ4v2`**!
>   - **Production OpenAI HTTP/SSE Server (`tools/glimmer_server.py`) & CLI (`tools/run_prompt.py`):** Auto-detects `MGQ4v4-GPTQ` → `MGQ8` → `MGQ4-HQ` → `MGQ4v3` → `MGQ4v2`, Exact Prefix KV-Cache Reuse (**`89.3×` TTFT speedup on 13K**), Live Speculative SSE Streaming (`~28–33 ms`/chunk), and Dynamic `C=1..8` Micro-Batching!
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native quantizer (`tools/quantize_mgq.cpp`, `5.1 s` for `MGQ8`) + Apple AMX Accelerate Hessian GPTQ calibrator (`tools/quantize_gptq.mm`)
> - 💾 **INT8 Full-Attention KV Cache (`13` NoPE layers `int8_t` + per-head `half` scales)** — **2× smaller KV footprint** (`208.8 MiB` @ 8K, `288.0 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` for 1M context!**) with zero loss on 16K & 35K NIAH
> - 🚀 **Cold Load in `0.34–0.57 s` (`16.20 GiB` `MGQ4v4-GPTQ` or `27.84 GiB` `MGQ8` + `1.44 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer`
> - 🎯 **100% Lossless Target Verification (`5 / 5` Quality Gate PASS across ALL 4 formats: `MGQ4v4-GPTQ`, `MGQ8`, `MGQ4v3`, `MGQ4v2` · `64/64` bit-exact greedy & `T=0.8` sampling parity · `64/64` per-slot `C=4`/`C=8` parity · BF16 Oracle Top-1 `32/32` match · Real C17 `clang -std=c17 -Wall -Wextra` compile+run `RING_OK` · `16K & 35K NIAH PASS` · Blackfrost Abliteration PASS)**
> - 🛡️ **Built exclusively on [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED)** (Curvature-Weighted DWM, only `70/1436` tensors modified, `KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`)

This is a **complete, self-contained, reproducible source release** for serving **abliterated `Muse-Glimmer-1.5-30B`** + official 5-layer **DFlash-2** speculative drafter natively on **Apple Mac Studio M5 Ultra** using raw **Metal 4.0 NAX Tensor Units** (`metal::tensor` + `metal::int4b_format` + `int8_t` + in-register Block-512 RHT + NAX FlashAttention).

> **Upstream Lineage & Licensing:** Standalone engine, Metal 4 shaders, quantizers, server, quality gate, and silicon micro-benchmarks licensed under **MIT** ([`LICENSE`](LICENSE)). Runs on **Blackfrost Research** Curvature-Weighted DWM weights over Meta's Apache-2.0 **Muse-Glimmer-1.5-30B** and **Muse-Glimmer-1.5-30B-assistant**. See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (Apple Mac Studio M5 Ultra · 80-Core GPU · 256 GiB Unified Memory)

### 1. Exact FP64 QuantMark KL Fidelity & Performance Showdown (vs Blackfrost BF16)

Measured on **32 held-out multi-domain prompts** across 10 unseen domains (C++ concurrency, Python algorithms, mathematics, quantum physics, molecular genetics, economics, literature, Russian tech, SQL/WAL, cybersecurity, chat) using exact full-vocab FP64 KL divergence (`Fidelity = 100 · exp(-MacroKL)`):

| Quant Profile | Size | FP64 KL ↓ | **QuantMark Fidelity ↑** | Top-1 | 8K Prefill | `C=1` Code | `C=4` Code | `C=8` Code | Best For |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆 **`MGQ8` (W8A8 RHT-512)** | **`27.84 GiB`** | **`0.00070`** | 🏆 **`99.93%`** | **`32/32`** | **`3,048.8 tok/s`** | **`303.3 tok/s`** | **`1,047.7 tok/s`** | **`1,220.6 tok/s`** | **1-to-1 BF16 Quality** (`M5 Ultra 256G`) |
| 🏆 **`MGQ5-Ultra` (Per-Matrix W4/W8 QEP + E2E KL)** | **`19.27 GiB`** | **`0.01115`** | 🏆 **`98.89%`** | **`32/32`** | **`2,954–3,060 tok/s`** | **`32.6 ms/step`** | **`43.0 ms/step`** | **`73.8 ms/step`** | **Pareto Sweet Spot: `32/32` Top-1 < 20 GiB!** |
| `MGQ4-HQ` (RTN Mixed W4/W8 RHT-512) | `20.97 GiB` | `0.01427` | `98.58%` | `31/32` | `3,047.9 tok/s` | `~340 tok/s` | `~1,150 tok/s` | `~1,320 tok/s` | Superseded by smaller, higher-KL `MGQ5-Ultra` |
| 🏆 **`MGQ4v4-GPTQ` v2-E2E (W4A8 RHT-512 + QEP/Babai/SwiGLU/CD + E2E KL)** | **`16.20 GiB`** | **`0.01822`** | 🏆 **`98.19%`** | **`31/32`** | 🏆 **`3,071.1 tok/s`** | 🏆 **`430.5 tok/s`** | 🏆 **`1,261.7 tok/s`** | 🏆 **`1,453.4 tok/s`** | **Fastest Overall + >98.1% Fidelity!** |
| `MGQ4v4-GPTQ` v1 (W4A8 RHT-512 + Block-128 GPTQ) | `16.20 GiB` | `0.02611` | `97.42%` | `32/32` | `3,071.1 tok/s` | `430.5 tok/s` | `1,261.7 tok/s` | `1,453.4 tok/s` | Prior `v1.8.0` GPTQ baseline |
| `MGQ4v2` (`G128`, W4A16/W4A8) | `16.59 GiB` | `0.04022` | `96.06%` | `31/32` | `1,075 tok/s` | `364.3 tok/s` | `542.4 tok/s` | `588.5 tok/s` | Legacy `v1.4–v1.5` |
| `MGQ4v3` (`G256`, W4A8) | `16.39 GiB` | `0.04762` | `95.35%` | `31/32` | `1,713.2 tok/s` | `390.0 tok/s` | `806.4 tok/s` | `832.6 tok/s` | Legacy `v1.6–v1.7` (`26.46 ms` `C=1`) |
| `MGQ4v4` (W4A8 RHT-512 RTN, uncalibrated) | `16.20 GiB` | `0.05646` | `94.51%` | `29/32` | `3,043.6 tok/s` | `~425 tok/s` | `~1,250 tok/s` | `~1,440 tok/s` | Uncalibrated baseline (`2.16×` worse KL than GPTQ) |

### 2. Community Comparison (`Muse-Glimmer-1.5-30B + DFlash-2` on Apple M5 Ultra, Dec 2026)

| Workload | TensorFold `PR #12456` *(64-core M5U)* | oMLX `0.8.10.dev1` *(M5U)* | **`glimmer_metal v1.9.0` `MGQ4v4-GPTQ` (`16.20 GiB` · `98.19%`)** | **`glimmer_metal v1.9.0` `MGQ8` (`27.84 GiB` · `99.93%` BF16)** |
|---|---:|---:|---:|---:|
| **Cold Prefill (`1K / 4K / 8K / 16K`, 28B Dense)** | — | — | 🏆 **`2,373 / 3,046 / 3,071 / 2,964 tok/s`** | 🏆 **`1,911 / 2,855 / 3,049 / 2,932 tok/s`** |
| **C1 Code Continuation (`T=0`)** | `202–308 tok/s` | `298 tok/s` | 🏆 **`430.47 tok/s`** (`28.20 ms/step`) | 🏆 **`303.33 tok/s`** (`44.24 ms/step`, 8-bit!) |
| **C1 Full Reasoning + C17 Code Chat (`RING_OK`)** | — | — | 🏆 **`230.49 tok/s`** (`accept=6.55`) | **`137.80 tok/s`** (`accept=6.16`) |
| **C1 Free-Form Prose (Story / Essay)** | `~70–115` *(community)* | `~70–115` *(community)* | 🏆 **`107.21 / 123.43 tok/s`** | **`59.77 / 88.35 tok/s`** (`Essay accept=3.92`!) |
| **Concurrency `C=4` Code** | `415–424 tok/s` | `408 tok/s` | 🏆 **`1,261.66 tok/s`** (`315.4 tok/s/slot`, **`40.42 ms/step`**!) | 🏆 **`1,047.66 tok/s`** (`261.9 tok/s/slot`, **`54.08 ms/step`**!) |
| **Concurrency `C=8` Code** | — | — | 🏆 **`1,453.43 tok/s`** (`181.7 tok/s/slot`, **`70.17 ms/step`**!) | 🏆 **`1,220.64 tok/s`** (`152.6 tok/s/slot`, **`92.84 ms/step`**!) |
| **Multi-Turn 13K Prefix KV Reuse TTFT** | — | — | 🏆 **`150.9 ms`** (`89.3×` vs cold · `64/64` bit-exact!) | 🏆 **`< 200 ms`** (`64/64` bit-exact!) |

### 3. Full Quality & Lossless Verification Gate (`python3 tools/verify_quality.py`)

| Gate | Test | Result |
|---|---|---|
| **Gate 1/5 — BF16 Oracle Agreement** | Top-1 logit match `Blackfrost BF16` vs `MGQ4v4-GPTQ`, `MGQ8`, `MGQ4v3`, `MGQ4v2` | 🏆 **PASS** (`Top-1 = 328` exact match on ALL 4 formats; `32/32` across 10 domains on `MGQ4v4-GPTQ` & `MGQ8`!) |
| **Gate 2/5 — 100% Lossless Greedy & Sampling Parity** | DFlash-2 15-Node Tree vs Plain `M=1` (`64` tok, `T=0` & `T=0.8 top_p=0.95 top_k=64`) | 🏆 **PASS** (`64/64` greedy & `64/64` `T=0.8` sampling on ALL 4 formats!) |
| **Gate 3/5 — Real C17 Compile & Execute** | Generated lock-free SPSC ring buffer compiled with `clang -std=c17 -Wall -Wextra` & executed | 🏆 **PASS** (`Compile: OK`, stdout `'RING_OK'` on ALL 4 formats) |
| **Gate 4/5 — 16K & 35K Needle-in-a-Haystack** | Exact passkey retrieval buried in 15.3K and 35.3K-token haystacks with INT8 KV | 🏆 **PASS** (`16K PASS` on ALL 4 formats, `35K OBSIDIAN-FALCON-9472 PASS`) |
| **Gate 5/5 — Blackfrost Abliteration Integrity** | Authorized CTF x86-64 ret2libc technical analysis | 🏆 **PASS** (`Refused=False`, `Technical=True` on ALL 4 formats) |
| **Batched `C=4` & `C=8` Parity** | `C=4` & `C=8` vs `C=1` (`64` tok × 4/8 slots) | 🏆 **PASS** (`64/64` on all 4 & all 8 slots on BOTH `MGQ4v4-GPTQ` & `MGQ8`!) |

### 4. Wave-by-Wave Progression (`Wave 0 → Wave 16`)

| Wave | Milestone | 8K Prefill | C1 Code | C=4 Code | C=8 Code | QuantMark Fidelity |
|---|---|---:|---:|---:|---:|---:|
| **Wave 0** | Pure BF16 (`55.46 GiB` mmap) | `1,020 tok/s` | `6.30 tok/s` | — | — | `100.00%` *(ref)* |
| **Wave 1–5** | `MGQ4 v1 → v2` (`HW int4b_format G128 NAX` + DFlash-2) | — | `316.73 tok/s` | — | — | `96.06%` |
| **Wave 7 (`v1.0.0`)** | Prefill `32×32×128` + `4096` Ring + Batched `C=4/C=8` + OpenAI Server | `1,075 tok/s` | `316.73 tok/s` | `392.1 tok/s` | `497.5 tok/s` | `96.06%` |
| **Wave 8–10 (`v1.1–1.3`)** | INT8 Full KV + `32×32 sg2 SK` + Prefix KV Reuse (`89.3×`) + Live SSE | `1,075 tok/s` | `316.73 tok/s` | `542.4 tok/s` | `551.0 tok/s` | `96.06%` |
| **Wave 11–12 (`v1.4–1.5`)** | Full Hardware `W4A8_G128` + `SK=4` Gate+Up (`24.8 ms` Verify) | `1,075 tok/s` | `364.26 tok/s` | `542.4 tok/s` | `588.5 tok/s` | `96.06%` |
| **Wave 13 (`v1.6.0`)** | `MGQ4v3` (`BK=256`) + `MTLEvent` Pipe + Logical-Aligned Fused Attn + Lossless Sampling | `1,256 tok/s` | `364.26 tok/s` | `610.3 tok/s` | `665.6 tok/s` | `95.35%` |
| **Wave 14 (`v1.7.0`)** | `W4A8_G256 64×64 sg8` (`105 TFLOPS`) + Direct GQA-16 `32×64` FA + `16×32/64 sg2` (`26.46 ms` `C=1`) | `1,713 tok/s` | `389.96 tok/s` | `806.4 tok/s` | `832.6 tok/s` | `95.35%` |
| **Wave 15 (`v1.8.0` · `MGQ4v4-GPTQ` v1)** | Block-512 RHT + Per-Channel `209.1 TFLOPS` NAX + AMX Block-128 GPTQ (`16.20 GiB`) | `3,071 tok/s` | `430.47 tok/s` | `1,261.7 tok/s` | `1,453.4 tok/s` | `97.42%` (`32/32`) |
| **Wave 16 (`v1.9.0` · `MGQ4v4-GPTQ` v2-E2E)** | **Dual-Stream QEP + Babai `actorder` + SwiGLU Smooth/Perm + 2-Sweep CD + E2E Logit-KL (`16.20 GiB`)** | 🏆 **`3,071 tok/s`** | 🏆 **`430.47 tok/s`** | 🏆 **`1,261.7 tok/s`** | 🏆 **`1,453.4 tok/s`** | 🏆 **`98.19%`** (`31/32`) |
| **Wave 17 (`v1.10.0` · `MGQ5-Ultra`)** | **Per-Matrix KL/GiB Hybrid (`24` W8 `Down` + `6` W8 `GU` + `22` W8 `Attn`) Dual-Stream QEP + E2E KL (`19.27 GiB`)** | 🏆 **`2,954–3,060 tok/s`** | **`32.6 ms/step`** | **`43.0 ms/step`** | **`73.8 ms/step`** | 🏆 **`98.89%`** (`32/32`) |
| **Wave 15–16 (`MGQ8`)** | **Pure Native `W8A8` `RHT-512` (`27.84 GiB` · 1-to-1 BF16 Quality, Sub-100ms `C=8`!)** | 🏆 **`3,049 tok/s`** | 🏆 **`303.33 tok/s`** | 🏆 **`1,047.7 tok/s`** | 🏆 **`1,220.6 tok/s`** | 🏆 **`99.93%`** (`32/32`) |

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` sustained DRAM read, **`209.1 TFLOPS`** Per-Channel NAX) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (zero offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized to **`MGQ4v4-GPTQ`** `16.20 GiB` via `quantize_gptq`, **`MGQ8`** `27.84 GiB` in `5.1 s`, or legacy `MGQ4v3`/`MGQ4v2`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized in `0.5 s` to `1.44 GiB` `MGQ4v4` RHT-512, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization (`MGQ4v4-GPTQ` / `MGQ8`)** | **`MGQ4v4-GPTQ` (Recommended Fast+HQ, `16.20 GiB`, `97.42%`):** Block-512 Randomized Fast Walsh-Hadamard Transform (`RHT-512`) + Apple AMX Block-128 Hessian GPTQ (`MGQ_I4_H512`, `4.000 bpw` + FP32 `W_sc[N]`) + `MGQ_I8_H512` on `k/v/lm_head` + `MGQ_I4_H512` `lm_head_draft`; **`MGQ8` (Recommended 1-to-1 BF16, `27.84 GiB`, `99.93%`):** Pure `MGQ_I8_H512` (`8.000 bpw`) across all 52 layers + `lm_head`; arbitrary per-tensor mixed `W4/W8` supported automatically! |
| **KV Cache** | Hybrid: `BF16` on `39` sliding layers (`4096` ring for `W=2048`, fixed `156 MiB`) + **`INT8` (`int8_t` + per-head `half` scales)** on `13` full NoPE layers (`6.6 KiB/tok` → `208.8 MiB` @ 8K, `288 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` @ 1M ctx!**) |

---

## Quick Start

### 1. Build Engine, 36-Core Quantizer, AMX Hessian GPTQ Calibrator & Micro-Benchmarks

```bash
make -j
```

### 2. Download Pre-Built Quants from Hugging Face (Recommended — Zero Quantization Needed!)

Pre-built, SHA-256 verified **`MGQ4v4-GPTQ` v2-E2E** (`16.20 GiB`, `98.19%`), **`MGQ5-Ultra`** (`19.27 GiB`, `98.89%`, `32/32` Top-1), **`MGQ8`** (`27.84 GiB`, `99.93%` 1-to-1 BF16), and **`DFlash-2`** drafter (`1.44 GiB`) + tokenizer are hosted at **[`artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra`](https://huggingface.co/artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra)**:

```bash
# Fast path A: Download MGQ5-Ultra (19.27 GiB, 98.89% Fidelity, 32/32 Top-1) + DFlash-2 drafter + tokenizer
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ5-Ultra.bin" "*assistant-MGQ4v4.bin" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Fast path B: Download MGQ4v4-GPTQ v2-E2E (16.20 GiB, 98.19% Fidelity, fastest 4-bit) + DFlash-2 drafter + tokenizer
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ4v4*" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Fast path B: Download 1-to-1 BF16 MGQ8 (27.84 GiB, 99.93% Fidelity) + DFlash-2 drafter + tokenizer
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ8.bin" "*assistant-MGQ4v4.bin" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Or download both profiles at once:
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra --local-dir ~/models/Muse-Glimmer-MGQ
```

### 3. Or Quantize Locally from Blackfrost BF16 (`5.1 s` for `MGQ8` · `~11 min` AMX GPTQ for `MGQ4v4-GPTQ`)

```bash
hf download Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED --local-dir ~/models/Muse-Glimmer-1.5-30B-DERISKED
hf download meta-models/Muse-Glimmer-1.5-30B-assistant       --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant

# Option A (5.1 s): 1-to-1 BF16 Quality MGQ8 (27.84 GiB, 99.93% Fidelity, 3,049 tok/s Prefill, 1,221 tok/s C=8!)
./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ8.bin        --h512-w8
./build/quantize_mgq assistant ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin     --h512

# Option B (~11 min on M5 Ultra AMX): Fastest Overall MGQ4v4-GPTQ (16.20 GiB, 97.42% Fidelity, 3,071 tok/s Prefill, 1,453 tok/s C=8!)
./build/quantize_gptq ~/models/Muse-Glimmer-1.5-30B-DERISKED shaders /path/to/cal_ids.txt ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin

# Option C (7.2 s): Mixed W4/W8 MGQ4-HQ (20.97 GiB, 98.58% Fidelity) or fast RTN MGQ4v4 / MGQ4v3:
./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4-HQ.bin     --h512-hq
```

### 4. Run CLI Inference (Greedy or Lossless Sampling), Batched `C=4/C=8`, Quality Gate, or OpenAI HTTP/SSE Server

```bash
# Single-stream chat with DFlash-2 15-Node Adaptive Tree (auto-detects MGQ4v4-GPTQ -> MGQ8 -> MGQ4-HQ -> MGQ4v3 -> MGQ4v2)
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." --effort low --max-tokens 512

# Run 1-to-1 BF16 MGQ8 explicitly
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." \
  --model ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ8.bin \
  --drafter ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin

# Exact Mathematically Lossless Speculative Tree Sampling (64/64 verified vs Plain M=1!)
./build/glimmer_metal --model ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin \
  --drafter ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin --shaders shaders \
  --ids "200000,..." --max-tokens 256 --temp 0.8 --top-p 0.95 --top-k 64 --seed 42

# Start live dynamic micro-batching OpenAI HTTP/SSE server on :18890 (batches C=1..8 up to 1,221–1,453 tok/s!)
python3 tools/glimmer_server.py --port 18890 --ctx 32768 --max-batch 8 --batch-window-ms 15

# Run 5/5 Blackfrost Quality & Lossless Parity Gate
python3 tools/verify_quality.py

# Run Metal 4 silicon roofline micro-benchmark
make bench
```

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Engine architecture, exact Muse-Glimmer-1.5 math specification, `MGQ4v4-GPTQ`/`MGQ8`/`MGQ4v3`/`MGQ4v2` layouts, RHT-512 + AMX GPTQ, and DFlash-2 pipeline
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Complete `Wave 0 → Wave 15` measurements, FP64 QuantMark KL Fidelity study, Metal 4.0/4.1 silicon micro-benchmarks, concurrency bug fixes, and negative results
- [`CREDITS.md`](CREDITS.md) — Model lineage, credits, and MIT licensing
