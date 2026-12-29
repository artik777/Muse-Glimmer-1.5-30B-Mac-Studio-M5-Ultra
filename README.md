# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + `metal::int4b_format` + DFlash-2 Tree · Blackfrost DERISKED)

> **Verified Production Release (`v1.0.0` · Wave 7 · Pure C++20/Obj-C++ + Raw Metal 4.0 NAX `MTLLanguageVersion4_0`, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native C++20 quantizer (`4.55 s` for full 30B) + zero-cold-start OpenAI HTTP/SSE server (`tools/glimmer_server.py`)
> - 🚀 **Cold Load in `0.45–0.98 s` (`16.59 GiB` target + `1.48 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer` (**`847.2 GB/s`** real GEMV vs `749.4 GB/s` `mmap NoCopy`, `904.5 GB/s` silicon ceiling)
> - 🎯 **100% Lossless Target Verification (`5 / 5` Quality Gate PASS · `64/64` exact greedy parity `tree == plain` · `64/64` C=4 slot isolation parity · BF16 Oracle Top-1 match · Real C17 `clang -std=c17 -Wall -Wextra` compile+run `RING_OK` · `16K NIAH PASS` · Blackfrost Abliteration PASS)**
> - 🔥 **Single-Stream `C=1` Speed (80-core M5 Ultra):** 🏆 **`437.17 tok/s`** C17 Code Edit DIRECT *(beats oMLX `428 tok/s`!)* · 🏆 **`316.73 tok/s`** C17 Code Continuation *(beats TensorFold `308` & oMLX `298`!)* · 🏆 **`199.66 tok/s`** Code after `15.2K` Context · 🏆 **`181.22 tok/s`** Full Reasoning + C17 Code Chat (`accept = 6.01`) · **`53.99 tok/s`** pure target `M=1` no-drafter (**`~845 GB/s`** E2E!)
> - 🔥 **True Batched Multi-Slot Concurrency (Shared 16.59 GiB Weight Pass + Batched DFlash-2 Draft):** 🏆 **`587.11 tok/s`** `C=4` Code Edit (`146.8 tok/s/slot`) · 🏆 **`497.46 tok/s`** `C=8` Code Continuation *(beats TensorFold `424` & oMLX `408`!)* · 🏆 **`739.39 tok/s`** `C=8` Code Edit (`2,048` tok in `2.77 s`!) · **`1,075.2 tok/s`** Cold Prefill (`32×32×128 sg2` NAX @ `62.3 TFLOPS`)
> - 🛡️ **Built exclusively on [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED)** (Curvature-Weighted DWM, only `70/1436` tensors modified, `KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`)

This is a **complete, self-contained, reproducible source release** for serving **abliterated `Muse-Glimmer-1.5-30B`** + official 5-layer **DFlash-2** speculative drafter natively on **Apple Mac Studio M5 Ultra** using raw **Metal 4.0 NAX Tensor Units** (`metal::tensor` + `metal::int4b_format` + `int8_t` + NAX FlashAttention).

> **Upstream Lineage & Licensing:** Standalone engine, Metal 4 shaders, quantizer, server, quality gate, and silicon micro-benchmarks licensed under **MIT** ([`LICENSE`](LICENSE)). Runs on **Blackfrost Research** Curvature-Weighted DWM weights over Meta's Apache-2.0 **Muse-Glimmer-1.5-30B** and **Muse-Glimmer-1.5-30B-assistant**. See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (Apple Mac Studio M5 Ultra · 80-Core GPU · 256 GiB Unified Memory)

### 1. Community Comparison (`Muse-Glimmer-1.5-30B + DFlash-2` on Apple M5 Ultra, Dec 2026)

| Workload | TensorFold `PR #12456` *(64-core M5U)* | oMLX `0.8.10.dev1` *(M5U)* | **`glimmer_metal v1.0.0` (80-core M5U · Blackfrost DERISKED)** |
|---|---:|---:|---:|
| **C1 Code Continuation (`T=0`)** | `202–308 tok/s` | `298 tok/s` | 🏆 **`315.76–316.73 tok/s`** |
| **C1 Code Edit / Refactor (`Prompt-Copy`)** | — | `428 tok/s` | 🏆 **`437.17 tok/s`** (`100%` lossless) |
| **C1 Full Reasoning + Code Chat (512t)** | — | — | 🏆 **`181.22 tok/s`** (`accept = 6.01`, `64/64` lossless) |
| **C1 Code after `15.2K` Context** | — | `214 tok/s` | **`199.66 tok/s`** (`16K NIAH PASS`, `35.11 ms` Verify CB) |
| **C1 Pure Target `M=1` (no drafter)** | — | — | **`53.99 tok/s`** (**`~845 GB/s`** E2E / `93.4%` DRAM ceiling) |
| **Concurrency `C=4` (Code / Code Edit)** | `415–424 tok/s` | `408 tok/s` | **`392.08`** *(Code)* / 🏆 **`587.11 tok/s`** *(Code Edit · `64/64` isolation)* |
| **Concurrency `C=8` (Code / Code Edit)** | — | — | 🏆 **`497.46`** *(Code)* / 🏆 **`739.39 tok/s`** *(Code Edit · `2048t`)* |
| **Cold Prefill (28B Dense Active)** | — | — | **`963.6–1,075.2 tok/s`** (`62.3 TFLOPS` NAX `32×32×128`) |

### 2. Full Quality & Lossless Verification Gate (`python3 tools/verify_quality.py`)

| Gate | Test | Result |
|---|---|---|
| **Gate 1/5 — BF16 Oracle Agreement** | Top-1 logit match `Blackfrost BF16` vs `MGQ4v2` | 🏆 **PASS** (`Top-1 = 328` exact match) |
| **Gate 2/5 — 100% Lossless Greedy Parity** | DFlash-2 15-Node Tree vs Plain `M=1` (`64` tok) | 🏆 **PASS** (`64 / 64` bit-exact) |
| **Gate 3/5 — Real C17 Compile & Execute** | Generated lock-free SPSC ring buffer compiled with `clang -std=c17 -O2 -Wall -Wextra` & executed | 🏆 **PASS** (`Compile: OK`, stdout `'RING_OK'`) |
| **Gate 4/5 — 16K Needle-in-a-Haystack** | Exact passkey retrieval buried in 15.3K-token log | 🏆 **PASS** (`M5-ULTRA-BLACKFROST-7719` retrieved) |
| **Gate 5/5 — Blackfrost Abliteration Integrity** | Authorized CTF x86-64 ret2libc technical analysis | 🏆 **PASS** (`Refused=False`, `Technical=True`) |
| **Slot Isolation Parity (`C=4` Mixed & Identical)** | Batched `C=4` Slot 0 vs Solo `C=1` (`64` tok) | 🏆 **PASS** (`64 / 64` bit-exact) |

### 3. Wave-by-Wave Progression (`Wave 0 → Wave 7`)

| Wave | Milestone | C1 Code | C1 Chat (512t) | C1 Code Edit | Verify CB | Draft+Ctx CB |
|---|---|---:|---:|---:|---:|---:|
| **Wave 0** | Pure BF16 (`55.46 GiB` mmap) | `6.30 tok/s` | — | — | — | — |
| **Wave 1** | `MGQ4 v1` (`Q4_G64` + `Q8_G64`, `M=1` `uint4` GEMV) | `51.97 tok/s` | — | — | `19.2 ms` | — |
| **Wave 2** | `MGQ4 v1` + DFlash-2 (naive SRAM-dequant NAX) | `116.72 tok/s` | — | — | `~55 ms` | `~9 ms` |
| **Wave 3** | `MGQ4 v1` + Concurrent `SK=8` + Fused SwiGLU + Merged CB | `186.13 tok/s` | `72.48 tok/s` | — | `35.59 ms` | `7.21 ms` |
| **Wave 4** | `MGQ4 v2` (`HW int4b_format G128 NAX` + `I4_G128` draft head) | `240.61 tok/s` | `84.76 tok/s` | — | `33.13 ms` | `4.71 ms` |
| **Wave 5** | `HW I4+I8 NAX` (`MGQ_I8_G128` K/V/LM) + Fused AttnGate/Argmax | **`316.73 tok/s`** | `155.83 tok/s` | — | **`27.70 ms`** | `4.50 ms` |
| **Wave 6** | 15-Node Adaptive Tree + Metal 4 NAX FlashAttn + 8-Gram Copy | `315.76 tok/s` | **`181.22 tok/s`** | **`437.17 tok/s`** | `27.79 ms` | `1.66–4.50 ms` |
| **Wave 7 (`v1.0.0`)** | **Prefill Turbo `32×32×128` + `4096` Sliding Ring Fix + Batched `C=4/C=8` + OpenAI Server + `5/5` Gate** | **`315.8–316.7`** *(16K: **`199.7`**)* | **`181.22 tok/s`** | **`437.17 tok/s`** *(C4: **`587.1`**, C8: **`739.4`**)* | **`27.70 ms`** | **`1.66–4.50 ms`** |

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` measured sustained DRAM read) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (zero offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized in `4.55 s` to `16.59 GiB` `MGQ4v2`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized in `0.44 s` to `1.48 GiB` `MGQ4v2`, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization (`MGQ4v2`)** | `MGQ_I4_G128` (5-point MSE-clipped signed `metal::int4b_format`, `4.125 bpw`) on `q/gate/o/mlp` + `lm_head_draft` + assistant linears/convs; `MGQ_I8_G128` (zero-barrier HW `int8_t`, `8.125 bpw`) on target `k_proj`/`v_proj`/`lm_head` + `df_sel_proj`; `BF16` on `embed_tokens` & norms |
| **KV Cache** | `BF16` (`39` sliding layers with `4096` ring for `W=2048` + `13` full NoPE layers) |

---

## Quick Start

### 1. Build Engine, 36-Core Quantizer & Silicon Micro-Benchmarks

```bash
make -j
```

### 2. Download Weights (Blackfrost DERISKED + DFlash-2 Assistant)

```bash
hf download Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED --local-dir ~/models/Muse-Glimmer-1.5-30B-DERISKED
hf download meta-models/Muse-Glimmer-1.5-30B-assistant       --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant
```

### 3. Quantize to `MGQ4v2` (`~5.0 s` Total on M5 Ultra)

```bash
./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin
./build/quantize_mgq assistant ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v2.bin
```

### 4. Run CLI Inference, Batched `C=4/C=8`, Quality Gate, or OpenAI HTTP/SSE Server

```bash
# Single-stream chat with DFlash-2 15-Node Adaptive Tree
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." --effort low --max-tokens 512

# Start zero-cold-start OpenAI-compatible HTTP/SSE server on :18890
python3 tools/glimmer_server.py --port 18890 --ctx 32768

# Run 5/5 Blackfrost Quality & Lossless Parity Gate
python3 tools/verify_quality.py

# Run Metal 4 silicon roofline micro-benchmark
make bench
```

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Engine architecture, exact Muse-Glimmer-1.5 math specification, `MGQ4v2` layout, and DFlash-2 pipeline
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Complete `Wave 0 → Wave 7` measurements, silicon micro-benchmarks, and negative results
- [`CREDITS.md`](CREDITS.md) — Model lineage, credits, and MIT licensing
