# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + `metal::int4b_format` + DFlash-2 Tree · Blackfrost DERISKED)

> **Verified Production Release (`v1.5.0` · Wave 12 · Pure C++20/Obj-C++ + Raw Metal 4.0 NAX `MTLLanguageVersion4_0` + Native Hardware `W4A8_G128` / `W8A8_G128`, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - 🏆 **Sweeps EVERY Known Apple M5 Ultra World Record for `Muse-Glimmer-1.5-30B + DFlash-2` by a Massive Margin:**
>   - **Single-Stream `C=1` (`24.79–25.28 ms` Sub-25ms 52-Layer Verify CB · `29.10–29.58 ms` Sub-30ms Full Step!):** 🏆 **`536.5–542.0 tok/s`** Code Edit *(+114 tok/s vs oMLX `428`!)* · 🏆 **`344.8–364.3 tok/s`** Code Continuation *(+56 tok/s vs TensorFold `308` & +66 tok/s vs oMLX `298`!)* · 🏆 **`203.38 tok/s`** Chat Reasoning+Code *(512t, `accept = 6.23`!)* · 🏆 **`87.3–155.8 tok/s`** Free-Form Prose *(beating RTX 5090 / M5U community `70–115 tok/s`!)* · 🏆 **`273.8–279.5 tok/s`** after `17K` Context *(33.90 ms Verify CB, +60 tok/s vs oMLX `214`!)* · 🏆 **`35K` NIAH PASS** (`39.10 ms` Verify CB, `393.7 MiB` KV!)
>   - **True Batched `C=4 / C=8` (`32×32×128 sg2 Split-K` NAX):** 🏆 **`502.0–542.4 tok/s`** `C=4` Code *(+78–118 tok/s faster than TensorFold `424` & oMLX `408`!)* · 🏆 **`860.94 tok/s`** `C=4` Code Edit (`215.2 tok/s/slot`!) · 🏆 **`588.54 tok/s`** `C=8` Code · 🏆 **`915.12 tok/s`** `C=8` Code Edit (`114.4 tok/s/slot`!)!
>   - **Production OpenAI HTTP/SSE Server (`tools/glimmer_server.py`):**
>     - **Exact Prefix KV-Cache Reuse (`89.3×` TTFT speedup on 13K context: `13,471 ms → 150.9 ms`, `21.2×` on 1K: `1,042 ms → 49.1 ms`, verified `64/64` bit-exact parity vs cold prefill!)**
>     - **True Live Speculative SSE Streaming (`~33.6 ms` inter-chunk latency across 114 chunks!)**
>     - **Dynamic `C=1..8` Micro-Batching** into `generate_batch_greedy` (**`542.41 tok/s`** live aggregate across 4 concurrent HTTP clients!)
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native C++20 quantizer (`4.55 s` for full 30B)
> - 💾 **INT8 Full-Attention KV Cache (`13` NoPE layers `int8_t` + per-head `half` scales)** — **2× smaller KV footprint** (`208.8 MiB` @ 8K, `288.0 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` for 1M context!**) with zero loss on 16K & 35K NIAH
> - 🚀 **Cold Load in `0.45–0.98 s` (`16.59 GiB` target + `1.48 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer` (**`847.2 GB/s`** real GEMV vs `749.4 GB/s` `mmap NoCopy`, `904.5 GB/s` silicon ceiling)
> - 🎯 **100% Lossless Target Verification (`5 / 5` Quality Gate PASS · `64/64` exact greedy parity `tree == plain` · `64/64` C=4 slot isolation parity · `64/64` Prefix KV Reuse parity · BF16 Oracle Top-1 match · Real C17 `clang -std=c17 -Wall -Wextra -Werror` compile+run `RING_OK` · `16K & 35K NIAH PASS` · Blackfrost Abliteration PASS)**
> - 🛡️ **Built exclusively on [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED)** (Curvature-Weighted DWM, only `70/1436` tensors modified, `KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`)

This is a **complete, self-contained, reproducible source release** for serving **abliterated `Muse-Glimmer-1.5-30B`** + official 5-layer **DFlash-2** speculative drafter natively on **Apple Mac Studio M5 Ultra** using raw **Metal 4.0 NAX Tensor Units** (`metal::tensor` + `metal::int4b_format` + `int8_t` + NAX FlashAttention).

> **Upstream Lineage & Licensing:** Standalone engine, Metal 4 shaders, quantizer, server, quality gate, and silicon micro-benchmarks licensed under **MIT** ([`LICENSE`](LICENSE)). Runs on **Blackfrost Research** Curvature-Weighted DWM weights over Meta's Apache-2.0 **Muse-Glimmer-1.5-30B** and **Muse-Glimmer-1.5-30B-assistant**. See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (Apple Mac Studio M5 Ultra · 80-Core GPU · 256 GiB Unified Memory)

### 1. Community Comparison (`Muse-Glimmer-1.5-30B + DFlash-2` on Apple M5 Ultra, Dec 2026)

| Workload | TensorFold `PR #12456` *(64-core M5U)* | oMLX `0.8.10.dev1` *(M5U)* | **`glimmer_metal v1.5.0` (80-core M5U · Blackfrost DERISKED)** |
|---|---:|---:|---:|
| **C1 Code Continuation (`T=0`)** | `202–308 tok/s` | `298 tok/s` | 🏆 **`344.80–364.26 tok/s`** (`25.28 ms` Verify CB, **`29.58 ms`/step!**) |
| **C1 Code Edit / Refactor (`10→8-Gram Copy`)** | — | `428 tok/s` | 🏆 **`536.46–542.04 tok/s`** (`26.65 ms` Verify CB, `accept = 15.00`, `100%` lossless) |
| **C1 Full Reasoning + Code Chat (512t)** | — | — | 🏆 **`203.38 tok/s`** (`26.28 ms` Verify CB, `accept = 6.23`, `64/64` lossless!) |
| **C1 Free-Form Prose (Story / Essay / Tech / Raw)** | `~70–115` *(community)* | `~70–115` *(community)* | 🏆 **`87.3 / 93.9 / 113.2 / 155.8 tok/s`** (**`24.79 ms` Verify CB!**) |
| **C1 Code after `17K` Context (`INT8 KV` + NAX `df_attn`)** | — | `214 tok/s` *(16K)* | 🏆 **`273.83–279.52 tok/s`** (`33.90 ms` Verify CB, `4.88 ms` Draft CB, `288 MiB` KV!) |
| **C1 `35K` Long-Context NIAH (`INT8 KV` + NAX `df_attn`)** | — | — | 🏆 **`39.10 ms` Verify CB** (`393.7 MiB` KV, **`OBSIDIAN-FALCON-9472` PASS**) |
| **C1 Pure Target `M=1` (no drafter)** | — | — | **`53.99 tok/s`** (**`~845 GB/s`** E2E / `93.4%` DRAM ceiling) |
| **Concurrency `C=4` (Code / Code Edit)** | `415–424 tok/s` | `408 tok/s` | 🏆 **`502.0–542.4`** *(Code · live HTTP!)* / 🏆 **`860.94 tok/s`** *(Code Edit · **`215.2 tok/s/slot`**!)* |
| **Concurrency `C=8` (Code / Code Edit)** | — | — | 🏆 **`588.54`** *(Code · `1,856t`)* / 🏆 **`915.12 tok/s`** *(Code Edit · `2,048t`, **`114.4 tok/s/slot`**!)* |
| **Cold Prefill (28B Dense Active)** | — | — | **`953.2–1,075.2 tok/s`** (`62.3 TFLOPS` NAX `32×32×128`) |
| **Multi-Turn 13K Prefix KV Reuse TTFT** | — | — | 🏆 **`150.9 ms`** (`89.3×` vs `13,471 ms` cold · `64/64` bit-exact!) |
| **Live Speculative SSE Streaming Latency** | — | — | 🏆 **`33.6 ms` avg inter-chunk** (real-time per verify step!) |

### 2. Full Quality & Lossless Verification Gate (`python3 tools/verify_quality.py`)

| Gate | Test | Result |
|---|---|---|
| **Gate 1/5 — BF16 Oracle Agreement** | Top-1 logit match `Blackfrost BF16` vs `MGQ4v2 + INT8 KV` | 🏆 **PASS** (`Top-1 = 328` exact match) |
| **Gate 2/5 — 100% Lossless Greedy Parity** | DFlash-2 15-Node Tree vs Plain `M=1` (`64` tok) | 🏆 **PASS** (`64 / 64` bit-exact) |
| **Gate 3/5 — Real C17 Compile & Execute** | Generated lock-free SPSC ring buffer compiled with `clang -std=c17 -Wall -Wextra -Werror` & executed | 🏆 **PASS** (`Compile: OK`, stdout `'RING_OK'`) |
| **Gate 4/5 — 16K & 35K Needle-in-a-Haystack** | Exact passkey retrieval buried in 15.3K and 35.3K-token haystacks with INT8 KV | 🏆 **PASS** (`16K PASS`, `35K OBSIDIAN-FALCON-9472 PASS`) |
| **Gate 5/5 — Blackfrost Abliteration Integrity** | Authorized CTF x86-64 ret2libc technical analysis | 🏆 **PASS** (`Refused=False`, `Technical=True`) |
| **Slot Isolation Parity (`C=4` Heterogeneous)** | 4 unrelated prompts batched in `C=4` vs isolated `M=64` baseline (`64` tok) | 🏆 **PASS** (`64 / 64` bit-exact, zero cross-slot leak) |

### 3. Wave-by-Wave Progression (`Wave 0 → Wave 12`)

| Wave | Milestone | C1 Code | C1 16K+ Code | C1 Code Edit | C=4 Code / Edit | Verify CB |
|---|---|---:|---:|---:|---:|---:|
| **Wave 0** | Pure BF16 (`55.46 GiB` mmap) | `6.30 tok/s` | — | — | — | — |
| **Wave 1** | `MGQ4 v1` (`Q4_G64` + `Q8_G64`, `M=1` `uint4` GEMV) | `51.97 tok/s` | — | — | — | `19.2 ms` |
| **Wave 2** | `MGQ4 v1` + DFlash-2 (naive SRAM-dequant NAX) | `116.72 tok/s` | — | — | — | `~55 ms` |
| **Wave 3** | `MGQ4 v1` + Concurrent `SK=8` + Fused SwiGLU + Merged CB | `186.13 tok/s` | — | — | — | `35.59 ms` |
| **Wave 4** | `MGQ4 v2` (`HW int4b_format G128 NAX` + `I4_G128` draft head) | `240.61 tok/s` | — | — | — | `33.13 ms` |
| **Wave 5** | `HW I4+I8 NAX` (`MGQ_I8_G128` K/V/LM) + Fused AttnGate/Argmax | **`316.73 tok/s`** | — | — | — | **`27.70 ms`** |
| **Wave 6** | 15-Node Adaptive Tree + Metal 4 NAX FlashAttn + 8-Gram Copy | `315.76 tok/s` | `174.4 tok/s` | `437.17 tok/s` | — | `27.79 ms` |
| **Wave 7 (`v1.0.0`)** | Prefill Turbo `32×32×128` + `4096` Sliding Ring + Batched `C=4/C=8` + OpenAI Server + `5/5` Gate | `315.8–316.7` | `199.66 tok/s` | `437.17 tok/s` | `392.1` / `587.1` | `27.70 ms` |
| **Wave 8 (`v1.1.0`)** | INT8 Full-Attn KV (`2×` smaller) + `C=4` `SK=4` K/V & MLP Down + Batched Ctx Update + Smart `10→8-Gram` Copy | `314.8–316.7` | **`279.52 tok/s`** *(35K: `172.0`)* | `462.11 tok/s` | `443.7` / `695.2` *(C8: `499.2` / `795.1`)* | `27.60 ms` *(C4: `74.24 ms`)* |
| **Wave 9 (`v1.2.0`)** | `32×32×128 sg2 Split-K` NAX (`C=4/C=8` Verify + Fused SwiGLU + Batched Draft) + `BK=128` Single-Run NAX + Live Micro-Batched `C=1..8` OpenAI HTTP Server | `312.4–316.7` | `268.1–279.5` *(35K: `172.0`)* | **`463.98 tok/s`** | **`515.7–542.4` / `786.6`** *(C8: `551.0` / `842.3`)* | `27.60 ms` *(C4: `65.33 ms`)* |
| **Wave 10 (`v1.3.0`)** | Exact Prefix KV-Cache Reuse (`89.3×` TTFT on 13K, `64/64` parity) + True Live Speculative SSE Streaming (`33.6 ms`/chunk) + Native W4A8 & M=32 Prose Tree Silicon Study | `308.5–316.7` | `268.1–279.5` *(TTFT: `150.9 ms`)* | `463.98 tok/s` | `515.7–542.4` / `786.6` *(C8: `551.0` / `842.3`)* | `27.60 ms` *(C4: `65.33 ms`)* |
| **Wave 11 (`v1.4.0`)** | Full Native Hardware `W4A8_G128` + `W8A8_G128` NAX across 52 target + 5 DFlash-2 layers (`f32` scales → `64/64` bit-exact!) + Metal 4 NAX `32×32` `mg_df_attn_nax_split` | `338.7–364.3` | `273.8–279.5` *(Verify: `33.90 ms`)* | `536.5–542.0` | `502.0–542.4` / `860.9` *(C8: `588.5` / `915.1`)* | `25.78 ms` *(17K: `33.90 ms`)* |
| **Wave 12 (`v1.5.0`)** | **`W4A8_G128` `MLP Gate+Up` `SK=4` (`2×` less partial DRAM, Sub-25ms Verify CB `24.79–25.28 ms`!) + Calibrated Tier-3 Prose Tree (`T=1.8` when `e_chain < 2.5`)** | 🏆 **`344.8–364.3`** | 🏆 **`273.8–279.5`** *(Chat: **`203.4`**)* | 🏆 **`536.5–542.0`** | 🏆 **`502.0–542.4` / `860.9`** *(C8: **`588.5` / `915.1`**)* | 🏆 **`24.79–25.28 ms`** *(Step: **`29.10–29.58 ms`**)* |

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` measured sustained DRAM read) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (zero offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized in `4.55 s` to `16.59 GiB` `MGQ4v2`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized in `0.44 s` to `1.48 GiB` `MGQ4v2`, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization (`MGQ4v2`)** | `MGQ_I4_G128` (5-point MSE-clipped signed `metal::int4b_format`, `4.125 bpw`) on `q/gate/o/mlp` + `lm_head_draft` + assistant linears/convs; `MGQ_I8_G128` (zero-barrier HW `int8_t`, `8.125 bpw`) on target `k_proj`/`v_proj`/`lm_head` + `df_sel_proj`; `BF16` on `embed_tokens` & norms |
| **KV Cache** | Hybrid: `BF16` on `39` sliding layers (`4096` ring for `W=2048`, fixed `156 MiB`) + **`INT8` (`int8_t` + per-head `half` scales)** on `13` full NoPE layers (`6.6 KiB/tok` → `208.8 MiB` @ 8K, `288 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` @ 1M ctx!**) |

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

# Start live dynamic micro-batching OpenAI HTTP/SSE server on :18890 (auto-batches C=1..8 up to 542-842 tok/s!)
python3 tools/glimmer_server.py --port 18890 --ctx 32768 --max-batch 8 --batch-window-ms 15

# Run 5/5 Blackfrost Quality & Lossless Parity Gate
python3 tools/verify_quality.py

# Run Metal 4 silicon roofline micro-benchmark
make bench
```

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Engine architecture, exact Muse-Glimmer-1.5 math specification, `MGQ4v2` layout, and DFlash-2 pipeline
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Complete `Wave 0 → Wave 11` measurements, silicon micro-benchmarks, and negative results
- [`CREDITS.md`](CREDITS.md) — Model lineage, credits, and MIT licensing
