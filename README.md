# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + `metal::int4b_format` + DFlash-2 Tree · Blackfrost DERISKED)

> **Verified Production Release (`v1.7.0` · Wave 14 · Pure C++20/Obj-C++ + Raw Metal 4.0 NAX `MTLLanguageVersion4_0` + `MGQ4v3` `W4A8_G256` Turbo Prefill & Direct-Device GQA-16 `32×64` FlashAttention + `64×64×256 sg8` Batched `C=4/C=8` + `16×32`/`16×64 sg2` Sub-26.5ms `C=1`, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - 🏆 **Shatters `1,100+ tok/s` Batched Decode & `1,700+ tok/s` 28B Dense Prefill on a Single Mac Studio M5 Ultra:**
>   - **Single-Stream `C=1` (`22.51 ms` Verify GPU · `3.56–3.62 ms` Draft+Ctx GPU · `26.46 ms` Total/Step with Zero-Bubble `MTLEvent` Pipelining!):** 🏆 **`537.7–556.7 tok/s`** Code Edit *(+128 tok/s vs oMLX `428`!)* · 🏆 **`389.96 tok/s`** Code Continuation *(+82 tok/s vs TensorFold `308` & +92 tok/s vs oMLX `298`!)* · 🏆 **`219.1–261.7 tok/s`** Chat Reasoning+C17 Code (`RING_OK`) · 🏆 **`93.9–132.0 tok/s`** Free-Form Prose (Story / Essay / Tech) · 🏆 **`30.8–31.7 ms` Verify GPU & `4.01 ms` Draft+Ctx GPU @ `16K–18K` Context** (`288 MiB` KV!) · 🏆 **`35K` NIAH PASS** (`393.7 MiB` KV!)
>   - **True Batched `C=4 / C=8` (`W4A8_G256` `64×64×256 sg8` Double-Buffered TG Scales + Fused `mg_sk_reduce_post_add_pre_i8_g256` + `W4A8_G256` Batched DFlash-2):** 🏆 **`806.37 tok/s`** `C=4` Code (`201.6 tok/s/slot`, **`52.70 ms/step`**, **`1.90×` TensorFold `424` & `1.98×` oMLX `408`**!) · 🏆 **`977.6–1,036.5 tok/s`** `C=4` Code Edit (`244.4–259.1 tok/s/slot`, **`> 1,000 tok/s` at just `C=4`**!) · 🏆 **`832.63 tok/s`** `C=8` Code (`104.1 tok/s/slot`, **sub-100ms `97.99 ms/step`**!) · 🏆 **`1,036.0–1,118.3 tok/s`** `C=8` Code Edit (`129.5–139.8 tok/s/slot`, **`97.58 ms/step`**!)
>   - **Turbo `W4A8_G256` + Direct-Device GQA-16 `32×64` NAX FlashAttention Prefill (`max_batch = 2048`):** 🏆 **`1,510.7 tok/s`** @ 1K (`1.01 s` TTFT) · 🏆 **`1,683.5 tok/s`** @ 4K (`2.70 s` TTFT) · 🏆 **`1,713.2 tok/s`** @ 8K (`5.30 s` TTFT) · 🏆 **`1,665.1–1,676.2 tok/s`** @ 16K–18K (`10.65 s` TTFT, **`+51.6%` vs `v1.6.0`**!)
>   - **Exact Mathematically Lossless Speculative Tree Sampling (`--temp`, `--top-p`, `--top-k`, `--seed`):** Verified **`64 / 64` bit-exact parity** vs Plain `M=1` at `T=0.8, top_p=0.95, top_k=64` on BOTH `MGQ4v3` and `MGQ4v2`!
>   - **Production OpenAI HTTP/SSE Server (`tools/glimmer_server.py`) & CLI (`tools/run_prompt.py`):** Auto-detects `MGQ4v3` (with seamless `MGQ4v2` fallback), Exact Prefix KV-Cache Reuse (**`89.3×` TTFT speedup on 13K**: `13,471 → 150.9 ms`), True Live Speculative SSE Streaming (`~26–33 ms`/chunk), and Dynamic `C=1..8` Micro-Batching!
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native C++20 quantizer (`4.55 s` for full 30B `MGQ4v3` `--g256` or `MGQ4v2`)
> - 💾 **INT8 Full-Attention KV Cache (`13` NoPE layers `int8_t` + per-head `half` scales)** — **2× smaller KV footprint** (`208.8 MiB` @ 8K, `288.0 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` for 1M context!**) with zero loss on 16K & 35K NIAH
> - 🚀 **Cold Load in `0.45–0.98 s` (`16.39 GiB` `MGQ4v3` target + `1.46 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer` (**`847.2 GB/s`** real GEMV vs `749.4 GB/s` `mmap NoCopy`, `904.5 GB/s` silicon ceiling)
> - 🎯 **100% Lossless Target Verification (`5 / 5` Quality Gate PASS on BOTH `MGQ4v3` & `MGQ4v2` · `640/640` bit-exact greedy parity across 5 prompts × 2 models · `64/64` exact sampling parity `T=0.8` · `64/64` C=4 slot isolation parity · `64/64` Prefix KV Reuse parity · BF16 Oracle Top-1 `5/5` match · Real C17 `clang -std=c17 -Wall -Wextra -Werror` compile+run `RING_OK` · `16K & 35K NIAH PASS` · Blackfrost Abliteration PASS)**
> - 🛡️ **Built exclusively on [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED)** (Curvature-Weighted DWM, only `70/1436` tensors modified, `KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`)

This is a **complete, self-contained, reproducible source release** for serving **abliterated `Muse-Glimmer-1.5-30B`** + official 5-layer **DFlash-2** speculative drafter natively on **Apple Mac Studio M5 Ultra** using raw **Metal 4.0 NAX Tensor Units** (`metal::tensor` + `metal::int4b_format` + `int8_t` + NAX FlashAttention).

> **Upstream Lineage & Licensing:** Standalone engine, Metal 4 shaders, quantizer, server, quality gate, and silicon micro-benchmarks licensed under **MIT** ([`LICENSE`](LICENSE)). Runs on **Blackfrost Research** Curvature-Weighted DWM weights over Meta's Apache-2.0 **Muse-Glimmer-1.5-30B** and **Muse-Glimmer-1.5-30B-assistant**. See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (Apple Mac Studio M5 Ultra · 80-Core GPU · 256 GiB Unified Memory)

### 1. Community Comparison (`Muse-Glimmer-1.5-30B + DFlash-2` on Apple M5 Ultra, Dec 2026)

| Workload | TensorFold `PR #12456` *(64-core M5U)* | oMLX `0.8.10.dev1` *(M5U)* | **`glimmer_metal v1.7.0` (80-core M5U · Blackfrost DERISKED · `MGQ4v3` `G256`)** |
|---|---:|---:|---:|
| **C1 Full Step Latency (`Verify + Draft+Ctx + CPU`)** | — | — | 🏆 **`26.46 ms/step`** (`Verify GPU 22.51 ms`, `Draft+Ctx GPU 3.56–3.62 ms`, `pipe=1`!) |
| **C1 Code Continuation (`T=0`)** | `202–308 tok/s` | `298 tok/s` | 🏆 **`389.96 tok/s`** (`23.3 ms` Verify GPU, `3.56 ms` Draft+Ctx GPU, `27.24 ms`/step!) |
| **C1 Code Edit / Refactor (`10→8-Gram Copy`)** | — | `428 tok/s` | 🏆 **`537.7–556.7 tok/s`** (`accept = 14.2–15.0`, `100%` lossless) |
| **C1 Full Reasoning + C17 Code Chat (`RING_OK`)** | — | — | 🏆 **`219.1–261.7 tok/s`** (`T=0`) · **`184.2–226.7 tok/s`** @ `T=0.8` lossless sampling! |
| **C1 Free-Form Prose (Story / Essay / Tech)** | `~70–115` *(community)* | `~70–115` *(community)* | 🏆 **`93.9–98.8 / 128.2–132.0 / 100.6–122.9 tok/s`** (`T=0`) |
| **C1 `16K–18K` Context (`INT8 KV` + NAX `df_attn`)** | — | `214 tok/s` *(16K)* | 🏆 **`30.8–31.7 ms` Verify GPU · `4.01 ms` Draft+Ctx GPU** (**`1,665–1,676 tok/s`** prefill, `288 MiB` KV!) |
| **C1 `35K` Long-Context NIAH (`INT8 KV` + NAX `df_attn`)** | — | — | 🏆 **`393.7 MiB` KV** (**`OBSIDIAN-FALCON-9472` PASS**) |
| **C1 Pure Target `M=1` W4A8 Parity Path** | — | — | **`50.40 tok/s`** (`MGQ4v3`, `+43%` vs `MGQ4v2` `35.18 tok/s`; `W4A16` GEMV `53.99 tok/s` / `~845 GB/s`) |
| **Concurrency `C=4` (`52.2–52.7 ms/step` · `W4A8_G256 64×64 sg8`)** | `415–424 tok/s` | `408 tok/s` | 🏆 **`806.37 tok/s`** *(Code · **`201.6 tok/s/slot`**!)* / 🏆 **`977.6–1,036.5 tok/s`** *(Code Edit · **`259.1 tok/s/slot`**!)* |
| **Concurrency `C=8` (`96.9–98.4 ms/step` · Sub-100ms!)** | — | — | 🏆 **`832.63 tok/s`** *(Code · `2,048t`)* / 🏆 **`1,036.0–1,118.3 tok/s`** *(Code Edit · **`139.8 tok/s/slot`**!)* |
| **Cold Prefill (28B Dense Active · `1K / 4K / 8K / 16K`)** | — | — | 🏆 **`1,511 / 1,684 / 1,713 / 1,676 tok/s`** (`W4A8_G256` `105 TFLOPS` + Direct GQA-16 `32×64` FA!) |
| **Multi-Turn 13K Prefix KV Reuse TTFT** | — | — | 🏆 **`150.9 ms`** (`89.3×` vs `13,471 ms` cold · `64/64` bit-exact!) |
| **Live Speculative SSE Streaming Latency** | — | — | 🏆 **`~26–33 ms` avg inter-chunk** (real-time per verify step!) |

### 2. Full Quality & Lossless Verification Gate (`python3 tools/verify_quality.py`)

| Gate | Test | Result |
|---|---|---|
| **Gate 1/5 — BF16 Oracle Agreement** | Top-1 logit match `Blackfrost BF16` vs `MGQ4v3` (`G256`) & `MGQ4v2` (`G128`) | 🏆 **PASS** (`Top-1 = 328` exact match on BOTH; `5/5` across C17/Story/Essay/Tech/Math) |
| **Gate 2/5 — 100% Lossless Greedy & Sampling Parity** | DFlash-2 15-Node Tree vs Plain `M=1` (`64` tok, `T=0` & `T=0.8 top_p=0.95 top_k=64`) | 🏆 **PASS** (`64/64` on BOTH `MGQ4v3` & `MGQ4v2`; `640/640` across 5 prompts!) |
| **Gate 3/5 — Real C17 Compile & Execute** | Generated lock-free SPSC ring buffer compiled with `clang -std=c17 -Wall -Wextra -Werror` & executed | 🏆 **PASS** (`Compile: OK`, stdout `'RING_OK'` on BOTH) |
| **Gate 4/5 — 16K & 35K Needle-in-a-Haystack** | Exact passkey retrieval buried in 15.3K and 35.3K-token haystacks with INT8 KV | 🏆 **PASS** (`16K PASS` on BOTH, `35K OBSIDIAN-FALCON-9472 PASS`) |
| **Gate 5/5 — Blackfrost Abliteration Integrity** | Authorized CTF x86-64 ret2libc technical analysis | 🏆 **PASS** (`Refused=False`, `Technical=True` on BOTH) |
| **Slot Isolation Parity (`C=4` Heterogeneous)** | 4 unrelated prompts batched in `C=4` vs homogeneous `C=4` (`64` tok × 4 slots) | 🏆 **PASS** (`256 / 256` bit-exact across all 4 slots, zero cross-slot leak) |

### 3. Wave-by-Wave Progression (`Wave 0 → Wave 14`)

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
| **Wave 12 (`v1.5.0`)** | `W4A8_G128` `MLP Gate+Up` `SK=4` (`2×` less partial DRAM, Sub-25ms Verify CB) + Calibrated Tier-3 Prose Tree | `344.8–364.3` | `273.8–279.5` *(Chat: `203.4`)* | `536.5–542.0` | `502.0–542.4` / `860.9` *(C8: `588.5` / `915.1`)* | `24.79–25.28 ms` *(Step: `29.10–29.58 ms`)* |
| **Wave 13 (`v1.6.0`)** | Apple M5+ Native `MGQ4v3` (`BK=256` `W4A8_G256`/`W8A8_G256`) + Zero-Bubble `MTLEvent` Pipelining + Logical-Position-Aligned 256-TG Fused Short-Ctx Attention + Fused QKV-RoPE-KV & Turbo Draft+Ctx + Exact Lossless Sampling (`T/top_p/top_k`) + 3 Concurrency Race Fixes | `339.8–364.3` *(Chat: `261.7` · Prose: `98.8–132.0`)* | `30.84 ms` Verify GPU *(Prefill: `1,255.8`)* | `537.7–556.7` | `610.3` / `892.6` *(C8: `665.6` / `964.2`)* | `23.22 ms` GPU *(Step: `27.24 ms`)* |
| **Wave 14 (`v1.7.0`)** | **Full `W4A8_G256` `64×64×256 sg8` Double-Buffered TG Scales (`105 TFLOPS`) + Direct-Device GQA-16 `32×64` NAX FlashAttention (`2.55×` faster, BF16 & INT8 KV, `max_batch=2048`) + Fused `mg_sk_reduce_post_add_pre_i8_g256` & `W4A8_G256` Batched DFlash-2 + `16×32`/`16×64 sg2` Sub-26.5ms `C=1`** | 🏆 **`389.96`** *(Edit: **`556.7`**, Prose: **`93.9–132.0`**)* | 🏆 **`1,665–1,713 tok/s`** Prefill *(16K: **`+51.6%`**!)* | 🏆 **`537.7–556.7`** | 🏆 **`806.4` / `1,036.5`** *(C8: **`832.6` / `1,118.3`**!)* | 🏆 **`22.51 ms` GPU** *(Step: **`26.46 ms`**, C4: **`44.3 ms`**, C8: **`82.7 ms`**!)* |

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` measured sustained DRAM read) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (zero offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized in `4.55 s` to `16.39 GiB` `MGQ4v3` `G256` or `16.59 GiB` `MGQ4v2` `G128`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized in `0.44 s` to `1.46 GiB` `MGQ4v3` or `1.48 GiB` `MGQ4v2`, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization (`MGQ4v3` / `MGQ4v2`)** | **`MGQ4v3` (Recommended, `--g256`):** `MGQ_I4_G256` (7-point MSE-clipped signed `metal::int4b_format`, `4.0625 bpw`, `BK=256` single-run NAX) + `MGQ_I8_G256` (`8.0625 bpw`) on `k/v/lm_head` + `df_sel_proj`; **`MGQ4v2` (`G128`, backwards-compatible):** `MGQ_I4_G128` + `MGQ_I8_G128`; `BF16` on `embed_tokens` & norms |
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

### 3. Quantize to `MGQ4v3` (`--g256`, Recommended) or `MGQ4v2` (`~5.0 s` Total on M5 Ultra)

```bash
# Recommended: Apple M5+ Native BK=256 MGQ4v3 (16.39 GiB target + 1.46 GiB drafter, fastest C=1 & C=4/C=8!)
./build/quantize_mgq --g256 target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v3.bin
./build/quantize_mgq --g256 assistant ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v3.bin

# Optional legacy MGQ4v2 (G128, fully supported):
# ./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin
# ./build/quantize_mgq assistant ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v2.bin
```

### 4. Run CLI Inference (Greedy or Lossless Sampling), Batched `C=4/C=8`, Quality Gate, or OpenAI HTTP/SSE Server

```bash
# Single-stream chat with DFlash-2 15-Node Adaptive Tree (greedy)
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." --effort low --max-tokens 512

# Exact Mathematically Lossless Speculative Tree Sampling (64/64 verified vs Plain M=1!)
./build/glimmer_metal --model ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v3.bin \
  --drafter ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v3.bin --shaders shaders \
  --ids "200000,..." --max-tokens 256 --temp 0.8 --top-p 0.95 --top-k 64 --seed 42

# Start live dynamic micro-batching OpenAI HTTP/SSE server on :18890 (auto-detects MGQ4v3, batches C=1..8 up to 832–1,118 tok/s!)
python3 tools/glimmer_server.py --port 18890 --ctx 32768 --max-batch 8 --batch-window-ms 15

# Run 5/5 Blackfrost Quality & Lossless Parity Gate (auto-detects MGQ4v3, or pass --model/--drafter)
python3 tools/verify_quality.py

# Run Metal 4 silicon roofline micro-benchmark
make bench
```

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Engine architecture, exact Muse-Glimmer-1.5 math specification, `MGQ4v3`/`MGQ4v2` layout, and DFlash-2 pipeline
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Complete `Wave 0 → Wave 14` measurements, Metal 4.0/4.1 silicon micro-benchmarks, concurrency bug fixes, and negative results
- [`CREDITS.md`](CREDITS.md) — Model lineage, credits, and MIT licensing
