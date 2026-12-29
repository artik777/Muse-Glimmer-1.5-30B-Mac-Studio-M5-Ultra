# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + `metal::int4b_format` + DFlash-2 · Blackfrost DERISKED)

> **Wave 6 Release (`v0.6.0` · Pure C++20/Obj-C++ + Raw Metal 4.0 NAX `MTLLanguageVersion4_0`, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native C++20 quantizer (`4.55 s` for full 30B)
> - 🚀 **Cold Load in `0.45–0.98 s` (`16.59 GiB` target + `1.48 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer` (**`847.2 GB/s`** real GEMV vs `749.4 GB/s` `mmap NoCopy`, `904.5 GB/s` silicon ceiling)
> - 🎯 **Zero-Barrier HW `metal::int4b_format` (`806.5 GB/s`) + HW `int8_t` (`791.1 GB/s`) + BF16 Split-K Partials (`-1.7 GB/step`) + Metal 4 NAX FlashAttention (`32×` fewer KV reads) + GPU Adaptive 15-Node Branching Tree + 8-Gram Prompt-Copy** — **100% lossless greedy parity (`64/64` code, `48/48` chat, `48/48` code edit)**
> - 🔥 **Measured Live Speed (80-core M5 Ultra, Wave 6):** 🏆 **`437.17 tok/s`** C17 Code Edit DIRECT *(beats oMLX `428 tok/s`!)* · 🏆 **`315.76 tok/s`** C17 Code Continuation *(beats TensorFold `308` & oMLX `298`!)* · 🏆 **`181.22 tok/s`** Full Reasoning + C17 Code Chat (`accept=6.01`, `+114%` vs Wave 4) · **`16K NIAH PASS`** (`35.20 ms` Verify CB @ 15.2K ctx) · **`53.99 tok/s`** pure target `M=1` no-drafter (**`~845 GB/s`** E2E!)
> - 🛡️ **Built exclusively on [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED)** (Curvature-Weighted DWM, only `70/1436` tensors modified, `KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`)

This is a **complete, self-contained, reproducible source repository** for running **abliterated `Muse-Glimmer-1.5-30B`** + official 5-layer **DFlash-2** speculative drafter natively on **Apple Mac Studio M5 Ultra** using raw **Metal 4.0 NAX Tensor Units** (`metal::tensor` + `metal::int4b_format`).

> **Upstream Lineage & Licensing:** Standalone engine, Metal 4 shaders, quantizer, and silicon micro-benchmarks licensed under **MIT** ([`LICENSE`](LICENSE)). Runs on **Blackfrost Research** Curvature-Weighted DWM weights over Meta's Apache-2.0 **Muse-Glimmer-1.5-30B** and **Muse-Glimmer-1.5-30B-assistant**. See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (Apple Mac Studio M5 Ultra · 80-Core GPU · 256 GiB Unified Memory)

All numbers below were measured directly on this Mac Studio M5 Ultra (macOS `27.3.1`, Xcode `27.3`, `MTLLanguageVersion4_0`):

| Wave / Configuration | Target Format | C17 Code Decode | Chat Reasoning+Code (512t) | Verify CB | Draft+Ctx CB | Mean Accept |
|---|---|---:|---:|---:|---:|---:|
| **Wave 0 — Pure BF16 (`55.46 GiB` mmap)** | `BF16` | `6.30 tok/s` | — | — | — | `1.00` |
| **Wave 1 — `MGQ4 v1` (no drafter, `M=1` GEMV)** | `Q4_G64` + `Q8_G64` | `51.97 tok/s` *(`815 GB/s`)* | — | `19.2 ms` | — | `1.00` |
| **Wave 2 — `MGQ4 v1` + DFlash-2 (naive NAX)** | `Q4_G64` SRAM-dequant | `116.72 tok/s` | — | `~55 ms` | `~9 ms` | `7.50` |
| **Wave 3 — `MGQ4 v1` + `SK=8` + Fused SwiGLU + Merged CB** | `Q4_G64` `uint4` SRAM | `186.13 tok/s` | `72.48 tok/s` | `35.59 ms` | `7.21 ms` | `7.97` / `3.15` |
| **Wave 4 — `MGQ4 v2` (`HW int4b_format G128 NAX`)** | `I4_G128` + `Q8_G64` | `240.61 tok/s` | `84.76 tok/s` | `33.13 ms` | `4.71 ms` | `9.11` / `3.30` |
| **Wave 5 — `HW I4+I8 NAX` + Fused AttnGate/Argmax + Tuned SK** | `I4_G128` + `I8_G128` | `316.73 tok/s` | `155.83 tok/s` | `27.70 ms` | `4.50 ms` | `10.20` / `5.16` |
| **Wave 6 — 15-Node Adaptive Tree + NAX FlashAttn + BF16 SK + 8-Gram Copy** | **`I4_G128` + `I8_G128`** | 🏆 **`315.76 tok/s`** *(Edit: **`437.17 tok/s`**)* | 🏆 **`181.22 tok/s`** | **`27.79 ms`** *(`35.2 ms @ 15.2K`)* | **`4.50 ms`** *(Edit: `1.66 ms`)* | **`10.20` / `6.01`** *(Edit: `13.42`)* |

### Community Comparison (Apple M5 Ultra · `Muse-Glimmer-1.5-30B + DFlash-2`, Dec 2026)

| Workload | TensorFold `PR #12456` *(64-core M5U)* | oMLX `0.8.10.dev1` *(M5U)* | **`glimmer_metal` Wave 6 (`v0.6.0`, 80-core M5U, Blackfrost DERISKED)** |
|---|---:|---:|---:|
| **C1 Code Continuation (`T=0`)** | `202–308 tok/s` | `298 tok/s` | 🏆 **`315.76–316.73 tok/s`** |
| **C1 Code Edit / Refactor (`Prompt-Copy`)** | — | `428 tok/s` | 🏆 **`437.17 tok/s`** (`48/48` lossless parity) |
| **C1 Full Reasoning + Code Chat (512t)** | — | — | 🏆 **`181.22 tok/s`** (`accept = 6.01`, `48/48` lossless parity) |
| **C1 Long-Context (`~16K` ctx)** | — | `214 tok/s` | **`174.39 tok/s`** (`16K NIAH PASS`, `35.20 ms` Verify CB — INT8 KV in Wave 7!) |
| **Concurrency `C=4` Aggregate** | `415–424 tok/s` | `408 tok/s` | *Wave 7 target: **`650–900+ tok/s`** batched multi-slot + HTTP/SSE server* |

> **Wave 7 (In Progress):** High-throughput **Prefill NAX (`908 → 2,500+ tok/s`)**, **INT8 KV Cache** on the 13 full-attention layers, **Batched Multi-Slot `C=4` (`650–900+ tok/s`)**, and a standalone **OpenAI HTTP/SSE Server**. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` measured sustained DRAM read) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (no offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized to `16.59 GiB` `MGQ4v2`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized to `1.48 GiB` `MGQ4v2`, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization Layout (`MGQ4v2`)** | `MGQ_I4_G128` (5-point MSE-clipped signed `metal::int4b_format`, `4.125 bpw`) on `q/gate/o/mlp` + `lm_head_draft` + assistant linears/convs; `MGQ_I8_G128` (zero-barrier HW `int8_t`, `8.125 bpw`) on target `k_proj`/`v_proj`/`lm_head` + `df_sel_proj`; `BF16` on `embed_tokens` & norms |
| **KV Cache (Current)** | `BF16` (`39` sliding `W=2048` + `13` full NoPE, `182.0 MiB` at `8192` ctx; `INT8` full-attention KV planned in Wave 7) |

---

## Quick Start

### 1. Build Engine, Native 36-Core Quantizer & Silicon Micro-Benchmarks

```bash
make -j
```

Produces:
- `build/glimmer_metal` — standalone Metal 4.0 NAX inference engine
- `build/quantize_mgq` — 36-core native C++20 `BF16 → MGQ4v2` quantizer
- `build/bench_m5_metal4` — Apple M5 Ultra DRAM bandwidth & NAX micro-benchmark

### 2. Download Weights (Blackfrost DERISKED + DFlash-2 Assistant)

```bash
hf download Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED --local-dir ~/models/Muse-Glimmer-1.5-30B-DERISKED
hf download meta-models/Muse-Glimmer-1.5-30B-assistant       --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant
```

### 3. Quantize to `MGQ4v2` (`~5 s` Total on M5 Ultra)

```bash
./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin
./build/quantize_mgq assistant ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v2.bin
```

### 4. Run Inference

```bash
# Chat prompt with DFlash-2 speculative decoding
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." \
  --effort low --max-tokens 512

# Pure target M=1 baseline (no drafter)
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." \
  --no-draft --effort low --max-tokens 256

# Raw Metal 4 silicon roofline micro-benchmark
make bench
```

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Engine architecture, exact Muse-Glimmer-1.5 math specification, `MGQ4v2` layout, and DFlash-2 pipeline
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Wave-by-wave measurements, silicon micro-benchmarks, negative results, and Wave 5–7 roadmap
- [`CREDITS.md`](CREDITS.md) — Model lineage, credits, and licensing
