# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + `metal::int4b_format` + DFlash-2 · Blackfrost DERISKED)

> **Wave 4 Preview Release (`v0.4.0` · Pure C++20/Obj-C++ + Raw Metal 4.0 NAX `MTLLanguageVersion4_0`, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native C++20 quantizer (`4.59 s` for full 30B)
> - 🚀 **Cold Load in `0.46–0.90 s` (`16.66 GiB` target + `1.48 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer` (**`847.2 GB/s`** real GEMV vs `749.4 GB/s` `mmap NoCopy`, `904.5 GB/s` silicon ceiling)
> - 🎯 **Hardware `metal::int4b_format` Zero-SRAM Zero-Barrier NAX (`MGQ_I4_G128`, `4.125 bpw`, 5-point MSE clipping)** — hits **`806.5 GB/s` (`50.05 TFLOPS`, `0.085 ms`)** on `6656 × 19968` at `M=16` (`SK=8`) with `0.0` verified bit error
> - 🔥 **Measured Live Speed (80-core M5 Ultra, Wave 4):** **`240.61 tok/s`** C17 code continuation (`accept = 9.11 tok/step`, Verify CB `33.13 ms` + Draft+Ctx CB `4.71 ms`) · **`84.76 tok/s`** full chat reasoning+code (`accept = 3.30`) · **`51.97 tok/s`** pure target `M=1` no-drafter (**`815 GB/s`** E2E!)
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
| **Wave 4 — `MGQ4 v2` (`HW int4b_format G128 NAX`)** | **`I4_G128` + `Q8_G64`** | 🏆 **`240.61 tok/s`** | 🏆 **`84.76 tok/s`** | **`33.13 ms`** | **`4.71 ms`** | **`9.11` / `3.30`** |

> **Active Optimization Headroom (Wave 5–6 in progress):** Raw `12.89 GiB` `I4_G128` weight traffic at our measured `806.5 GB/s` NAX rate is **`16.0 ms`** — leaving `~17 ms` inside the Verify CB (currently `Q8_G64` SRAM-dequant `lm_head/k/v`, `SK=8` partial writeback traffic, and unfused `sigmoid_mul`) plus linear-only drafting instead of a 15-node DFlash-2 tree. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for the full wave log and roadmap toward **`350–450+ tok/s`**.

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` measured sustained DRAM read) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (no offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized to `16.66 GiB` `MGQ4v2`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized to `1.48 GiB` `MGQ4v2`, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization Layout (`MGQ4v2`)** | `MGQ_I4_G128` (5-point MSE-clipped signed `metal::int4b_format`, `4.125 bpw`) on `q/gate/o/mlp` + `lm_head_draft` + all assistant linears/convs; `MGQ_Q8_G64` (`8.50 bpw`) on target `k_proj`/`v_proj`/`lm_head`; `BF16` on `embed_tokens` & norms |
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
./build/quantize_mgq ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin  target
./build/quantize_mgq ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v2.bin assistant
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
