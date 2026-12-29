# Optimization Chronology & Negative Results (`Wave 0 → Wave 4`)

All experiments were run on the same **Apple Mac Studio M5 Ultra** (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, macOS `27.3.1`, Xcode `27.3`, `MTLLanguageVersion4_0`) using **`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`** + **`meta-models/Muse-Glimmer-1.5-30B-assistant`**.

---

## Silicon Roofline Micro-Benchmarks (`bench/`)

| Benchmark | Measured Result | Key Takeaway |
|---|---|---|
| `bench/bench_m5_metal4.mm` — 1 GiB sustained DRAM read | **`904.5 GB/s`** | Practical single-GPU memory bandwidth ceiling on M5 Ultra (vs 1,200 GB/s nominal) |
| `bench/test_mem_modes.mm` — 2.69 GiB `LM_head` GEMV (`uint4`, native `MTLBuffer`) | **`847.2 GB/s`** | Native wired `MTLResourceStorageModeShared` beats `mmap NoCopy` (`749.4 GB/s`) by **+13%** with zero page-fault stalls |
| `bench/bench_nax_formats.mm` — `6656 × 19968` NAX GEMM (`M=1024`) | **BF16: `73.84 TFLOPS` · INT8: `129.07 TOPS`** | Hardware integer NAX delivers **1.75×** BF16 compute throughput |
| `bench/test_hw_int4b_sym.mm` — `6656 × 19968` (`M=16`, `G128`, `SK=8`) HW `metal::int4b_format` | **`0.085 ms` (`806.5 GB/s`, `50.05 TFLOPS`)** | Zero SRAM staging, zero threadgroup barriers; `0.0` numerical error verified by `bench/check_int4b_bits.mm` |

---

## Wave Progression

| Wave | Milestone | C17 Code Decode | Chat Reasoning+Code (512t) | Verify CB | Draft+Ctx CB | Mean Accept | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Wave 0** | Pure BF16 (`55.46 GiB` mmap) | `6.30 tok/s` | — | — | — | `1.00` | Verified exact ` to=self<|message|>` logits & warm prefill `1,020 tok/s` |
| **Wave 1** | `MGQ4 v1` (`Q4_G64` + `Q8_G64` K/V/LM, `uint4` GEMV, no draft) | `51.97 tok/s` | — | `19.2 ms` | — | `1.00` | **`815 GB/s`** end-to-end bandwidth; 24/24 opening tokens bit-identical to BF16 |
| **Wave 2** | `MGQ4 v1` + DFlash-2 (naive SRAM-dequant NAX) | `116.72 tok/s` | — | `~55 ms` | `~9 ms` | `7.50` | Naive `Q4_G64` SRAM-dequant NAX bottlenecked at `215 GB/s` |
| **Wave 3** | `MGQ4 v1` + Concurrent `SK=8` + Fused `SwiGLU` + Merged `Ctx+Draft CB` | `186.13 tok/s` | `72.48 tok/s` | `35.59 ms` | `7.21 ms` | `7.97` / `3.15` | Vectorized `uint4` `smB` raised NAX from `215` → `531 GB/s` |
| **Wave 4** | **`MGQ4 v2` (`HW int4b_format G128 NAX` + `I4_G128` `lm_head_draft`)** | **`240.61 tok/s`** | **`84.76 tok/s`** | **`33.13 ms`** | **`4.71 ms`** | **`9.11` / `3.30`** | **Current `v0.4.0` baseline** — Draft+Ctx CB cut by `-35%`, accept jumped `7.97 → 9.11` thanks to 5-point MSE clipping |

---

## Key Negative Results & Lessons Learned

1. **`packed_ushort4` / `uint2` GEMV stuck at `~376 GB/s`:** Apple M5 GPU requires 128-bit `uint4` loads on 16-byte aligned native `MTLBuffer` to exceed `800 GB/s`. Switching to 256-byte aligned `MGQ4` containers + `uint4` loads doubled GEMV bandwidth to `847.2 GB/s`.
2. **`mmap NoCopy` vs Native `MTLBuffer`:** `mmap NoCopy` suffered 3.2 s cold page-fault TTFT and capped steady-state GEMV at `749.4 GB/s`. Parallel `pread()` into `MTLResourceStorageModeShared` loads `16.66 GiB` in `0.46–0.90 s` and unlocks `+13%` bandwidth.
3. **SRAM-Dequant `Q4_G64` NAX vs Hardware `metal::int4b_format`:** Even heavily tuned `uint4` SRAM-dequant `Q4_G64` NAX topped out at `531 GB/s` due to threadgroup barriers and shared memory traffic. Moving to symmetric signed `I4_G128` (`metal::int4b_format`) eliminated SRAM staging and barriers completely, jumping to **`806.5 GB/s`** (`0.085 ms`) while 5-point MSE clipping simultaneously improved draft acceptance (`7.97 → 9.11`).
4. **Why Wave 4 Verify CB is still `33.13 ms` (Wave 5 Target: `~20–22 ms`):** Pure `12.89 GiB` `I4_G128` weight read at `806 GB/s` is only **`16.0 ms`**. The remaining **`~17 ms`** comes from:
   - `Q8_G64` SRAM-dequant on `lm_head`, `k_proj`, `v_proj` (replacing with hardware `int8_t` `I8_G128` NAX is next),
   - `SK=8` partial reduction traffic (`~1.3 GB` extra write/read per verify step — sweeping `SK=4` vs `SK=8` per layer),
   - `52×` separate `mg_sigmoid_mul` + `mg_attn_reduce` dispatches/barriers (fusing into `mg_attn_reduce`).

---

## Active Roadmap (`Wave 5 → Wave 7`)

- **Wave 5 (Verify CB `33.1 ms → ~20 ms`):** Per-component Verify CB profiler, hardware `I8_G128` NAX for `lm_head`/`k_proj`/`v_proj`, per-shape `SK=4/8` tuning, fused `attn_reduce + sigmoid_mul`. Target: **`340–380 tok/s`** C17 code.
- **Wave 6 (DFlash-2 15-Node Tree Verify + Prompt-Copy):** Branching 15-node tree attention mask over `[0..15]` + n-gram prompt-copy hybrid. Target: **`160–220+ tok/s`** chat/reasoning, **`400–550+ tok/s`** code/edits.
- **Wave 7 (INT8 KV Cache + NAX Prefill + OpenAI HTTP/SSE Server):** Per-head INT8 KV on the 13 full-attention layers (`6.5 KB/tok`), Metal 4 NAX FlashAttention prefill (`1,800–2,500+ tok/s`), multi-slot OpenAI-compatible HTTP/SSE server (`--parallel 4..8`), and full quality verification suite against Blackfrost BF16.
