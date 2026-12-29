# Optimization Chronology & Negative Results (`Wave 0 → Wave 6`)

All experiments were run on the same **Apple Mac Studio M5 Ultra** (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, macOS `27.3.1`, Xcode `27.3`, `MTLLanguageVersion4_0`) using **`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`** + **`meta-models/Muse-Glimmer-1.5-30B-assistant`**.

---

## Silicon Roofline Micro-Benchmarks (`bench/`)

| Benchmark | Measured Result | Key Takeaway |
|---|---|---|
| `bench/bench_m5_metal4.mm` — 1 GiB sustained DRAM read | **`904.5 GB/s`** | Practical single-GPU memory bandwidth ceiling on M5 Ultra (vs 1,200 GB/s nominal) |
| `bench/test_mem_modes.mm` — 2.69 GiB `LM_head` GEMV (`uint4`, native `MTLBuffer`) | **`847.2 GB/s`** | Native wired `MTLResourceStorageModeShared` beats `mmap NoCopy` (`749.4 GB/s`) by **+13%** with zero page-fault stalls |
| `bench/bench_nax_formats.mm` — `6656 × 19968` NAX GEMM (`M=1024`) | **BF16: `73.84 TFLOPS` · INT8: `129.07 TOPS`** | Hardware integer NAX delivers **1.75×** BF16 compute throughput |
| `bench/test_hw_int4b_sym.mm` — `6656 × 19968` (`M=16`, `G128`, `SK=8`) HW `metal::int4b_format` | **`0.085 ms` (`806.5 GB/s`, `50.05 TFLOPS`)** | Zero SRAM staging, zero threadgroup barriers; `0.0` numerical error verified by `bench/check_int4b_bits.mm` |
| `bench/test_hw_i8_and_sk.mm` — `202048 × 6656` (`M=16`, `G128`, `SK=2`) HW `int8_t` | **`1.725 ms` (`791.1 GB/s`)** | `0.000000` max error; cut `Q+Gate+K+V` ×52 from **`19.34 ms` → `6.09 ms`** (`-13.25 ms`!) |
| `bench/test_nax_flash_attn.mm` — Metal 4 NAX `32×32` FlashAttention (`GQA=16`, `M=16`, `16K` ctx) | **`19.61 ms` vs `42.42 ms` (`2.16×`)** | `0.000244` max error vs scalar (`1` ULP bf16); `32×` fewer KV DRAM reads |

---

## Wave Progression

| Wave | Milestone | C17 Code Decode | Chat Reasoning+Code (512t) | Verify CB | Draft+Ctx CB | Mean Accept | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Wave 0** | Pure BF16 (`55.46 GiB` mmap) | `6.30 tok/s` | — | — | — | `1.00` | Verified exact ` to=self<|message|>` logits & warm prefill `1,020 tok/s` |
| **Wave 1** | `MGQ4 v1` (`Q4_G64` + `Q8_G64` K/V/LM, `uint4` GEMV, no draft) | `51.97 tok/s` | — | `19.2 ms` | — | `1.00` | **`815 GB/s`** end-to-end bandwidth; 24/24 opening tokens bit-identical to BF16 |
| **Wave 2** | `MGQ4 v1` + DFlash-2 (naive SRAM-dequant NAX) | `116.72 tok/s` | — | `~55 ms` | `~9 ms` | `7.50` | Naive `Q4_G64` SRAM-dequant NAX bottlenecked at `215 GB/s` |
| **Wave 3** | `MGQ4 v1` + Concurrent `SK=8` + Fused `SwiGLU` + Merged `Ctx+Draft CB` | `186.13 tok/s` | `72.48 tok/s` | `35.59 ms` | `7.21 ms` | `7.97` / `3.15` | Vectorized `uint4` `smB` raised NAX from `215` → `531 GB/s` |
| **Wave 4** | `MGQ4 v2` (`HW int4b_format G128 NAX` + `I4_G128` `lm_head_draft`) | `240.61 tok/s` | `84.76 tok/s` | `33.13 ms` | `4.71 ms` | `9.11` / `3.30` | Draft+Ctx CB cut by `-35%`, accept jumped `7.97 → 9.11` via 5-point MSE clipping |
| **Wave 5** | `HW I4+I8 NAX` (`MGQ_I8_G128` K/V/LM) + Fused `attn_reduce_gated` + Fused `sk_reduce_argmax` + Tuned `SK=4/8/16` | `316.73 tok/s` | `155.83 tok/s` | `27.70 ms` | `4.50 ms` | `10.20` / `5.16` | `32/32` 100% lossless greedy parity; pure `M=1` hit **`53.99 tok/s`** (`~845 GB/s` E2E!) |
| **Wave 6** | **GPU Adaptive 15-Node Backbone-First Tree + Metal 4 NAX FlashAttention (`32×32`) + Fused `sk_reduce_topk_p1` + BF16 Split-K Partials + 8-Gram Prompt-Copy** | 🏆 **`315.76 tok/s`** *(Edit: **`437.17`**)* | 🏆 **`181.22 tok/s`** | **`27.79 ms`** *(`35.2 ms @ 15.2K`)* | **`4.50 ms`** *(Edit: `1.66 ms`)* | **`10.20` / `6.01`** *(Edit: `13.42`)* | **Current `v0.6.0`** — beats oMLX Code Edit (`437.2` vs `428`), TensorFold (`316.7` vs `308`), oMLX Code (`298`); `64/64` code + `48/48` chat + `48/48` edit 100% lossless parity; **16K NIAH PASS** |

---

## Key Negative Results & Lessons Learned

1. **`packed_ushort4` / `uint2` GEMV stuck at `~376 GB/s`:** Apple M5 GPU requires 128-bit `uint4` loads on 16-byte aligned native `MTLBuffer` to exceed `800 GB/s`. Switching to 256-byte aligned `MGQ4` containers + `uint4` loads doubled GEMV bandwidth to `847.2 GB/s`.
2. **`mmap NoCopy` vs Native `MTLBuffer`:** `mmap NoCopy` suffered 3.2 s cold page-fault TTFT and capped steady-state GEMV at `749.4 GB/s`. Parallel `pread()` into `MTLResourceStorageModeShared` loads `16.66 GiB` in `0.46–0.90 s` and unlocks `+13%` bandwidth.
3. **SRAM-Dequant `Q4_G64` NAX vs Hardware `metal::int4b_format`:** Even heavily tuned `uint4` SRAM-dequant `Q4_G64` NAX topped out at `531 GB/s` due to threadgroup barriers and shared memory traffic. Moving to symmetric signed `I4_G128` (`metal::int4b_format`) eliminated SRAM staging and barriers completely, jumping to **`806.5 GB/s`** (`0.085 ms`) while 5-point MSE clipping simultaneously improved draft acceptance (`7.97 → 9.11`).
4. **Negative Result — Single-Kernel Fused `Gate + Up + SwiGLU` NAX (`bench/test_fused_mlp_i4.mm`):** Keeping two `16 × 64` cooperative accumulator tiles (`accG` + `accU`) simultaneously in one Metal 4 NAX kernel overflowed registers and tanked occupancy (`37.4 ms` for `16×64`, `18.6 ms` for `16×32` vs **`12.34 ms`** for concurrent separate `SK=8` + fused `mg_splitk_reduce_swiglu`). Separate `SK=8` wins decisively.
5. **Root Cause of Wave 4 `33.13 ms` Verify CB (Solved in Wave 5):** `bench/profile_verify_breakdown.mm` revealed that tiny `K+V` (`256 × 6656`) running `Q8_G64 SK=1` on 4 threadgroups with SRAM barriers stalled the entire concurrent `Q+Gate+K+V` wave at `19.34 ms` instead of `6.09 ms`. Switching `K/V/LM_head` to zero-barrier HW `MGQ_I8_G128` (`SK=8` on K/V, `SK=2` on LM_head), fusing `sigmoid_mul` into `mg_attn_reduce_gated`, fusing `mg_splitk_reduce_argmax`, and tuning `SK=4/8/16` dropped Verify CB to `27.70 ms` and pushed C17 code to **`316.73 tok/s`** and reasoning+code chat to **`155.83 tok/s`**.
6. **Negative Results in Wave 6 Tuning:**
   - **`BK=128, NSG=2, relaxed=true` in `16×64` NAX:** slightly slower end-to-end (`29.14 ms` vs `27.70 ms` for `BK=64, NSG=4`) and slightly lowered draft acceptance (`9.44` vs `10.20`) due to relaxed accumulation. Reverted.
   - **`TREE_BETA = 1.25` temperature sharpening:** hurt chat/reasoning acceptance (`139.9 tok/s` vs `182.2 tok/s` at natural `beta = 1.0`). Solved cleanly with an `E_chain` Adaptive Backbone-First gate (`E_chain >= 6.0` → full depth-15 chain for code; `E_chain < 4.2` → full Best-First `beta=1.0` tree for chat).
   - **Short 4-gram / 6-gram Prompt-Copy on small prompts:** false-triggered on repetitive C17 boilerplate (`atomic_load_explicit`), hurting code continuation (`280` vs `316 tok/s`). Gating 8-gram Prompt-Copy to document/edit prompts (`prompt >= 180 tok`) gave zero false triggers on code (`315.8 tok/s`) while hitting **`437.17 tok/s`** on real C17 Code Edits.

---

## Active Roadmap (`Wave 7`)

- **Wave 7 (World-Record Prefill + INT8 KV + Batched `C=4` + OpenAI HTTP/SSE Server):**
  - Optimize Prefill NAX (`908 → 2,200–3,000+ tok/s`)
  - Per-head INT8 KV Cache on the 13 full-attention layers (`6.5 KB/tok`, beating oMLX `214 tok/s @ 16K`)
  - True batched multi-slot `C=4` (`650–900+ tok/s` aggregate, doubling TensorFold `424` / oMLX `408`)
  - Zero-dependency OpenAI HTTP/SSE server (`POST /v1/chat/completions`) + Blackfrost BF16 Quality Gate.
