# Optimization Chronology & Negative Results (`Wave 0 → Wave 8`)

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
| `bench/tune_prefill_and_c4.mm` — `M=512` Prefill & `M=64` C=4 `32×32×128 sg2` HW `int4b_format` | **`2.186 ms` (`62.3 TFLOPS`, `1.88×` vs `32×64×64`)** | Eliminates register spills; delivers `1,075.2 tok/s` cold prefill on 28B dense active params (`~73%` of M5U BF16 compute ceiling) |
| `bench/profile_c4_breakdown.mm` — `C=4` (`M=64`) 52-layer Verify CB kernel breakdown | **`K+V` (`9.67 → 2.43 ms`) & `MLP Down` (`28.38 → 22.32 ms`)** | Identified 16-TG stall on `K/V` (`N=256`) and `SK=1` stall on `MLP Down` (`K=19968`); switching both to `16×64 SK=4` unlocked `443.7 tok/s` `C=4` Code & `695.2 tok/s` `C=4` Edit |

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
| **Wave 6** | GPU Adaptive 15-Node Backbone-First Tree + Metal 4 NAX FlashAttention (`32×32`) + Fused `sk_reduce_topk_p1` + 8-Gram Prompt-Copy | `315.76 tok/s` *(Edit: `437.17`)* | **`181.22 tok/s`** | `27.79 ms` | `4.50 ms` *(Edit: `1.66 ms`)* | `10.20` / `6.01` *(Edit: `13.42`)* | Beats oMLX Code Edit (`437.2` vs `428`), TensorFold (`316.7` vs `308`), oMLX Code (`298`); **16K NIAH PASS** |
| **Wave 7 (`v1.0.0`)** | Prefill Turbo `32×32×128 sg2` + `4096` Sliding Ring Fix + True Batched `C=4/C=8` + Batched DFlash-2 Draft + OpenAI HTTP/SSE Server + `5/5` Gate | `315.8–316.7` *(16K: `199.7`)* | `181.22 tok/s` | `27.70 ms` *(C4: `82.2`, C8: `129.2`)* | `1.66–4.50 ms` *(C4: `5.3–14.1`)* | `10.20` / `6.01` *(Edit: `13.42`)* | `C=4` Edit: `587.1`, `C=8` Code: `497.5`, `C=8` Edit: `739.4`; `5/5` Quality Gate PASS |
| **Wave 8 (`v1.1.0`)** | **INT8 Full-Attn KV (`2×` smaller) + `C=4` `16×64 SK=4` K/V & MLP Down + Batched DFlash-2 Ctx Update (`mg_gather_df_taps`) + Smart `10→8-Gram` Prompt-Only Copy** | 🏆 **`314.8–316.7`** *(17K: **`279.5`**, 35K: **`172.0`**)* | 🏆 **`183.73 tok/s`** | 🏆 **`27.60 ms`** *(17K: **`36.01`**, C4: **`74.24`**)* | **`1.53–4.53 ms`** *(C4: **`4.32–14.17`**)* | **`10.20` / `6.08`** *(Edit: **`14.17`**, 17K: **`11.59`**)* | 🏆 **Sweeps all M5U world records:** `17K` `279.5 tok/s` (`+30.6%` > oMLX), `C=4` Code `443.7 tok/s` (> TensorFold `424`), `C=1` Edit `462.1`, `C=4` Edit `695.2`, `C=8` Edit `795.1`; `5/5` Gate + `35K` NIAH + `64/64` C=4 isolation PASS |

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

7. **Wave 7 Bug Catch & Negative Results:**
   - **Sliding Ring Buffer Size `2048` vs `4096` (Fixed!):** Using a 2048-slot ring for `W=2048` caused 16-node speculative tree writes at `pos0..pos0+15` to overwrite the oldest 15 tokens of the sliding window at `pos0 >= 2048`. Expanding the sliding ring to `4096` (`+40 MiB` across 39 layers) eliminated window corruption and boosted 15.2K-context code decode from `174.4 → 199.66 tok/s` (`accept 7.08 → 7.97`).
   - **Negative Result — `bfloat16` Split-K Partials (`p16`) vs `float32`:** Converting `SK=16` partial sums to 7-bit-mantissa `bfloat` before reduction saved `<0.1 ms` (`27.79` vs `27.70 ms`) because scalar stores negated half the bandwidth savings, while causing a 1-token argmax divergence at token 51 in Gate 2/5 (`50/64`). Restoring exact `float32` Split-K partials immediately restored **`64 / 64` 100% lossless parity (`5 / 5` Quality Gate PASS)** at the same `27.70 ms` Verify CB!

8. **Wave 8 Findings (INT8 Full-Attn KV + `C=4` Bottleneck Breakdown + Prompt-Only `10→8-Gram` Copy):**
   - **INT8 Full-Attn KV (`13` NoPE layers, `int8_t` + per-head `half` scales):** Halved full-attention KV memory (`288 MiB` @ 20K, `393.7 MiB` @ 36K, `~6.6 GiB` @ 1M ctx) and DRAM traffic with ZERO quality degradation (`5/5` Quality Gate PASS, BF16 Top-1 `328==328`, `64/64` lossless parity, `16K` & `35K` NIAH PASS) and zero short-context slowdown (`27.60–27.86 ms` Verify CB).
   - **Smart Prompt-Only `10-gram → 8-gram` Copy:** Indexing generated tokens in Wave 6–7 caused 4 false copy triggers on repetitive long-context C17 code (`accept` dropped to `7.97`). Indexing ONLY prompt tokens and requiring a `10-gram` match to enter copy mode (then `8-gram` while `copy_streak >= 1`) eliminated all false triggers on 17K code (`accept = 11.59`, **`279.52 tok/s`**!) while simultaneously lifting Code Edit (`437.2 → 462.11 tok/s`, `accept = 14.17`).
   - **`C=4` (`M=64`) Split-K & Batched Ctx Update:** `bench/profile_c4_breakdown.mm` showed `K/V` (`N=256`, `32×32 SK=1`) launched only 16 TGs on an 80-core GPU (`9.67 ms` alone, stalling `Q+Gate+K+V` at `23.00 ms`). Switching `K/V` and `MLP Down` (`K=19968`) to `16×64 SK=4` + batching DFlash-2 context updates across all active slots via `mg_gather_df_taps` (`4.32 ms` for all 4 slots!) cut `C=4` Verify CB from `82.2 → 74.24 ms` and pushed `C=4` Code to **`443.69 tok/s`** and `C=4` Edit to **`695.24 tok/s`**.

---

## Future Directions (`v1.2+`)

- **FITQ 2.0 (`Morrowmake/fitq`, `3.75 bpw` + `+0 B healing`)** optional weight backend evaluated head-to-head against `MGQ4v2` (`I4_G128` + `I8_G128`) on the same Blackfrost DERISKED weights (`~10%` smaller memory footprint for potential `350+ tok/s` `C=1` Code).
- **Continuous-Batching HTTP Scheduler** in `tools/glimmer_server.py` wiring concurrent OpenAI API requests directly into `generate_batch_greedy` (`C=4/C=8` for `440–795 tok/s` live aggregate serving).
