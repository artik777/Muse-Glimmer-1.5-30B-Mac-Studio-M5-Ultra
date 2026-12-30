# Architecture — `glimmer_metal` (Pure Metal 4.0 NAX Engine)

## 1. Design Philosophy

`glimmer_metal` is a zero-dependency C++20 / Objective-C++ + raw **Metal 4.0 (`MTLLanguageVersion4_0`)** inference engine written from scratch specifically for **Muse-Glimmer-1.5-30B** + **DFlash-2** on **Apple M5 Ultra** (80-core GPU with Neural Accelerator Tensor Units — NAX, 256 GiB Unified Memory).

Key architectural choices driven by hardware micro-benchmarks on M5 Ultra silicon:
- **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — all `.metal` shaders compile directly via `[MTLDevice newLibraryWithSource:options:error:]` with `MTLLanguageVersion4_0` in `~0.3 s`.
- **Native Wired `MTLBuffer` + 256-Byte Aligned `MGQ4` Container** — parallel `pread()` loads the `16.66 GiB` model in `0.46–0.90 s` into `MTLResourceStorageModeShared`, eliminating cold `mmap NoCopy` page-fault stalls and unlocking **`847.2 GB/s`** real GEMV bandwidth (`+13%` over `mmap NoCopy`'s `749.4 GB/s`, against `904.5 GB/s` theoretical 1 GiB sustained DRAM read ceiling).
- **Hardware `metal::int4b_format` Zero-Barrier NAX GEMM (`MGQ_I4_G128`)** — instead of unpacking 4-bit weights into threadgroup SRAM with barriers (`215–531 GB/s`), weights are packed directly as two's-complement signed 4-bit nibbles (`[-8..+7]`) with transposed `half[K/128, N]` scales. The Metal 4 NAX tensor unit reads `metal::int4b_format` directly from device memory with **zero SRAM staging and zero threadgroup barriers**, hitting **`806.5 GB/s` (`50.05 TFLOPS`, `0.085 ms`)** on `6656 × 19968` at `M=16` (`SK=8`).

---

## 2. Exact Muse-Glimmer-1.5-30B Math Specification

Implemented in [`shaders/mg_common.h`](shaders/mg_common.h), [`shaders/mg_ops.metal`](shaders/mg_ops.metal), and [`shaders/mg_attn.metal`](shaders/mg_attn.metal):

| Parameter | Value |
|---|---|
| Layers | `52` (`39` sliding attention `W=2048`, RoPE `theta=500000.0` half-split NeoX + `13` full attention NoPE on `l % 4 == 3`) |
| Dimensions | `H = 6656`, `I = 19968`, `32 Q / 2 KV` heads (`GQA = 16`), `head_dim = 128`, `vocab = 202,048` |
| Embedding Norm | Weightless RMSNorm (`eps = 1e-5`) on target; **raw** unnormalized `embed_tokens` for DFlash-2 assistant |
| Layer Norms | Gemma `(1.0 + w)` RMSNorm on `input_layernorm` (`1e-5`), `post_attention_layernorm` (`1e-8`), `pre_feedforward_layernorm` (`1e-5`), `post_feedforward_layernorm` (`1e-8`) |
| Final & Assistant Norms | Plain `w` RMSNorm (no `+1.0`) |
| QK-Norm & Scaling | Weightless RMSNorm on Q & K, `Q *= 3.87`, `sm_scale = 1 / sqrt(128)` |
| Attention Gate | `sigmoid(gate_proj) * attn_out` prior to `o_proj` |
| Target Logits | `out_mult = 0.19611613513818404`, `softcap = 20.0 * tanh(x / 20.0)` |
| DFlash-2 Assistant Logits | `out_mult = 1.0`, no softcap |

---

## 3. `MGQ4v4-GPTQ` (`H512`), `MGQ8` (`W8A8`), `MGQ4v3` (`G256`) & `MGQ4v2` (`G128`) Weight Formats (`src/mgq_format.hpp`)

Single-file 256-byte aligned container supporting **arbitrary per-tensor mixing** of `MGQ_I4_H512` (4.000 bpw) and `MGQ_I8_H512` (8.000 bpw) produced by [`tools/quantize_mgq.cpp`](tools/quantize_mgq.cpp) (36-core native, `5.1 s` for `MGQ8`) and [`tools/quantize_gptq.mm`](tools/quantize_gptq.mm) (Apple AMX `Accelerate` BLAS/LAPACK Block-128 Hessian GPTQ + RHT-512):

| Tensor Group | `MGQ4v4-GPTQ` (`16.20 GiB`, `97.42%` Fidelity) | `MGQ8` (`27.84 GiB`, `99.93%` Fidelity) | `MGQ4v3` (`G256`) / `MGQ4v2` (`G128`) | Role |
|---|---|---|---|---|
| Target `q/gate/o/mlp` projections | `MGQ_I4_H512` (`RHT-512` + Block-128 Hessian GPTQ, `4.000 bpw`, FP32 `W_sc[N]`) | `MGQ_I8_H512` (`RHT-512`, `8.000 bpw`, FP32 `W_sc[N]`) | `MGQ_I4_G256` / `MGQ_I4_G128` | Zero-inner-loop **`209.1 TFLOPS`** NAX (`3,071 tok/s` prefill, **`1,453 tok/s`** `C=8` on `MGQ4v4-GPTQ`; **`3,049 tok/s`** prefill, **`1,221 tok/s`** `C=8` on `MGQ8`!) |
| Target `k_proj`, `v_proj`, `lm_head` | `MGQ_I8_H512` (`8.000 bpw`) | `MGQ_I8_H512` (`8.000 bpw`) | `MGQ_I8_G256` / `MGQ_I8_G128` | Exact target logits & KV projections |
| Target `lm_head_draft.weight` | `MGQ_I4_H512` (`0.67 GiB`) | `MGQ_I4_H512` (`0.67 GiB`) | `MGQ_I4_G256` / `MGQ_I4_G128` | Ultra-fast DFlash-2 draft logits |
| Target `embed_tokens` & norms | `MGQ_BF16` | `MGQ_BF16` | `MGQ_BF16` | Lossless token lookup & norms |
| DFlash-2 Assistant linears & conv proj | `MGQ_I4_H512` + `MGQ_I8_H512` (`1.44 GiB`) | `MGQ_I4_H512` (`1.44 GiB`, or `MGQ8` `2.68 GiB`) | `MGQ_I4_G256` / `MGQ_I4_G128` | 5-layer `Q/K/V/O/MLP/fc/aconv_proj/mconv_proj` |

- **In-Register Block-512 Randomized Fast Walsh-Hadamard Transform (`mg_rht512_reg` in `shaders/mg_common.h`):** Deterministic Rademacher ±1 sign flip (`(idx * 0x9E3779B1u) ^ (idx >> 3)`) + 9-stage FWHT executed entirely in simdgroup registers (4 local stages + 5 `simd_shuffle_xor` stages, zero TG memory, zero barriers, `~0.25 ms` across all 52 layers at `M=16`). Eliminates activation outliers so per-row `int8_t` activations (`A8`) are **99.93% lossless (`KL = 0.00070`)**, enabling `dynamic_extent` K per-channel NAX at **`209.1 TFLOPS`** (`2.02×` faster than `G256`'s `103.7 TFLOPS`!).
- **Apple AMX Block-128 Hessian GPTQ (`tools/quantize_gptq.mm`):** Collects exact BF16 layer inputs (`collect_bf16_layer_inputs`) across diverse multi-domain calibration sequences, forms rotated Hessians `H = (1/M) X_rot^T X_rot` via `cblas_ssyrk`, computes upper-triangular inverse Cholesky `U^T U = (H + 0.01·diag_mean·I)^{-1}` via `spotrf_`/`spotri_`/`spotrf_`, and applies Block-128 GPTQ error feedback with `cblas_sgemm` — cutting 4-bit `MGQ4v4` KL divergence by **`2.16×`** (`0.05646 → 0.02611`, **`97.42%` Fidelity**, **`32/32` Top-1**) at zero inference cost!

---

## 4. Hybrid KV Cache (`BF16` Sliding + `INT8` Full NoPE)

- **39 Sliding Layers (`l % 4 != 3`):** `BF16` 4096-slot ring buffer (`W=2048` active window + 16 tree slots so speculative writes never overwrite active context), fixed **`156 MiB`** regardless of context length.
- **13 Full-Attention NoPE Layers (`l % 4 == 3`):** Per-token per-head symmetric **`int8_t` + `half` scale** (`mg_qk_norm_rope_kv_i8`, `mg_compact_kv_layer_i8`, `mg_attn_gqa16_split_i8`, `mg_attn_nax_gqa16_split_i8`, `mg_attn_nax_prefill_gated_i8`). In Wave 14, `mg_attn_nax_prefill_gated` (BF16 sliding) and `mg_attn_nax_prefill_gated_i8` (INT8 full) were upgraded to **Direct-Device GQA-16 Full-Reuse `32×64 sg4` NAX FlashAttention** (all 16 Q-heads × 2 rows share 1 strided `device` K/V tile directly in hardware `bfloat × bfloat` and `bfloat × int8_t` NAX with zero `smKV` copy and 64-aligned sliding `k_min` for zero ring wrap — **`2.55×` faster**: `78.6 → 30.8 ms` on 39 sliding layers and `154.9 → 61.5 ms` on 13 full layers at 16K!). Cuts full-attention KV memory & DRAM bandwidth in **half** (`6.6 KiB/tok` → `288 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` @ 1M ctx**), enabling **`1,665–1,713 tok/s`** cold prefill up to 18K and **`5/5`** quality gate parity.

---

## 5. Speculative Execution Pipeline (`DFlash-2` + Adaptive Tree + Multi-Slot `C=4/C=8`)

1. **Zero-Bubble `MTLEvent` Pipelined Verify Command Buffer (`M=16` for `C=1`, `M=16×C` for `C=2..8`, `commandBufferWithUnretainedReferences`):**
   - **Zero-Bubble Draft → Verify GPU Pipelining:** `cb_draft` writes `df_out_tree` on GPU, signals `pipe_event`, and commits **without `[cb_draft waitUntilCompleted]`**. `cb_verify` encodes `[cb encodeWaitForEvent:pipe_event]` and reads `tokens`, `depth`, and `anc_mask` directly from `df_out_tree` on GPU — completely hiding `~0.6 ms` of Verify CPU encoding behind Draft GPU execution (`0.34 ms/step` total CPU overhead!).
   - **`C=1` (`M=16`) — Full Native Hardware `W4A8_G256` / `W8A8_G256` (or `G128`) NAX (`22.51 ms` GPU for 52 layers + `LM_head`!):**
     - **Tail-Free `16×32×256 sg2` + `16×64×256 sg2` Split-K NAX:** `16×32 sg2` (64 threads/TG) eliminates `16×64 sg4` tail stalls on `K/V` (`874 GB/s`), `O_proj`, `MLP Down` (`759 GB/s`), and DFlash-2, while `16×64 sg2` maximizes activation reuse & DRAM streaming on `MLP Gate+Up` (`742 GB/s`) and `LM_head` (`845.5 GB/s`).
     - Every producer kernel (`mg_rms_norm_gemma_i8_g256`, `mg_post_norm_add_pre_norm_i8_g256`, `mg_attn_gqa16_fused_i8`, `mg_splitk_reduce_swiglu_i8_g256`) quantizes activations on-the-fly per 256-element group (`1 simdgroup = 32 lanes × 8`, zero barriers, `float32` group scales) directly into `int8_t`.
     - **Fused Target Split-K QKV + QK-Norm + RoPE + KV write (`mg_sk_reduce_qk_rope_kv` / `_i8`):** eliminates 156 reduce dispatches + 52 barriers/step.
     - **Logical-Position-Aligned 256-TG Single-Pass Fused Short-Context Attention + Sigmoid Gate + `I8_G256`/`I8_G128` (`mg_attn_gqa16_fused_i8` / `_kv8` for `eff_len < 512`):** 4 simdgroups/TG split keys by fixed 16-token logical position blocks `((lpos >> 4) & 3) == sg`, eliminating 52 MB `part_o` DRAM writes + 52 barriers + 52 reduce dispatches while guaranteeing **100% bit-exact softmax reduction order** between `M=1` sequential decode and `M=16` speculative tree verify (`640/640` exact parity across 5 prompts × 2 models!).
     - **Exact-Divisor `MLP Gate+Up` `SK=2` (`G256` → 13 groups/TG exact!) / `SK=4` (`G128`), `MLP Down` `SK=8` (`G256`) / `SK=16` (`G128`), and `SK=1` `lm_head`** (3,156 N-tiles already saturate 80 cores 40×, halving `buf_sk_part` traffic `25.8 → 12.9 MB`).
   - **`C=4 / C=8` (`M=64 / M=128`) & Turbo Prefill (`max_batch = 2048`) — Full Hardware `W4A8_G256` `64×64×256 sg8` with Double-Buffered TG Scale Cache (`101.7–105.0 TFLOPS`!):**
     - `mg_w4a8_g256_hw_nax_64x64_sk` / `mg_w8a8_g256_hw_nax_64x64_sk` (`sg8`, double-buffered `threadgroup float s_sr[2][64], s_ar[2][64]`) + fused `mg_sk_reduce_post_add_pre_i8_g256` + fused `mg_attn_gqa16_fused_i8` + full `W4A8_G256` batched DFlash-2 (`mg_df_conv_prep_i8_g256_batch` + `mg_df_attn_i8_g256` + `64×64 sg8` `lm_head_draft`) cuts `C=4` step time from `75.5 → 52.2 ms` (`806.4 tok/s` Code, **`1,036.5 tok/s`** Code Edit!) and `C=8` step time from `139.3 → 96.9 ms` (`832.6 tok/s` Code, **`1,118.3 tok/s`** Code Edit!) with **`256/256`** heterogeneous slot-isolation parity!
     - `mg_w4a8_g256_hw_nax_64x64_sg8_bf16` + Direct-Device GQA-16 `32×64 sg4` NAX FlashAttention + `W4A8_G256` `encode_df_context_update` lifts 28B dense cold prefill to **`1,511 tok/s` (1K) · `1,684 tok/s` (4K) · `1,713 tok/s` (8K) · `1,676 tok/s` (16K)**!
   - **Exact Lossless Speculative Tree Sampling (`--temp`, `--top-p`, `--top-k`, `--seed`):** Computes GPU Top-64 target logits (`mg_sk_reduce_topk64_p1`/`_p2`), builds temperature-calibrated DFlash-2 trees (`mg_df_tree_build`), and performs position-keyed exact target distribution sampling (`sample_top64`), verified **`64 / 64` bit-exact** against plain `M=1` sampling!
2. **Exact Lossless Tree Walk + Smart `10→8-Gram` Prompt-Copy (CPU):**
   - Walks the verified 15-node tree along exact target argmax (or sampled token) matches (`1..16` tokens committed per step).
   - Enters zero-draft Prompt-Copy mode only on a `10-gram` match inside the prompt (preventing false triggers on long generative code), then allows `8-gram` continuation while `copy_streak >= 1` (`556.7 tok/s` `C=1` Edit, `892.6 tok/s` `C=4` Edit, `964.2 tok/s` `C=8` Edit).
3. **Turbo Merged Context-Update + Draft Command Buffer (`3.68 ms` GPU `C=1`, `4.06 ms` GPU @ 16K!):**
   - Compacts any non-contiguous winning tree rows in KV caches (`mg_compact_kv_layer` / `_i8`), gathers winning tap rows, and runs `df_fc` + 5-layer K/V context update (with exact 32-row padded `stride_rows` for zero cross-layer overlap!).
   - Runs all 5 DFlash-2 draft layers + `SK=1` `lm_head_draft` + `df_sel_proj` in native **`W4A8_G256` / `W8A8_G256`** — including fused `mg_rms_norm_bf16_i8_g256` (enabling `W4A8` on all 10 `aconv_proj`/`mconv_proj`), `mg_sk_reduce_df_qk_norm_rope_kv` (-15 dispatches, -5 barriers), `mg_sk_reduce_df_conv_finish_add` (-10 dispatches, -10 barriers), `df_mlp_sk=2`, **Metal 4 NAX `32×32` `mg_df_attn_nax_split`** for `eff_len >= 512`, race-free Top-K (`win_i`), and GPU Adaptive 15-Node Backbone-First Tree Builder (`mg_df_tree_build`).

---

## 6. Directory Layout

```text
.
├── Makefile
├── src/
│   ├── main.mm               # CLI entrypoint, batched C=4/C=8 harness & --worker daemon
│   ├── glimmer_model.hpp     # Engine API, GenStats & BatchStats
│   ├── glimmer_model.mm      # Metal 4 runtime, INT8 KV, DFlash-2 & batched C=1..8 engine
│   ├── mgq_format.hpp        # MGQ4 / MGQ4v2 256B-aligned binary container spec
│   └── safetensors.hpp       # Zero-copy BF16 safetensors loader
├── shaders/
│   ├── mg_common.h           # Architecture constants & parameter structs
│   ├── mg_ops.metal          # Fused RMSNorm, QK-norm+RoPE+KV (BF16/INT8), compact, SwiGLU, argmax
│   ├── mg_gemm_nax.metal     # BF16 GEMV & Metal 4 NAX GEMM
│   ├── mg_quant_nax.metal    # uint4 GEMV, HW int4b_format & int8_t G128 SK & 32x32x128 NAX
│   ├── mg_attn.metal         # GQA=16 Split-K & Metal 4 NAX 32x32 FlashAttention (BF16 & INT8 KV)
│   └── mg_dflash2.metal      # DFlash-2 taps, gather, convs, cross-attn, top-k & adaptive tree builder
├── tools/
│   ├── quantize_mgq.cpp      # 36-core native C++20 MGQ4v2 quantizer (4.55 s)
│   ├── run_prompt.py         # Chat-template & tokenizer wrapper
│   ├── glimmer_server.py     # Dynamic micro-batching (C=1..8) OpenAI HTTP/SSE server (/v1/chat/completions, /v1/completions, /v1/stats)
│   └── verify_quality.py     # 5-gate Blackfrost quality, parity, C17 compile & 16K NIAH suite
├── bench/                    # Apple M5 Ultra Metal 4 silicon, NAX & C=4 breakdown micro-benchmarks
└── docs/
    └── EXPERIMENTS.md        # Wave-by-wave optimization & negative-results log
```
