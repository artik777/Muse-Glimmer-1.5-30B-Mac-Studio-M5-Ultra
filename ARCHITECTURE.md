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

## 3. `MGQ4 v2` Quantized Weight Format (`src/mgq_format.hpp`)

Single-file 256-byte aligned container produced by our 36-core native C++20 quantizer [`tools/quantize_mgq.cpp`](tools/quantize_mgq.cpp) (`4.59 s` target / `0.44 s` assistant):

| Tensor Group | Format | Precision / Layout | Role |
|---|---|---|---|
| Target `q/gate/o/mlp` projections | `MGQ_I4_G128` | 5-point MSE-clipped signed `int4b_format` (`4.125 bpw`), transposed `half[K/128, N]` scales | Zero-SRAM zero-barrier HW NAX (`806.5 GB/s`) |
| Target `k_proj`, `v_proj`, `lm_head` | `MGQ_Q8_G64` | Affine `uint8` + `half2(scale, bias)` per 64 (`8.50 bpw`) | High-precision KV & exact target logits |
| Target `lm_head_draft.weight` | `MGQ_I4_G128` | `0.69 GiB` 4-bit projection copy | Ultra-fast DFlash-2 draft logits |
| Target `embed_tokens` & norms | `MGQ_BF16` | Exact BF16 | Lossless token lookup & norms |
| DFlash-2 Assistant linears & conv proj | `MGQ_I4_G128` | 5-layer `Q/K/V/O/MLP/fc/aconv_proj/mconv_proj` | `1.48 GiB` total drafter footprint |

---

## 4. Speculative Execution Pipeline (`DFlash-2`)

1. **Verify Command Buffer (`M=16`, concurrent encoder):**
   - Runs all 52 target layers over `[anchor, draft_1..draft_15]` using Split-K HW `int4b_format` NAX (`SK=8`), fused `mg_splitk_reduce_swiglu`, fused `mg_post_norm_add_pre_norm`, and Split-K `GQA=16` attention.
   - Taps hidden states at `target_layer_ids = [1, 13, 25, 37, 49]` into `df_taps` (`5 × 6656`).
   - Computes target `lm_head` (`Q8_G64`) + `mg_softcap_argmax`.
2. **Exact Greedy Verification (CPU/GPU sync):**
   - Accepts the longest exact prefix matching target argmax + 1 bonus token (`1..16` tokens committed per step).
3. **Merged Context-Update + Draft Command Buffer (`4.71 ms`):**
   - Projects committed `df_taps` through assistant `fc` and appends to the 5-layer assistant KV cache.
   - Runs the 5-layer DFlash-2 block-diffusion drafter (`mg_df_block_embed` + `mg_df_attn` + `mg_df_conv_prep/finish_add`), `lm_head_draft`, and 2-pass top-k/bigram walk (`mg_df_topk_p1`, `mg_df_topk_p2`, `mg_df_walk`) to emit the next 15 draft tokens.

---

## 5. Directory Layout

```text
.
├── Makefile
├── src/
│   ├── main.mm               # CLI entrypoint & benchmark harness
│   ├── glimmer_model.hpp     # Engine API & stats structs
│   ├── glimmer_model.mm      # Metal 4 runtime, graph encoder, DFlash-2 loop
│   ├── mgq_format.hpp        # MGQ4 / MGQ4v2 256B-aligned binary container spec
│   └── safetensors.hpp       # Zero-copy BF16 safetensors loader
├── shaders/
│   ├── mg_common.h           # Architecture constants & parameter structs
│   ├── mg_ops.metal          # Fused RMSNorm, QK-norm+RoPE+KV, SwiGLU, softcap argmax
│   ├── mg_gemm_nax.metal     # BF16 GEMV & Metal 4 NAX GEMM
│   ├── mg_quant_nax.metal    # uint4 GEMV, Q4/Q8 SK NAX, HW int4b_format G128 NAX
│   ├── mg_attn.metal         # GQA=16 Split-K FlashAttention + reduce
│   └── mg_dflash2.metal      # DFlash-2 taps, convs, cross-attn, top-k & walk kernels
├── tools/
│   ├── quantize_mgq.cpp      # 36-core native C++20 MGQ4v2 quantizer (4.59 s)
│   └── run_prompt.py         # Chat-template & tokenizer wrapper
├── bench/                    # Apple M5 Ultra Metal 4 silicon & NAX micro-benchmarks
└── docs/
    └── EXPERIMENTS.md        # Wave-by-wave optimization & negative-results log
```
