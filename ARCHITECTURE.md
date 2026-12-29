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
| Target `k_proj`, `v_proj`, `lm_head` | `MGQ_I8_G128` | Zero-barrier HW `int8_t` + transposed `half[K/128, N]` (`8.125 bpw`) | `791.1 GB/s` HW NAX; exact target logits & KV projections |
| Target `lm_head_draft.weight` | `MGQ_I4_G128` | `0.69 GiB` 4-bit projection copy | Ultra-fast DFlash-2 draft logits |
| Target `embed_tokens` & norms | `MGQ_BF16` | Exact BF16 | Lossless token lookup & norms |
| DFlash-2 Assistant linears & conv proj | `MGQ_I4_G128` + `MGQ_I8_G128` (`df_sel_proj`) | 5-layer `Q/K/V/O/MLP/fc/aconv_proj/mconv_proj` | `1.48 GiB` total drafter footprint |

---

## 4. Hybrid KV Cache (`BF16` Sliding + `INT8` Full NoPE)

- **39 Sliding Layers (`l % 4 != 3`):** `BF16` 4096-slot ring buffer (`W=2048` active window + 16 tree slots so speculative writes never overwrite active context), fixed **`156 MiB`** regardless of context length.
- **13 Full-Attention NoPE Layers (`l % 4 == 3`):** Per-token per-head symmetric **`int8_t` + `half` scale** (`mg_qk_norm_rope_kv_i8`, `mg_compact_kv_layer_i8`, `mg_attn_gqa16_split_i8`, `mg_attn_nax_gqa16_split_i8`, `mg_attn_nax_prefill_gated_i8`). Cuts full-attention KV memory & DRAM bandwidth in **half** (`6.6 KiB/tok` → `288 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` @ 1M ctx**), enabling **`279.52 tok/s`** at 17K context and **`171.96 tok/s`** at 35K NIAH with `5/5` quality gate parity.

---

## 5. Speculative Execution Pipeline (`DFlash-2` + Adaptive Tree + Multi-Slot `C=4/C=8`)

1. **Verify Command Buffer (`M=16` for `C=1`, `M=16×C` for `C=2..8`, concurrent encoder):**
   - **`C=1` (`M=16`) — Full Native Hardware `W4A8_G128` + `W8A8_G128` NAX (`25.78 ms` for 52 layers + `LM_head`!):** Every producer kernel (`mg_rms_norm_gemma_i8`, `mg_post_norm_add_pre_norm_i8`, `mg_attn_reduce_gated_i8`, `mg_splitk_reduce_swiglu_i8`) quantizes activations on-the-fly per 128-element group (`1 simdgroup = 32 lanes × 4 = 128 elements`, **zero threadgroup barriers, zero extra dispatches**, `float32` group scales in `16 KiB` L1-resident `buf_act_sc`) directly into `int8_t` (`2×` less activation DRAM). All 52 layers (`q/gate/o/mlp_gate/mlp_up/mlp_down` in `int8_t × int4b_format → int32_t`, `k/v/lm_head` in `int8_t × int8_t → int32_t`) execute on Metal 4 integer NAX `16×64×128 sg4` with **`64/64` bit-exact greedy parity** vs plain `BF16`-activation `M=1` GEMV!
   - **`C=2..8` (`M=32..128`) — Optimal `W4A16` `32×32×128 sg2 Split-K` NAX (`65.33 ms` `C=4`, `122.64 ms` `C=8`):** At `M >= 32`, `32×32×128 sg2` (`64` threads/TG, `2×` occupancy, `62.3 TFLOPS`) outperforms `W4A8` `32×64 sg4` (`70.07 ms` on `C=4`) across `Q/Gate`, `O_proj`, `MLP Gate+Up` (fused `mg_splitk_reduce_swiglu`), and `MLP Down`, plus `16×64×128 SK=4` on `K/V`.
   - Taps hidden states at `target_layer_ids = [1, 13, 25, 37, 49]` into `df_taps` (`5 × 6656`) and runs Metal 4 NAX `32×32` FlashAttention (`>= 512` ctx).
   - Computes target `lm_head` (`W8A8_G128` `SK=2` + fused `mg_splitk_reduce_argmax` for `C=1`; `32×32×128` + `mg_softcap_argmax` for `C>1`).
2. **Exact Lossless Tree Walk + Smart `10→8-Gram` Prompt-Copy (CPU):**
   - Walks the verified 15-node tree along exact target argmax matches (`1..16` tokens committed per step).
   - Enters zero-draft Prompt-Copy mode only on a `10-gram` match inside the prompt (preventing false triggers on long generative code), then allows `8-gram` continuation while `copy_streak >= 1` (`542.0 tok/s` `C=1` Edit, `860.9 tok/s` `C=4` Edit, `915.1 tok/s` `C=8` Edit).
3. **Merged Batched Context-Update + Draft Command Buffer (`4.33–4.42 ms` `C=1`, `4.88 ms` @ 17K, `3.4–10.7 ms` `C=4`):**
   - Compacts any non-contiguous winning tree rows in KV caches (`mg_compact_kv_layer` / `_i8`), gathers all active slots' winning tap rows via `mg_gather_df_taps`, and runs **one batched `df_fc` + 5-layer K/V context update** (`encode_df_context_update_batch`).
   - Runs all 5 DFlash-2 draft layers + `lm_head_draft` + `df_sel_proj` in native **`W4A8_G128` / `W8A8_G128`** (`mg_df_conv_prep_i8`, `mg_df_attn_i8`, and **Metal 4 NAX `32×32` `mg_df_attn_nax_split` + `mg_df_attn_reduce_i8`** for `eff_len >= 512`, cutting long-context draft attention by `~3.5×`!), fused top-k, and GPU Adaptive 15-Node Backbone-First Tree Builder (`mg_df_tree_build`).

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
