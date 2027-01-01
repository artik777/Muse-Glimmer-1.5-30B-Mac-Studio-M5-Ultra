#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "glimmer_model.hpp"
#include "mgq_format.hpp"
#include "safetensors.hpp"
#include "../shaders/mg_common.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace mg {

struct WeightView {
    id<MTLBuffer> buf = nil;
    NSUInteger offset = 0;
    NSUInteger sb_offset = 0;
    uint32_t dtype = MGQ_BF16;
    uint64_t byte_len = 0;
};

struct LayerWeights {
    WeightView input_ln;
    WeightView q_proj;
    WeightView k_proj;
    WeightView v_proj;
    WeightView attn_gate;
    WeightView o_proj;
    WeightView post_attn_ln;
    WeightView pre_ffn_ln;
    WeightView mlp_gate;
    WeightView mlp_up;
    WeightView mlp_down;
    WeightView post_ffn_ln;
};

struct LayerKV {
    id<MTLBuffer> k = nil;
    id<MTLBuffer> v = nil;
    id<MTLBuffer> ks = nil; // half[stride, 2] per-token per-head scales when is_i8 == true
    id<MTLBuffer> vs = nil;
    uint32_t stride = 0;
    uint32_t ring_mask = 0; // 0 = full attention, power-of-2 - 1 = sliding
    bool is_sliding = true;
    bool is_i8 = false;     // true for 13 full-attention NoPE layers (2x smaller memory & DRAM reads!)
};

struct DfLayerWeights {
    WeightView input_ln;
    WeightView aconv_base;
    WeightView aconv_proj;
    WeightView q_proj, k_proj, v_proj, o_proj;
    WeightView q_norm, k_norm;
    WeightView post_attn_ln;
    WeightView mconv_base;
    WeightView mconv_proj;
    WeightView mlp_gate, mlp_up, mlp_down;
};

struct DfTapArgsHost { uint32_t rows, tap_idx; };
struct DfEmbedArgsHost { uint32_t anchor_tok, mask_tok; };
struct DfQkRopeArgsHost { uint32_t rows, pos0, mode; };
struct DfAttnArgsHost { uint32_t pos0; float sm_scale; uint32_t sc_row_off = 0u; uint32_t sc_row_stride = 16u; };
struct DfAttnNaxArgsHost { uint32_t pos0, splits; float sm_scale; };
struct DfTopkArgsHost { uint32_t vocab, rows, chunks; };
struct DfWalkArgsHost { uint32_t slots, vocab, anchor_tok, max_nodes; };

struct GlimmerEngine::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLEvent> pipe_event = nil;
    uint64_t pipe_val = 0;
    id<MTLLibrary> lib = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_embed_norm = nil;
    id<MTLComputePipelineState> pso_rms_norm = nil;
    id<MTLComputePipelineState> pso_rms_norm_i8 = nil;
    id<MTLComputePipelineState> pso_rms_norm_i8_g256 = nil;
    id<MTLComputePipelineState> pso_rms_norm_i8_h512 = nil;
    id<MTLComputePipelineState> pso_rms_norm_bf16_i8 = nil;
    id<MTLComputePipelineState> pso_rms_norm_bf16_i8_g256 = nil;
    id<MTLComputePipelineState> pso_rms_norm_bf16_i8_h512 = nil;
    id<MTLComputePipelineState> pso_touch_slab = nil;
    id<MTLComputePipelineState> pso_post_add_pre = nil;
    id<MTLComputePipelineState> pso_post_add_pre_i8 = nil;
    id<MTLComputePipelineState> pso_post_add_pre_i8_g256 = nil;
    id<MTLComputePipelineState> pso_post_add_pre_i8_h512 = nil;
    id<MTLComputePipelineState> pso_post_add_pre_i8_h512_tap = nil;
    id<MTLComputePipelineState> pso_sk_post_add_pre_i8_g256 = nil;
    id<MTLComputePipelineState> pso_sk_post_add_pre_i8_h512 = nil;
    id<MTLComputePipelineState> pso_sk_post_add_pre_i8_h512_tap = nil;
    id<MTLComputePipelineState> pso_quant_i8_g256_row = nil;
    id<MTLComputePipelineState> pso_quant_i8_g128_row = nil;
    id<MTLComputePipelineState> pso_quant_i8_h512_row = nil;
    id<MTLComputePipelineState> pso_quant_bf16_i8_g256 = nil;
    id<MTLComputePipelineState> pso_quant_bf16_i8_h512 = nil;
    id<MTLComputePipelineState> pso_swiglu_bf16_i8_g256 = nil;
    id<MTLComputePipelineState> pso_swiglu_bf16_i8_h512 = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_gemv = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_gemv = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_lm_head = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_lm_head_argmax_p1 = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_gemv = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_gemv = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_lm_head = nil;
    id<MTLComputePipelineState> pso_w4a8_g128_gemv = nil;
    id<MTLComputePipelineState> pso_w4a8_g128_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_w8a8_g128_gemv = nil;
    id<MTLComputePipelineState> pso_w8a8_g128_lm_head = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_i8 = nil;
    id<MTLComputePipelineState> pso_sk_qk_rope_kv = nil;
    id<MTLComputePipelineState> pso_sk_qk_rope_kv_i8 = nil;
    id<MTLComputePipelineState> pso_sigmoid_mul = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_softcap_argmax = nil;

    id<MTLComputePipelineState> pso_gemv = nil;
    id<MTLComputePipelineState> pso_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_lm_head_gemv = nil;
    id<MTLComputePipelineState> pso_nax_16x64 = nil;
    id<MTLComputePipelineState> pso_nax_64x64 = nil;

    // Q4_G64 & Q8_G64 pipelines
    id<MTLComputePipelineState> pso_q4_gemv = nil;
    id<MTLComputePipelineState> pso_q4_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_q8_gemv = nil;
    id<MTLComputePipelineState> pso_q8_lm_head = nil;
    id<MTLComputePipelineState> pso_q4_nax_16x64 = nil;
    id<MTLComputePipelineState> pso_q4_nax_64x64 = nil;
    id<MTLComputePipelineState> pso_q8_nax_16x64 = nil;
    id<MTLComputePipelineState> pso_q8_nax_64x64 = nil;
    id<MTLComputePipelineState> pso_q8_nax_16x64_f32 = nil;
    id<MTLComputePipelineState> pso_q4_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_q8_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_sk_reduce_bf16 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_bf16_p16 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_f32 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_swiglu = nil;
    id<MTLComputePipelineState> pso_sk_reduce_swiglu_i8 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_swiglu_i8_g256 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_swiglu_i8_h512 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_swiglu_p16 = nil;
    id<MTLComputePipelineState> pso_sk_reduce_argmax = nil;
    id<MTLComputePipelineState> pso_sk_topk64_p1 = nil;
    id<MTLComputePipelineState> pso_sk_topk64_p2 = nil;
    id<MTLComputePipelineState> pso_i4_gemv = nil;
    id<MTLComputePipelineState> pso_i4_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_i4_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_nax_32x64_sk = nil;
    id<MTLComputePipelineState> pso_i4_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_i4_nax_32x32_sk = nil;
    id<MTLComputePipelineState> pso_i4_nax_16x64_sk_p16 = nil;
    id<MTLComputePipelineState> pso_i4_nax_64x64 = nil;
    id<MTLComputePipelineState> pso_i4_nax_32x32_f32 = nil;
    id<MTLComputePipelineState> pso_i8_gemv = nil;
    id<MTLComputePipelineState> pso_i8_lm_head = nil;
    id<MTLComputePipelineState> pso_w8a8_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_nax_32x64_sk = nil;
    id<MTLComputePipelineState> pso_i8_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_i8_nax_16x64_sk_p16 = nil;
    id<MTLComputePipelineState> pso_i8_nax_64x64 = nil;
    id<MTLComputePipelineState> pso_i8_nax_32x32_f32 = nil;
    // MGQ4v3 G256 (Apple M5+ BK=256) pipelines
    id<MTLComputePipelineState> pso_i4_g256_gemv = nil;
    id<MTLComputePipelineState> pso_i4_g256_gemv_swiglu = nil;
    id<MTLComputePipelineState> pso_i8_g256_gemv = nil;
    id<MTLComputePipelineState> pso_i8_g256_lm_head = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_nax_16x64_sg2_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_nax_32x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_nax_64x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_g256_pf_64x64_sg8 = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_nax_16x64_sg2_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_nax_32x64_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_nax_64x64_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_g256_pf_64x64_sg8 = nil;
    id<MTLComputePipelineState> pso_i4_g256_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_i4_g256_nax_32x32_sk = nil;
    id<MTLComputePipelineState> pso_i4_g256_nax_64x64 = nil;
    id<MTLComputePipelineState> pso_i4_g256_nax_32x32_f32 = nil;
    id<MTLComputePipelineState> pso_i8_g256_nax_16x64_sk = nil;
    id<MTLComputePipelineState> pso_i8_g256_nax_64x64 = nil;
    id<MTLComputePipelineState> pso_i8_g256_nax_32x32_f32 = nil;
    // MGQ4v4 H512 Per-Channel (209.1 TFLOPS Apple M5+ NAX!) pipelines
    id<MTLComputePipelineState> pso_w4a8_h512_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_16x32_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_nax_16x64_sg2_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_16x64_sg2_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_nax_16x64_sg2_bf16 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_16x64_sg2_bf16 = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_nax_32x32_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_32x32_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_nax_32x64_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_32x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_nax_32x64_bf16 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_32x64_bf16 = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_nax_64x64_sk = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_nax_64x64_sk = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_pf_64x64_sg2 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_pf_64x64_sg2 = nil;
    // Wave 18: 203 TFLOPS 128x64 sg4 / 64x128 sg4 Turbo Prefill, dynamic_extent LM Head, & 128-TG Parallel SwiGLU-RHT512
    id<MTLComputePipelineState> pso_w4a8_h512_pf_128x64_sg4 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_pf_128x64_sg4 = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_pf_128x64_sg4_r = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_pf_128x64_sg4_r = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_pf_64x128_sg4 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_pf_64x128_sg4 = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_pf_64x64_sg2_f32 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_pf_64x64_sg2_f32 = nil;
    id<MTLComputePipelineState> pso_w4a8_h512_pf_128x64_sg4_f32 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_pf_128x64_sg4_f32 = nil;
    id<MTLComputePipelineState> pso_sk_swiglu_rht512_p1 = nil;
    id<MTLComputePipelineState> pso_rht512_quant_i8_p2 = nil;
    id<MTLComputePipelineState> pso_quant_w8_to_w4_h512 = nil;
    // Wave 22A: Fused Tile-Argmax LM Head
    id<MTLComputePipelineState> pso_w8a8_h512_lm_argmax_128x64_sg4 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_lm_argmax_64x64_sg2 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_lm_argmax_32x64_sg2 = nil;
    id<MTLComputePipelineState> pso_w8a8_h512_lm_argmax_16x64_sg2 = nil;
    id<MTLComputePipelineState> pso_argmax_tiles_p2 = nil;

    // DFlash-2 pipelines
    id<MTLComputePipelineState> pso_df_tap = nil;
    id<MTLComputePipelineState> pso_df_block_embed = nil;
    id<MTLComputePipelineState> pso_df_qk_rope_kv = nil;
    id<MTLComputePipelineState> pso_df_conv_prep = nil;
    id<MTLComputePipelineState> pso_df_conv_prep_i8 = nil;
    id<MTLComputePipelineState> pso_df_conv_prep_i8_g256 = nil;
    id<MTLComputePipelineState> pso_df_conv_prep_i8_g256_batch = nil;
    id<MTLComputePipelineState> pso_df_conv_prep_i8_h512_batch = nil;
    id<MTLComputePipelineState> pso_df_conv_finish = nil;
    id<MTLComputePipelineState> pso_sk_df_qk_rope_kv = nil;
    id<MTLComputePipelineState> pso_sk_df_conv_finish = nil;
    id<MTLComputePipelineState> pso_sk_df_fc_norm_i8_h512 = nil;
    id<MTLComputePipelineState> pso_sk_df_conv_prep_i8_h512 = nil;
    id<MTLComputePipelineState> pso_sk_df_conv_finish_norm_i8_h512 = nil;
    id<MTLComputePipelineState> pso_df_conv_finish_norm_i8_h512_batch = nil;
    id<MTLComputePipelineState> pso_df_attn = nil;
    id<MTLComputePipelineState> pso_df_attn_i8 = nil;
    id<MTLComputePipelineState> pso_df_attn_i8_g256 = nil;
    id<MTLComputePipelineState> pso_df_attn_nax_split = nil;
    id<MTLComputePipelineState> pso_df_attn_reduce_i8 = nil;
    id<MTLComputePipelineState> pso_df_attn_reduce_i8_g256 = nil;
    id<MTLComputePipelineState> pso_df_attn_reduce_i8_h512 = nil;
    id<MTLComputePipelineState> pso_df_topk_p1 = nil;
    id<MTLComputePipelineState> pso_df_topk_p1_bf16 = nil;
    id<MTLComputePipelineState> pso_df_sk_topk_p1 = nil;
    id<MTLComputePipelineState> pso_df_topk_p2 = nil;
    id<MTLComputePipelineState> pso_df_walk = nil;
    id<MTLComputePipelineState> pso_df_tree_build = nil;
    id<MTLComputePipelineState> pso_compact_kv = nil;
    id<MTLComputePipelineState> pso_compact_kv_i8 = nil;
    id<MTLComputePipelineState> pso_compact_taps = nil;
    id<MTLComputePipelineState> pso_gather_df_taps = nil;

    id<MTLComputePipelineState> pso_attn_split = nil;
    id<MTLComputePipelineState> pso_attn_split_i8 = nil;
    id<MTLComputePipelineState> pso_attn_nax_split = nil;
    id<MTLComputePipelineState> pso_attn_nax_split_i8 = nil;
    id<MTLComputePipelineState> pso_attn_nax_prefill = nil;
    id<MTLComputePipelineState> pso_attn_nax_prefill_i8 = nil;
    id<MTLComputePipelineState> pso_attn_reduce = nil;
    id<MTLComputePipelineState> pso_attn_reduce_gated = nil;
    id<MTLComputePipelineState> pso_attn_reduce_gated_i8 = nil;
    id<MTLComputePipelineState> pso_attn_reduce_gated_i8_g256 = nil;
    id<MTLComputePipelineState> pso_attn_reduce_gated_i8_h512 = nil;
    id<MTLComputePipelineState> pso_attn_fused_i8 = nil;
    id<MTLComputePipelineState> pso_attn_fused_i8_kv8 = nil;

    // Weights
    SafetensorsStore store;
    std::vector<id<MTLBuffer>> shard_bufs;
    std::unordered_map<std::string, WeightView> mgq_map;
    bool is_mgq = false;
    WeightView embed_tokens;
    WeightView final_norm;
    WeightView lm_head;
    WeightView lm_head_draft;
    bool has_lm_head_draft = false;
    LayerWeights layers[MG_LAYERS];

    // KV Cache + Exact Prefix KV Reuse Tracker
    uint32_t max_ctx = 8192;
    uint32_t cur_pos = 0;
    std::vector<uint32_t> kv_tokens;
    LayerKV kv[MG_LAYERS];

    // Scratch activation buffers (sized for max_batch = 2048 for 4,000+ tok/s W4A8_H512 Turbo Prefill!)
    uint32_t max_batch = 2048;
    uint32_t max_splits = 16;
    uint32_t batch_cap_rows = 128;
    uint32_t df_cap_rows = 128;
    int df_cap_slots = 8;
    id<MTLBuffer> buf_ids = nil;
    id<MTLBuffer> buf_h = nil;          // [max_batch, MG_HIDDEN] bf16 (residual stream)
    id<MTLBuffer> buf_xnorm = nil;      // [max_batch, MG_HIDDEN] bf16 (or int8_t in W4A8 mode)
    id<MTLBuffer> buf_act_sc = nil;     // [max_groups=256, max_batch=512] half (per-128-group dynamic scales!)
    id<MTLBuffer> buf_q = nil;          // [max_batch, MG_Q_DIM] bf16
    id<MTLBuffer> buf_k = nil;          // [max_batch, MG_KV_DIM] bf16
    id<MTLBuffer> buf_v = nil;          // [max_batch, MG_KV_DIM] bf16
    id<MTLBuffer> buf_agate = nil;      // [max_batch, MG_Q_DIM] bf16
    id<MTLBuffer> buf_attn = nil;       // [max_batch, MG_Q_DIM] bf16
    id<MTLBuffer> buf_upd = nil;        // [max_batch, MG_HIDDEN] bf16
    id<MTLBuffer> buf_mgate = nil;      // [max_batch, MG_INTERMEDIATE] bf16
    id<MTLBuffer> buf_mup = nil;        // [max_batch, MG_INTERMEDIATE] bf16
    id<MTLBuffer> buf_mact = nil;       // [max_batch, MG_INTERMEDIATE] bf16
    id<MTLBuffer> buf_part_o = nil;     // [max_batch, 32, max_splits, 128] f32
    id<MTLBuffer> buf_part_m = nil;     // [max_batch, 32, max_splits] f32
    id<MTLBuffer> buf_part_l = nil;     // [max_batch, 32, max_splits] f32
    id<MTLBuffer> buf_logits = nil;     // [16, MG_VOCAB] f32
    id<MTLBuffer> buf_out_tok = nil;    // [16] u32
    id<MTLBuffer> buf_top64_v = nil;    // [32, 64] f32 (shared, for exact lossless speculative sampling!)
    id<MTLBuffer> buf_top64_i = nil;    // [32, 64] u32 (shared)
    id<MTLBuffer> buf_sk_part = nil;    // Split-K scratch: 8 * 16 * 19968 f32 (~10 MB) or 2 * 16 * 202048 (~25 MB)

    // DFlash-2 Drafter state
    bool has_drafter = false;
    id<MTLBuffer> df_weight_buf = nil;
    id<MTLBuffer> df_lm4_buf = nil;
    WeightView df_fc, df_hidden_norm, df_norm;
    WeightView df_sel_proj, df_pred_cb, df_succ_cb;
    DfLayerWeights df_layers[5];
    id<MTLBuffer> df_kc[5] = {};
    id<MTLBuffer> df_vc[5] = {};
    id<MTLBuffer> df_taps = nil;      // [max_batch, 5, MG_HIDDEN] bf16
    id<MTLBuffer> df_taps_dense = nil;// [128, 5, MG_HIDDEN] bf16 (batched C=4/C=8 df_ctx_update!)
    id<MTLBuffer> df_ctx_raw = nil;   // [max_batch, MG_HIDDEN] bf16
    id<MTLBuffer> df_ctx = nil;       // [max_batch, MG_HIDDEN] bf16
    id<MTLBuffer> df_k_tmp = nil;     // [5, max_batch, 1024] bf16
    id<MTLBuffer> df_v_tmp = nil;     // [5, max_batch, 1024] bf16
    id<MTLBuffer> df_x = nil;         // [16, MG_HIDDEN] bf16
    id<MTLBuffer> df_h = nil;         // [16, MG_HIDDEN] bf16
    id<MTLBuffer> df_dyn = nil;       // [16, 1664] bf16
    id<MTLBuffer> df_c16 = nil;       // [16, MG_HIDDEN] bf16
    id<MTLBuffer> df_q = nil;         // [16, 4096] bf16
    id<MTLBuffer> df_attn_out = nil;  // [16, 4096] bf16
    id<MTLBuffer> df_o = nil;         // [16, MG_HIDDEN] bf16
    id<MTLBuffer> df_mgate = nil;     // [16, MG_INTERMEDIATE] bf16
    id<MTLBuffer> df_mup = nil;       // [16, MG_INTERMEDIATE] bf16
    id<MTLBuffer> df_mact = nil;      // [16, MG_INTERMEDIATE] bf16
    id<MTLBuffer> df_sg_h = nil;      // [16, 256] bf16
    id<MTLBuffer> df_logits = nil;    // [16, MG_VOCAB] f32
    id<MTLBuffer> df_p1_v = nil;      // [15, 64, 16] f32
    id<MTLBuffer> df_p1_i = nil;      // [15, 64, 16] u32
    id<MTLBuffer> df_uv = nil;        // [15, 16] f32
    id<MTLBuffer> df_ui = nil;        // [15, 16] u32
    id<MTLBuffer> df_out_drafts = nil;// [16] u32 (shared)
    id<MTLBuffer> df_out_tree = nil;  // MgTreeOut (256 B shared)

    static int tap_index_for_layer(uint32_t l) {
        switch (l) {
            case 1: return 0;
            case 13: return 1;
            case 25: return 2;
            case 37: return 3;
            case 49: return 4;
            default: return -1;
        }
    }

    void encode_qk_rope_kv(id<MTLComputeCommandEncoder> enc,
                           NSUInteger q_off, NSUInteger k_off, NSUInteger v_off,
                           const LayerKV& lk, const MgQkRopeArgs& qa,
                           id<MTLBuffer> tree_buf = nil)
    {
        id<MTLBuffer> tb = tree_buf ? tree_buf : buf_ids;
        if (lk.is_i8) {
            [enc setComputePipelineState:pso_qk_rope_kv_i8];
            [enc setBuffer:buf_q offset:q_off atIndex:0];
            [enc setBuffer:buf_k offset:k_off atIndex:1];
            [enc setBuffer:buf_v offset:v_off atIndex:2];
            [enc setBuffer:lk.k offset:0 atIndex:3];
            [enc setBuffer:lk.v offset:0 atIndex:4];
            [enc setBuffer:lk.ks offset:0 atIndex:5];
            [enc setBuffer:lk.vs offset:0 atIndex:6];
            [enc setBytes:&qa length:sizeof(qa) atIndex:7];
            [enc setBuffer:tb offset:0 atIndex:8];
        } else {
            [enc setComputePipelineState:pso_qk_rope_kv];
            [enc setBuffer:buf_q offset:q_off atIndex:0];
            [enc setBuffer:buf_k offset:k_off atIndex:1];
            [enc setBuffer:buf_v offset:v_off atIndex:2];
            [enc setBuffer:lk.k offset:0 atIndex:3];
            [enc setBuffer:lk.v offset:0 atIndex:4];
            [enc setBytes:&qa length:sizeof(qa) atIndex:5];
            [enc setBuffer:tb offset:0 atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS + MG_KV_HEADS, qa.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    void encode_attn_split(id<MTLComputeCommandEncoder> enc,
                           NSUInteger q_off, NSUInteger po_off, NSUInteger pm_off, NSUInteger pl_off,
                           const LayerKV& lk, const MgAttnArgs& aa, bool use_nax,
                           id<MTLBuffer> tree_buf = nil)
    {
        id<MTLBuffer> tb = tree_buf ? tree_buf : (df_out_tree ? df_out_tree : buf_ids);
        if (lk.is_i8) {
            [enc setComputePipelineState:(use_nax ? pso_attn_nax_split_i8 : pso_attn_split_i8)];
            [enc setBuffer:buf_q offset:q_off atIndex:0];
            [enc setBuffer:lk.k offset:0 atIndex:1];
            [enc setBuffer:lk.v offset:0 atIndex:2];
            [enc setBuffer:lk.ks offset:0 atIndex:3];
            [enc setBuffer:lk.vs offset:0 atIndex:4];
            [enc setBuffer:buf_part_o offset:po_off atIndex:5];
            [enc setBuffer:buf_part_m offset:pm_off atIndex:6];
            [enc setBuffer:buf_part_l offset:pl_off atIndex:7];
            [enc setBytes:&aa length:sizeof(aa) atIndex:8];
            [enc setBuffer:tb offset:0 atIndex:9];
        } else {
            [enc setComputePipelineState:(use_nax ? pso_attn_nax_split : pso_attn_split)];
            [enc setBuffer:buf_q offset:q_off atIndex:0];
            [enc setBuffer:lk.k offset:0 atIndex:1];
            [enc setBuffer:lk.v offset:0 atIndex:2];
            [enc setBuffer:buf_part_o offset:po_off atIndex:3];
            [enc setBuffer:buf_part_m offset:pm_off atIndex:4];
            [enc setBuffer:buf_part_l offset:pl_off atIndex:5];
            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
            [enc setBuffer:tb offset:0 atIndex:7];
        }
        [enc dispatchThreadgroups:MTLSizeMake(MG_KV_HEADS, use_nax ? ((aa.rows + 3u) >> 2) : aa.rows, aa.splits)
            threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
    }

    void encode_attn_prefill(id<MTLComputeCommandEncoder> enc, const LayerKV& lk, const MgAttnArgs& aa)
    {
        if (lk.is_i8) {
            [enc setComputePipelineState:pso_attn_nax_prefill_i8];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:lk.k offset:0 atIndex:1];
            [enc setBuffer:lk.v offset:0 atIndex:2];
            [enc setBuffer:lk.ks offset:0 atIndex:3];
            [enc setBuffer:lk.vs offset:0 atIndex:4];
            [enc setBuffer:buf_agate offset:0 atIndex:5];
            [enc setBuffer:buf_attn offset:0 atIndex:6];
            [enc setBytes:&aa length:sizeof(aa) atIndex:7];
        } else {
            [enc setComputePipelineState:pso_attn_nax_prefill];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:lk.k offset:0 atIndex:1];
            [enc setBuffer:lk.v offset:0 atIndex:2];
            [enc setBuffer:buf_agate offset:0 atIndex:3];
            [enc setBuffer:buf_attn offset:0 atIndex:4];
            [enc setBytes:&aa length:sizeof(aa) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(MG_KV_HEADS, (aa.rows + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_compact_kv(id<MTLComputeCommandEncoder> enc, const LayerKV& lk, MgCompactArgs ca)
    {
        ca.ring_mask = lk.ring_mask;
        if (lk.is_i8) {
            [enc setComputePipelineState:pso_compact_kv_i8];
            [enc setBuffer:lk.k offset:0 atIndex:0];
            [enc setBuffer:lk.v offset:0 atIndex:1];
            [enc setBuffer:lk.ks offset:0 atIndex:2];
            [enc setBuffer:lk.vs offset:0 atIndex:3];
            [enc setBytes:&ca length:sizeof(ca) atIndex:4];
        } else {
            [enc setComputePipelineState:pso_compact_kv];
            [enc setBuffer:lk.k offset:0 atIndex:0];
            [enc setBuffer:lk.v offset:0 atIndex:1];
            [enc setBytes:&ca length:sizeof(ca) atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void ensure_batch_buffers(uint32_t M_rows, int C_slots) {
        auto alloc_priv = [&](size_t sz) { return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate]; };
        auto alloc_shared = [&](size_t sz) { return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared]; };
        if (M_rows > batch_cap_rows) {
            batch_cap_rows = M_rows;
            buf_part_o  = alloc_priv((size_t)M_rows * MG_HEADS * max_splits * MG_HEAD_DIM * sizeof(float));
            buf_part_m  = alloc_priv((size_t)M_rows * MG_HEADS * max_splits * sizeof(float));
            buf_part_l  = alloc_priv((size_t)M_rows * MG_HEADS * max_splits * sizeof(float));
            buf_logits  = alloc_shared((size_t)M_rows * MG_VOCAB * sizeof(float));
            buf_out_tok = alloc_shared((size_t)M_rows * sizeof(uint32_t));
        }
        if (has_drafter && (M_rows > df_cap_rows || C_slots > df_cap_slots)) {
            uint32_t R = std::max(df_cap_rows, M_rows);
            int S = std::max(df_cap_slots, C_slots);
            df_cap_rows = R;
            df_cap_slots = S;
            df_taps_dense = alloc_priv((size_t)R * 5ULL * MG_HIDDEN * 2ULL);
            df_x          = alloc_priv((size_t)R * MG_HIDDEN * 2ULL);
            df_h          = alloc_priv((size_t)R * MG_HIDDEN * 2ULL);
            df_dyn        = alloc_priv((size_t)R * 1664ULL * 2ULL);
            df_c16        = alloc_priv((size_t)R * MG_HIDDEN * 2ULL);
            df_q          = alloc_priv((size_t)R * 4096ULL * 2ULL);
            df_attn_out   = alloc_priv((size_t)R * 4096ULL * 2ULL);
            df_o          = alloc_priv((size_t)R * MG_HIDDEN * 2ULL);
            df_mgate      = alloc_priv((size_t)R * MG_INTERMEDIATE * 2ULL);
            df_mup        = alloc_priv((size_t)R * MG_INTERMEDIATE * 2ULL);
            df_mact       = alloc_priv((size_t)R * MG_INTERMEDIATE * 2ULL);
            df_sg_h       = alloc_priv((size_t)R * 256ULL * 2ULL);
            df_logits     = alloc_priv((size_t)R * MG_VOCAB * sizeof(float));
            df_p1_v       = alloc_priv((size_t)S * 15ULL * 64ULL * 16ULL * sizeof(float));
            df_p1_i       = alloc_priv((size_t)S * 15ULL * 64ULL * 16ULL * sizeof(uint32_t));
            df_uv         = alloc_priv((size_t)S * 15ULL * 16ULL * sizeof(float));
            df_ui         = alloc_priv((size_t)S * 15ULL * 16ULL * sizeof(uint32_t));
        }
    }

    // Wave 18: Optimal dynamic_extent H512 NAX GEMM (128x64 sg4 hits 191-203 TFLOPS on N=19968 vs 105.5 for 64x64 sg2!)
    void encode_h512_pf(id<MTLComputeCommandEncoder> enc,
                        id<MTLBuffer> x_i8, NSUInteger x_off,
                        id<MTLBuffer> x_sc, NSUInteger sc_off,
                        const WeightView& W,
                        id<MTLBuffer> y, NSUInteger y_off,
                        uint32_t M, uint32_t N, uint32_t K,
                        bool out_f32 = false)
    {
        static const int pf_mode = getenv("MG_PF_MODE") ? atoi(getenv("MG_PF_MODE")) : 0;
        static const uint32_t pf_swiz = getenv("MG_PF_SWIZ") ? (uint32_t)std::max(1, atoi(getenv("MG_PF_SWIZ"))) : 4u;
        const bool is_i8 = (W.dtype == MGQ_I8_H512);
        MgGemmArgs ga{M, N, K, pf_swiz};
        id<MTLComputePipelineState> pso = nil;
        uint32_t bm = 64u, bn = 64u, tpg = 64u;
        if (out_f32) {
            if (M >= 128u && pf_mode != 1) {
                pso = is_i8 ? pso_w8a8_h512_pf_128x64_sg4_f32 : pso_w4a8_h512_pf_128x64_sg4_f32;
                bm = 128u; bn = 64u; tpg = 128u;
            } else {
                pso = is_i8 ? pso_w8a8_h512_pf_64x64_sg2_f32 : pso_w4a8_h512_pf_64x64_sg2_f32;
                bm = 64u; bn = 64u; tpg = 64u;
            }
        } else if (pf_mode == 1) {
            pso = is_i8 ? pso_w8a8_h512_pf_64x64_sg2 : pso_w4a8_h512_pf_64x64_sg2;
        } else if (pf_mode == 2 && M >= 128u && N >= 2048u && K <= 8192u) {
            pso = is_i8 ? pso_w8a8_h512_pf_128x64_sg4_r : pso_w4a8_h512_pf_128x64_sg4_r;
            bm = 128u; bn = 64u; tpg = 128u;
        } else if (pf_mode == 3 && M >= 64u && N >= 4096u && K <= 8192u) {
            pso = is_i8 ? pso_w8a8_h512_pf_64x128_sg4 : pso_w4a8_h512_pf_64x128_sg4;
            bm = 64u; bn = 128u; tpg = 128u;
        } else if (pf_mode == 4 && M >= 128u && N >= 2048u) {
            pso = is_i8 ? pso_w8a8_h512_pf_128x64_sg4 : pso_w4a8_h512_pf_128x64_sg4;
            bm = 128u; bn = 64u; tpg = 128u;
        } else if (M >= 256u && N >= 2048u && K <= 8192u) {
            pso = is_i8 ? pso_w8a8_h512_pf_128x64_sg4_r : pso_w4a8_h512_pf_128x64_sg4_r;
            bm = 128u; bn = 64u; tpg = 128u;
        } else if (M >= 256u && N >= 2048u) {
            pso = is_i8 ? pso_w8a8_h512_pf_128x64_sg4 : pso_w4a8_h512_pf_128x64_sg4;
            bm = 128u; bn = 64u; tpg = 128u;
        } else {
            pso = is_i8 ? pso_w8a8_h512_pf_64x64_sg2 : pso_w4a8_h512_pf_64x64_sg2;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_i8 offset:x_off atIndex:0];
        [enc setBuffer:x_sc offset:sc_off atIndex:1];
        [enc setBuffer:W.buf offset:W.offset atIndex:2];
        [enc setBuffer:W.buf offset:W.sb_offset atIndex:3];
        [enc setBuffer:y offset:y_off atIndex:4];
        [enc setBytes:&ga length:sizeof(ga) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1u) / bn, (M + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    // Wave 22A: Fused W8A8_H512 LM Head + Tile-Argmax (eliminates 1,241 MB/step FP32 logit DRAM on C=32 Swarm!)
    void encode_h512_lm_argmax(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> x_i8, NSUInteger x_off,
                               id<MTLBuffer> x_sc, NSUInteger sc_off,
                               id<MTLBuffer> scratch, // >= M * gridN * 8 bytes (e.g., buf_logits or buf_sk_part)
                               id<MTLBuffer> out_tok,
                               uint32_t M_real, uint32_t N, uint32_t K)
    {
        static const uint32_t lm_swiz = getenv("MG_LM_SWIZ") ? (uint32_t)std::max(1, atoi(getenv("MG_LM_SWIZ"))) : 4u;
        constexpr uint32_t bn = 64u;
        const uint32_t gridN = (N + bn - 1u) / bn;
        uint32_t bm = 64u, tpg = 64u;
        id<MTLComputePipelineState> pso = nil;
        if (M_real >= 128u) {
            pso = pso_w8a8_h512_lm_argmax_128x64_sg4; bm = 128u; tpg = 128u;
        } else if (M_real >= 64u) {
            pso = pso_w8a8_h512_lm_argmax_64x64_sg2; bm = 64u; tpg = 64u;
        } else if (M_real > 16u) {
            pso = pso_w8a8_h512_lm_argmax_32x64_sg2; bm = 32u; tpg = 64u;
        } else {
            pso = pso_w8a8_h512_lm_argmax_16x64_sg2; bm = 16u; tpg = 64u;
        }
        const NSUInteger idx_off = (((NSUInteger)M_real * gridN * sizeof(float)) + 255ULL) & ~255ULL;
        MgGemmArgs ga{M_real, N, K, lm_swiz};
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_i8 offset:x_off atIndex:0];
        [enc setBuffer:x_sc offset:sc_off atIndex:1];
        [enc setBuffer:lm_head.buf offset:lm_head.offset atIndex:2];
        [enc setBuffer:lm_head.buf offset:lm_head.sb_offset atIndex:3];
        [enc setBuffer:scratch offset:0 atIndex:4];
        [enc setBuffer:scratch offset:idx_off atIndex:5];
        [enc setBytes:&ga length:sizeof(ga) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(gridN, (M_real + bm - 1u) / bm, 1)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        uint32_t rg[2] = {M_real, gridN};
        [enc setComputePipelineState:pso_argmax_tiles_p2];
        [enc setBuffer:scratch offset:0 atIndex:0];
        [enc setBuffer:scratch offset:idx_off atIndex:1];
        [enc setBuffer:out_tok offset:0 atIndex:2];
        [enc setBytes:rg length:sizeof(rg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M_real, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // TRUE BATCHED DFlash-2 Context Update across all K active slots (up to C=32, 1 weight sweep for df_fc & 5x K/V!)
    void encode_df_context_update_batch(id<MTLComputeCommandEncoder> enc,
                                        int K,
                                        const uint32_t* slot_ids,
                                        const uint32_t* n_commits,
                                        const uint32_t* pos0s,
                                        const std::vector<std::array<uint32_t, 16>>& win_rows,
                                        id<MTLBuffer> __strong * const * kc_ptrs,
                                        id<MTLBuffer> __strong * const * vc_ptrs)
    {
        if (K <= 0) return;
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

        // 1. Gather winning tap rows from all K slots into dense df_taps_dense[0..tot_rows-1]
        struct DfGatherArgsHost { uint32_t tot_rows; uint32_t src_row[512]; } ga{};
        std::vector<uint32_t> slot_row_off(K, 0u);
        uint32_t tot = 0;
        for (int k = 0; k < K; ++k) {
            slot_row_off[k] = tot;
            uint32_t s = slot_ids[k];
            for (uint32_t i = 0; i < n_commits[k] && tot < 512u; ++i) {
                ga.src_row[tot++] = s * 16u + win_rows[s][i];
            }
        }
        ga.tot_rows = tot;
        if (tot == 0) return;

        {
            constexpr uint32_t stride4 = (5u * MG_HIDDEN) >> 2;
            [enc setComputePipelineState:pso_gather_df_taps];
            [enc setBuffer:df_taps offset:0 atIndex:0];
            [enc setBuffer:df_taps_dense offset:0 atIndex:1];
            [enc setBytes:&ga length:sizeof(ga) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((stride4 + 255) / 256, tot, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        // 2. ONE batched df_fc (6656 x 33280) + ONE hidden_norm across all tot rows!
        if ((df_fc.dtype == MGQ_I4_H512 || df_fc.dtype == MGQ_I8_H512) &&
            (df_layers[0].k_proj.dtype == MGQ_I4_H512 || df_layers[0].k_proj.dtype == MGQ_I8_H512)) {
            const bool kv_i8 = (df_layers[0].k_proj.dtype == MGQ_I8_H512);
            uint32_t dr[2] = {5u * MG_HIDDEN, tot};
            [enc setComputePipelineState:pso_quant_bf16_i8_h512];
            [enc setBuffer:df_taps_dense offset:0 atIndex:0];
            [enc setBuffer:buf_mgate offset:0 atIndex:1];
            [enc setBuffer:buf_act_sc offset:0 atIndex:2];
            [enc setBytes:dr length:sizeof(dr) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            barrier();
            if (tot <= 16u) {
                encode_w4a8_sk_raw(enc, buf_mgate, 0, buf_act_sc, 0, df_fc, 0, 16u, MG_HIDDEN, 5u * MG_HIDDEN, 13u);
                barrier();
                uint32_t fa[4] = {16u, 16u, 13u, MG_HIDDEN};
                [enc setComputePipelineState:pso_sk_df_fc_norm_i8_h512];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:fa length:sizeof(fa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            } else {
                encode_h512_pf(enc, buf_mgate, 0, buf_act_sc, 0, df_fc, df_ctx_raw, 0, tot, MG_HIDDEN, 5u * MG_HIDDEN, false);
                barrier();
                MgNormArgs na{MG_HIDDEN, tot, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                [enc setComputePipelineState:pso_rms_norm_i8_h512];
                [enc setBuffer:df_ctx_raw offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&na length:sizeof(na) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            }
            barrier();
            const uint32_t stride_rows = (tot <= 16u) ? 16u : (((tot + 63u) / 64u) * 64u);
            const NSUInteger l_kv_bytes = (NSUInteger)stride_rows * 1024u * 2u;
            if (tot <= 16u) {
                constexpr NSUInteger kSlot = 4ULL * 16ULL * 1024ULL * sizeof(float);
                for (int li = 0; li < 5; ++li) {
                    encode_w4a8_sk_raw(enc, df_ctx, 0, buf_act_sc, 0, df_layers[li].k_proj, (NSUInteger)(2 * li)     * kSlot, 16u, 1024u, MG_HIDDEN, 4u);
                    encode_w4a8_sk_raw(enc, df_ctx, 0, buf_act_sc, 0, df_layers[li].v_proj, (NSUInteger)(2 * li + 1) * kSlot, 16u, 1024u, MG_HIDDEN, 4u);
                }
                barrier();
                for (int li = 0; li < 5; ++li) {
                    encode_sk_reduce_bf16(enc, (NSUInteger)(2 * li)     * kSlot, df_k_tmp, (NSUInteger)li * l_kv_bytes, 1024u, MG_HIDDEN, 4u);
                    encode_sk_reduce_bf16(enc, (NSUInteger)(2 * li + 1) * kSlot, df_v_tmp, (NSUInteger)li * l_kv_bytes, 1024u, MG_HIDDEN, 4u);
                }
            } else {
                MgGemmArgs ga{tot, 1024u, MG_HIDDEN, 1u};
                [enc setComputePipelineState:(kv_i8 ? pso_w8a8_h512_pf_64x64_sg2 : pso_w4a8_h512_pf_64x64_sg2)];
                [enc setBuffer:df_ctx offset:0 atIndex:0];
                [enc setBuffer:buf_act_sc offset:0 atIndex:1];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                MTLSize grid = MTLSizeMake(1024u / 64u, (tot + 63u) / 64u, 1);
                for (int li = 0; li < 5; ++li) {
                    [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.offset atIndex:2];
                    [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.sb_offset atIndex:3];
                    [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.offset atIndex:2];
                    [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.sb_offset atIndex:3];
                    [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            barrier();
            for (int k = 0; k < K; ++k) {
                if (n_commits[k] == 0) continue;
                DfQkRopeArgsHost qa{n_commits[k], pos0s[k], 0u};
                NSUInteger row_byte_off = (NSUInteger)slot_row_off[k] * 1024u * 2u;
                for (int li = 0; li < 5; ++li) {
                    [enc setComputePipelineState:pso_df_qk_rope_kv];
                    [enc setBuffer:df_q offset:0 atIndex:0];
                    [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes + row_byte_off atIndex:1];
                    [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes + row_byte_off atIndex:2];
                    [enc setBuffer:df_layers[li].q_norm.buf offset:df_layers[li].q_norm.offset atIndex:3];
                    [enc setBuffer:df_layers[li].k_norm.buf offset:df_layers[li].k_norm.offset atIndex:4];
                    [enc setBuffer:kc_ptrs[k][li] offset:0 atIndex:5];
                    [enc setBuffer:vc_ptrs[k][li] offset:0 atIndex:6];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(8u, n_commits[k], 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            barrier();
            return;
        }
        if (tot <= 16u && (df_fc.dtype == MGQ_I4_G128 || df_fc.dtype == MGQ_I4_G256)) {
            uint32_t fc_sk = (df_fc.dtype == MGQ_I4_G256) ? 13u : 16u;
            encode_q4_sk_raw(enc, df_taps_dense, 0, df_fc, 0, MG_HIDDEN, 5u * MG_HIDDEN, fc_sk);
            barrier();
            encode_sk_reduce_bf16(enc, 0, df_ctx_raw, 0, MG_HIDDEN, 5u * MG_HIDDEN, fc_sk);
        } else if (tot <= 128u && (df_fc.dtype == MGQ_I4_G128 || df_fc.dtype == MGQ_I4_G256)) {
            uint32_t m32 = ((tot + 31u) / 32u) * 32u;
            uint32_t sk  = (m32 <= 64u) ? 8u : 4u;
            MgGemmArgs fa{m32, MG_HIDDEN, 5u * MG_HIDDEN, sk};
            [enc setComputePipelineState:(df_fc.dtype == MGQ_I4_G256 ? pso_i4_g256_nax_32x32_sk : pso_i4_nax_32x32_sk)];
            [enc setBuffer:df_taps_dense offset:0 atIndex:0];
            [enc setBuffer:df_fc.buf offset:df_fc.offset atIndex:1];
            [enc setBuffer:df_fc.buf offset:df_fc.sb_offset atIndex:2];
            [enc setBuffer:buf_sk_part offset:0 atIndex:3];
            [enc setBytes:&fa length:sizeof(fa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 31) / 32, m32 / 32, sk)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            barrier();
            uint32_t total4 = (m32 * MG_HIDDEN) >> 2;
            [enc setComputePipelineState:pso_sk_reduce_bf16];
            [enc setBuffer:buf_sk_part offset:0 atIndex:0];
            [enc setBuffer:df_ctx_raw offset:0 atIndex:1];
            [enc setBytes:&fa length:sizeof(fa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_linear(enc, df_taps_dense, 0, df_fc, df_ctx_raw, 0, tot, MG_HIDDEN, 5u * MG_HIDDEN, false);
        }
        barrier();
        {
            MgNormArgs na{MG_HIDDEN, tot, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
            [enc setComputePipelineState:pso_rms_norm];
            [enc setBuffer:df_ctx_raw offset:0 atIndex:0];
            [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
            [enc setBuffer:df_ctx offset:0 atIndex:2];
            [enc setBytes:&na length:sizeof(na) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();

        // 3. ONE batched K/V pass for all 5 assistant layers across all tot rows!
        const bool par_sk = ((df_layers[0].k_proj.dtype == MGQ_I4_G128 || df_layers[0].k_proj.dtype == MGQ_I4_G256) && tot > 1 && tot <= 16u);
        const uint32_t stride_rows = par_sk ? 16u : ((tot + 31u) / 32u) * 32u;
        const NSUInteger l_kv_bytes = (NSUInteger)stride_rows * 1024u * 2u;
        if (par_sk) {
            constexpr NSUInteger kSlot = 4ULL * 16ULL * 1024ULL * sizeof(float);
            for (int li = 0; li < 5; ++li) {
                encode_q4_sk_raw(enc, df_ctx, 0, df_layers[li].k_proj, (NSUInteger)(2 * li)     * kSlot, 1024u, MG_HIDDEN, 4u);
                encode_q4_sk_raw(enc, df_ctx, 0, df_layers[li].v_proj, (NSUInteger)(2 * li + 1) * kSlot, 1024u, MG_HIDDEN, 4u);
            }
            barrier();
            for (int li = 0; li < 5; ++li) {
                encode_sk_reduce_bf16(enc, (NSUInteger)(2 * li)     * kSlot, df_k_tmp, (NSUInteger)li * l_kv_bytes, 1024u, MG_HIDDEN, 4u);
                encode_sk_reduce_bf16(enc, (NSUInteger)(2 * li + 1) * kSlot, df_v_tmp, (NSUInteger)li * l_kv_bytes, 1024u, MG_HIDDEN, 4u);
            }
        } else {
            for (int li = 0; li < 5; ++li) {
                encode_linear(enc, df_ctx, 0, df_layers[li].k_proj, df_k_tmp, (NSUInteger)li * l_kv_bytes, tot, 1024u, MG_HIDDEN, false);
                encode_linear(enc, df_ctx, 0, df_layers[li].v_proj, df_v_tmp, (NSUInteger)li * l_kv_bytes, tot, 1024u, MG_HIDDEN, false);
            }
        }
        barrier();

        // 4. Scatter K-norm + RoPE + ring KV writes into each slot's own df_kc/vc CONCURRENTLY!
        for (int k = 0; k < K; ++k) {
            if (n_commits[k] == 0) continue;
            DfQkRopeArgsHost qa{n_commits[k], pos0s[k], 0u};
            NSUInteger row_byte_off = (NSUInteger)slot_row_off[k] * 1024u * 2u;
            for (int li = 0; li < 5; ++li) {
                [enc setComputePipelineState:pso_df_qk_rope_kv];
                [enc setBuffer:df_q offset:0 atIndex:0];
                [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes + row_byte_off atIndex:1];
                [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes + row_byte_off atIndex:2];
                [enc setBuffer:df_layers[li].q_norm.buf offset:df_layers[li].q_norm.offset atIndex:3];
                [enc setBuffer:df_layers[li].k_norm.buf offset:df_layers[li].k_norm.offset atIndex:4];
                [enc setBuffer:kc_ptrs[k][li] offset:0 atIndex:5];
                [enc setBuffer:vc_ptrs[k][li] offset:0 atIndex:6];
                [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(8u, n_commits[k], 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        }
        barrier();
    }

    void encode_df_context_update(id<MTLComputeCommandEncoder> enc, uint32_t rows, uint32_t pos0,
                                  NSUInteger taps_off = 0,
                                  id<MTLBuffer> __strong * kc_arr = nullptr,
                                  id<MTLBuffer> __strong * vc_arr = nullptr) {
        id<MTLBuffer> __strong * kc = kc_arr ? kc_arr : df_kc;
        id<MTLBuffer> __strong * vc = vc_arr ? vc_arr : df_vc;
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        if ((df_fc.dtype == MGQ_I4_H512 || df_fc.dtype == MGQ_I8_H512) &&
            (df_layers[0].k_proj.dtype == MGQ_I4_H512 || df_layers[0].k_proj.dtype == MGQ_I8_H512)) {
            const bool fc_i8 = (df_fc.dtype == MGQ_I8_H512);
            const bool kv_i8 = (df_layers[0].k_proj.dtype == MGQ_I8_H512);
            const uint32_t q_rows = (rows > 1u && rows <= 16u) ? 16u : rows;
            uint32_t dr[2] = {5u * MG_HIDDEN, q_rows};
            [enc setComputePipelineState:pso_quant_bf16_i8_h512];
            [enc setBuffer:df_taps offset:taps_off atIndex:0];
            [enc setBuffer:buf_mgate offset:0 atIndex:1];
            [enc setBuffer:buf_act_sc offset:0 atIndex:2];
            [enc setBytes:dr length:sizeof(dr) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(q_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            barrier();
            if (rows == 1u) {
                MgGemmArgs ga{1u, MG_HIDDEN, 5u * MG_HIDDEN, 1u};
                [enc setComputePipelineState:(fc_i8 ? pso_w8a8_h512_gemv : pso_w4a8_h512_gemv)];
                [enc setBuffer:buf_mgate offset:0 atIndex:0];
                [enc setBuffer:buf_act_sc offset:0 atIndex:1];
                [enc setBuffer:df_fc.buf offset:df_fc.offset atIndex:2];
                [enc setBuffer:df_fc.buf offset:df_fc.sb_offset atIndex:3];
                [enc setBuffer:df_ctx_raw offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();
                MgNormArgs na{MG_HIDDEN, 1u, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                [enc setComputePipelineState:pso_rms_norm_i8_h512];
                [enc setBuffer:df_ctx_raw offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&na length:sizeof(na) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            } else if (rows <= 16u) {
                encode_w4a8_sk_raw(enc, buf_mgate, 0, buf_act_sc, 0, df_fc, 0, 16u, MG_HIDDEN, 5u * MG_HIDDEN, 13u);
                barrier();
                uint32_t fa[4] = {16u, 16u, 13u, MG_HIDDEN};
                [enc setComputePipelineState:pso_sk_df_fc_norm_i8_h512];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:fa length:sizeof(fa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            } else {
                encode_h512_pf(enc, buf_mgate, 0, buf_act_sc, 0, df_fc, df_ctx_raw, 0, rows, MG_HIDDEN, 5u * MG_HIDDEN, false);
                barrier();
                MgNormArgs na{MG_HIDDEN, q_rows, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                [enc setComputePipelineState:pso_rms_norm_i8_h512];
                [enc setBuffer:df_ctx_raw offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&na length:sizeof(na) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(q_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            }
            barrier();
            const uint32_t kv_stride_rows = (rows == 1u) ? 1u : ((rows <= 16u) ? 16u : (((rows + 63u) / 64u) * 64u));
            const NSUInteger l_kv_bytes = (NSUInteger)kv_stride_rows * 1024u * 2u;
            if (rows == 1u) {
                MgGemmArgs ga{1u, 1024u, MG_HIDDEN, 1u};
                [enc setComputePipelineState:(kv_i8 ? pso_w8a8_h512_gemv : pso_w4a8_h512_gemv)];
                [enc setBuffer:df_ctx offset:0 atIndex:0];
                [enc setBuffer:buf_act_sc offset:0 atIndex:1];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                MTLSize grid = MTLSizeMake((1024u + 15u) / 16u, 1, 1);
                for (int li = 0; li < 5; ++li) {
                    [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.offset atIndex:2];
                    [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.sb_offset atIndex:3];
                    [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.offset atIndex:2];
                    [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.sb_offset atIndex:3];
                    [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
                DfQkRopeArgsHost qa{rows, pos0, 0u};
                for (int li = 0; li < 5; ++li) {
                    [enc setComputePipelineState:pso_df_qk_rope_kv];
                    [enc setBuffer:df_q offset:0 atIndex:0];
                    [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:1];
                    [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:2];
                    [enc setBuffer:df_layers[li].q_norm.buf offset:df_layers[li].q_norm.offset atIndex:3];
                    [enc setBuffer:df_layers[li].k_norm.buf offset:df_layers[li].k_norm.offset atIndex:4];
                    [enc setBuffer:kc[li] offset:0 atIndex:5];
                    [enc setBuffer:vc[li] offset:0 atIndex:6];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(8u, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else if (rows <= 16u) {
                // Wave 23B: Fused Split-K Reduce(K/V) + K-Norm + RoPE + Ring KV write (eliminates 10 sk_reduce + 1 barrier + df_k/v_tmp!)
                constexpr NSUInteger kSlot = 4ULL * 16ULL * 1024ULL * sizeof(float);
                for (int li = 0; li < 5; ++li) {
                    encode_w4a8_sk_raw(enc, df_ctx, 0, buf_act_sc, 0, df_layers[li].k_proj, (NSUInteger)(2 * li)     * kSlot, 16u, 1024u, MG_HIDDEN, 4u);
                    encode_w4a8_sk_raw(enc, df_ctx, 0, buf_act_sc, 0, df_layers[li].v_proj, (NSUInteger)(2 * li + 1) * kSlot, 16u, 1024u, MG_HIDDEN, 4u);
                }
                barrier();
                DfQkRopeArgsHost qa{rows, pos0, 0u | (4u << 8) | (16u << 16)};
                for (int li = 0; li < 5; ++li) {
                    [enc setComputePipelineState:pso_sk_df_qk_rope_kv];
                    [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                    [enc setBuffer:buf_sk_part offset:(NSUInteger)(2 * li) * kSlot atIndex:1];
                    [enc setBuffer:buf_sk_part offset:(NSUInteger)(2 * li + 1) * kSlot atIndex:2];
                    [enc setBuffer:df_q offset:0 atIndex:3];
                    [enc setBuffer:df_layers[li].q_norm.buf offset:df_layers[li].q_norm.offset atIndex:4];
                    [enc setBuffer:df_layers[li].k_norm.buf offset:df_layers[li].k_norm.offset atIndex:5];
                    [enc setBuffer:kc[li] offset:0 atIndex:6];
                    [enc setBuffer:vc[li] offset:0 atIndex:7];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(8u, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else {
                MgGemmArgs ga{rows, 1024u, MG_HIDDEN, 4u};
                [enc setComputePipelineState:(kv_i8 ? pso_w8a8_h512_pf_64x64_sg2 : pso_w4a8_h512_pf_64x64_sg2)];
                [enc setBuffer:df_ctx offset:0 atIndex:0];
                [enc setBuffer:buf_act_sc offset:0 atIndex:1];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                MTLSize grid = MTLSizeMake(1024u / 64u, (rows + 63u) / 64u, 1);
                for (int li = 0; li < 5; ++li) {
                    [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.offset atIndex:2];
                    [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.sb_offset atIndex:3];
                    [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.offset atIndex:2];
                    [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.sb_offset atIndex:3];
                    [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                barrier();
                DfQkRopeArgsHost qa{rows, pos0, 0u};
                for (int li = 0; li < 5; ++li) {
                    [enc setComputePipelineState:pso_df_qk_rope_kv];
                    [enc setBuffer:df_q offset:0 atIndex:0];
                    [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:1];
                    [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:2];
                    [enc setBuffer:df_layers[li].q_norm.buf offset:df_layers[li].q_norm.offset atIndex:3];
                    [enc setBuffer:df_layers[li].k_norm.buf offset:df_layers[li].k_norm.offset atIndex:4];
                    [enc setBuffer:kc[li] offset:0 atIndex:5];
                    [enc setBuffer:vc[li] offset:0 atIndex:6];
                    [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(8u, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
            barrier();
            return;
        }
        const bool pf_df_w4a8 = (rows >= 64u && df_fc.dtype == MGQ_I4_G256 && df_layers[0].k_proj.dtype == MGQ_I4_G256);
        const bool m16_df_w4a8 = (rows > 1u && rows <= 16u && df_fc.dtype == MGQ_I4_G256 && df_layers[0].k_proj.dtype == MGQ_I4_G256);
        // 1. df_taps [rows, 5*6656] -> fc -> df_ctx_raw [rows, 6656]
        if (m16_df_w4a8) {
            uint32_t dr[2] = {5u * MG_HIDDEN, 16u};
            [enc setComputePipelineState:pso_quant_bf16_i8_g256];
            [enc setBuffer:df_taps offset:taps_off atIndex:0];
            [enc setBuffer:buf_mgate offset:0 atIndex:1];
            [enc setBuffer:buf_act_sc offset:0 atIndex:2];
            [enc setBytes:dr length:sizeof(dr) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((((5u * MG_HIDDEN) >> 8) + 7u) / 8u, 16u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            encode_w4a8_sk_raw(enc, buf_mgate, 0, buf_act_sc, 0, df_fc, 0, 16u, MG_HIDDEN, 5u * MG_HIDDEN, 13u);
            barrier();
            encode_sk_reduce_bf16(enc, 0, df_ctx_raw, 0, MG_HIDDEN, 5u * MG_HIDDEN, 13u);
        } else if (rows > 1 && rows <= 16 && (df_fc.dtype == MGQ_I4_G128 || df_fc.dtype == MGQ_I4_G256)) {
            uint32_t fc_sk = (df_fc.dtype == MGQ_I4_G256) ? 13u : 16u;
            encode_q4_sk_raw(enc, df_taps, taps_off, df_fc, 0, MG_HIDDEN, 5u * MG_HIDDEN, fc_sk);
            barrier();
            encode_sk_reduce_bf16(enc, 0, df_ctx_raw, 0, MG_HIDDEN, 5u * MG_HIDDEN, fc_sk);
        } else if (pf_df_w4a8) {
            // Wave 14 Turbo Prefill: quantize df_taps -> buf_mgate (int8, 34 MB <= 40.9 MB buf_mgate!) & run 103-TFLOPS W4A8_G256!
            uint32_t dr[2] = {5u * MG_HIDDEN, rows};
            [enc setComputePipelineState:pso_quant_bf16_i8_g256];
            [enc setBuffer:df_taps offset:taps_off atIndex:0];
            [enc setBuffer:buf_mgate offset:0 atIndex:1];
            [enc setBuffer:buf_act_sc offset:0 atIndex:2];
            [enc setBytes:dr length:sizeof(dr) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((((5u * MG_HIDDEN) >> 8) + 7u) / 8u, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
            MgGemmArgs ga{rows, MG_HIDDEN, 5u * MG_HIDDEN, 1u};
            [enc setComputePipelineState:pso_w4a8_g256_pf_64x64_sg8];
            [enc setBuffer:buf_mgate offset:0 atIndex:0];
            [enc setBuffer:buf_act_sc offset:0 atIndex:1];
            [enc setBuffer:df_fc.buf offset:df_fc.offset atIndex:2];
            [enc setBuffer:df_fc.buf offset:df_fc.sb_offset atIndex:3];
            [enc setBuffer:df_ctx_raw offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63u) / 64u, (rows + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            encode_linear(enc, df_taps, taps_off, df_fc, df_ctx_raw, 0, rows, MG_HIDDEN, 5u * MG_HIDDEN);
        }
        barrier();
        // 2. hidden_norm (plain RMSNorm) -> df_ctx (or I8_G256 directly in pf_df_w4a8 / m16_df_w4a8 mode!)
        {
            const uint32_t norm_rows = m16_df_w4a8 ? 16u : rows;
            MgNormArgs na{MG_HIDDEN, norm_rows, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
            if (pf_df_w4a8 || m16_df_w4a8) {
                [enc setComputePipelineState:pso_rms_norm_i8_g256];
                [enc setBuffer:df_ctx_raw offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&na length:sizeof(na) atIndex:4];
            } else {
                [enc setComputePipelineState:pso_rms_norm];
                [enc setBuffer:df_ctx_raw offset:0 atIndex:0];
                [enc setBuffer:df_hidden_norm.buf offset:df_hidden_norm.offset atIndex:1];
                [enc setBuffer:df_ctx offset:0 atIndex:2];
                [enc setBytes:&na length:sizeof(na) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake(norm_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();
        // 3. All 5 layers K/V projections: ONE concurrent wave (10 slices in buf_sk_part) when rows <= 16!
        const bool par_sk = ((df_layers[0].k_proj.dtype == MGQ_I4_G128 || df_layers[0].k_proj.dtype == MGQ_I4_G256) && rows > 1 && rows <= 16);
        const uint32_t stride_rows = par_sk ? 16u : (pf_df_w4a8 ? rows : (rows <= 1u ? 1u : (((rows + 31u) / 32u) * 32u)));
        const NSUInteger l_kv_bytes = (NSUInteger)stride_rows * 1024u * 2u;
        if (par_sk) {
            constexpr NSUInteger kSlot = 4ULL * 16ULL * 1024ULL * sizeof(float); // 256 KiB per slot (10 slots = 2.5 MiB)
            for (int li = 0; li < 5; ++li) {
                if (m16_df_w4a8) {
                    encode_w4a8_sk_raw(enc, df_ctx, 0, buf_act_sc, 0, df_layers[li].k_proj, (NSUInteger)(2 * li)     * kSlot, 16u, 1024u, MG_HIDDEN, 4u);
                    encode_w4a8_sk_raw(enc, df_ctx, 0, buf_act_sc, 0, df_layers[li].v_proj, (NSUInteger)(2 * li + 1) * kSlot, 16u, 1024u, MG_HIDDEN, 4u);
                } else {
                    encode_q4_sk_raw(enc, df_ctx, 0, df_layers[li].k_proj, (NSUInteger)(2 * li)     * kSlot, 1024u, MG_HIDDEN, 4u);
                    encode_q4_sk_raw(enc, df_ctx, 0, df_layers[li].v_proj, (NSUInteger)(2 * li + 1) * kSlot, 1024u, MG_HIDDEN, 4u);
                }
            }
            barrier();
            for (int li = 0; li < 5; ++li) {
                encode_sk_reduce_bf16(enc, (NSUInteger)(2 * li)     * kSlot, df_k_tmp, (NSUInteger)li * l_kv_bytes, 1024u, MG_HIDDEN, 4u);
                encode_sk_reduce_bf16(enc, (NSUInteger)(2 * li + 1) * kSlot, df_v_tmp, (NSUInteger)li * l_kv_bytes, 1024u, MG_HIDDEN, 4u);
            }
        } else if (pf_df_w4a8) {
            MgGemmArgs ga{rows, 1024u, MG_HIDDEN, 1u};
            [enc setComputePipelineState:pso_w4a8_g256_pf_64x64_sg8];
            [enc setBuffer:df_ctx offset:0 atIndex:0];
            [enc setBuffer:buf_act_sc offset:0 atIndex:1];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            MTLSize grid = MTLSizeMake(1024u / 64u, (rows + 63u) / 64u, 1);
            for (int li = 0; li < 5; ++li) {
                [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.offset atIndex:2];
                [enc setBuffer:df_layers[li].k_proj.buf offset:df_layers[li].k_proj.sb_offset atIndex:3];
                [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.offset atIndex:2];
                [enc setBuffer:df_layers[li].v_proj.buf offset:df_layers[li].v_proj.sb_offset atIndex:3];
                [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:4];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        } else {
            for (int li = 0; li < 5; ++li) {
                encode_linear(enc, df_ctx, 0, df_layers[li].k_proj, df_k_tmp, (NSUInteger)li * l_kv_bytes, rows, 1024u, MG_HIDDEN, false);
                encode_linear(enc, df_ctx, 0, df_layers[li].v_proj, df_v_tmp, (NSUInteger)li * l_kv_bytes, rows, 1024u, MG_HIDDEN, false);
            }
        }
        barrier();
        // 4. All 5 layers K-norm + RoPE + ring KV write concurrently
        DfQkRopeArgsHost qa{rows, pos0, 0u};
        for (int li = 0; li < 5; ++li) {
            [enc setComputePipelineState:pso_df_qk_rope_kv];
            [enc setBuffer:df_q offset:0 atIndex:0];
            [enc setBuffer:df_k_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:1];
            [enc setBuffer:df_v_tmp offset:(NSUInteger)li * l_kv_bytes atIndex:2];
            [enc setBuffer:df_layers[li].q_norm.buf offset:df_layers[li].q_norm.offset atIndex:3];
            [enc setBuffer:df_layers[li].k_norm.buf offset:df_layers[li].k_norm.offset atIndex:4];
            [enc setBuffer:kc[li] offset:0 atIndex:5];
            [enc setBuffer:vc[li] offset:0 atIndex:6];
            [enc setBytes:&qa length:sizeof(qa) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(8u, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        barrier();
    }

    void encode_df_draft_block(id<MTLComputeCommandEncoder> enc, uint32_t anchor_tok, uint32_t pos0,
                               id<MTLBuffer> __strong * kc_arr = nullptr,
                               id<MTLBuffer> __strong * vc_arr = nullptr,
                               id<MTLBuffer> tree_out_buf = nil,
                               uint32_t max_nodes = 16u) {
        id<MTLBuffer> __strong * kc = kc_arr ? kc_arr : df_kc;
        id<MTLBuffer> __strong * vc = vc_arr ? vc_arr : df_vc;
        id<MTLBuffer> tout = tree_out_buf ? tree_out_buf : df_out_tree;
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        constexpr uint32_t B = 16u;
        constexpr uint32_t B1 = 15u;
        const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);
        const WeightView& lm_use = has_lm_head_draft ? lm_head_draft : lm_head;
        const bool df_h512 = (df_layers[0].mlp_gate.dtype == MGQ_I4_H512 || df_layers[0].mlp_gate.dtype == MGQ_I8_H512);
        const bool df_g256 = (df_layers[0].mlp_gate.dtype == MGQ_I4_G256);
        const bool is_i4_df = (df_layers[0].mlp_gate.dtype == MGQ_I4_G128 || df_g256 || df_h512);
        const bool use_df_w4a8 = (is_i4_df &&
                                  (df_layers[0].q_proj.dtype == MGQ_I4_G128 || df_layers[0].q_proj.dtype == MGQ_I4_G256 || df_layers[0].q_proj.dtype == MGQ_I4_H512 || df_layers[0].q_proj.dtype == MGQ_I8_H512) &&
                                  (df_layers[0].o_proj.dtype == MGQ_I4_G128 || df_layers[0].o_proj.dtype == MGQ_I4_G256 || df_layers[0].o_proj.dtype == MGQ_I4_H512 || df_layers[0].o_proj.dtype == MGQ_I8_H512) &&
                                  (df_layers[0].mlp_down.dtype == MGQ_I4_G128 || df_layers[0].mlp_down.dtype == MGQ_I4_G256 || df_layers[0].mlp_down.dtype == MGQ_I4_H512 || df_layers[0].mlp_down.dtype == MGQ_I8_H512));

        // 1. Raw block embed (row 0 = anchor_tok, rows 1..15 = 201818) -> df_x
        {
            DfEmbedArgsHost ea{anchor_tok, 201818u};
            [enc setComputePipelineState:pso_df_block_embed];
            [enc setBuffer:embed_tokens.buf offset:embed_tokens.offset atIndex:0];
            [enc setBuffer:df_x offset:0 atIndex:1];
            [enc setBytes:&ea length:sizeof(ea) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 2) + 63) / 64, (B + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        barrier();

        // 2. 5 Assistant layers (Wave 23B: Full Fusion -31 barriers + 0B-SRAM NAX df_attn!)
        const bool lm_is_h512 = (lm_use.dtype == MGQ_I4_H512 || lm_use.dtype == MGQ_I8_H512);
        const bool sel_is_h512 = (df_sel_proj.dtype == MGQ_I8_H512);
        const bool lm_is_g256 = (lm_use.dtype == MGQ_I4_G256 || lm_use.dtype == MGQ_I8_G256);
        const bool sel_is_g256 = (df_sel_proj.dtype == MGQ_I8_G256);
        const bool use_lm_w4a8 = (use_df_w4a8 && (lm_is_h512 == sel_is_h512) && (lm_is_g256 == sel_is_g256) &&
                                  (df_sel_proj.dtype == MGQ_I8_G128 || df_sel_proj.dtype == MGQ_I8_G256 || df_sel_proj.dtype == MGQ_I8_H512));
        static const bool env_df_fuse = !getenv("MG_DF_FUSE") || atoi(getenv("MG_DF_FUSE")) != 0;
        const bool df_fuse_h512 = (env_df_fuse && use_df_w4a8 && df_h512 &&
                                   (df_layers[0].aconv_proj.dtype == MGQ_I4_H512 || df_layers[0].aconv_proj.dtype == MGQ_I8_H512) &&
                                   (df_layers[0].mconv_proj.dtype == MGQ_I4_H512 || df_layers[0].mconv_proj.dtype == MGQ_I8_H512));
        const bool df_fused_final_norm = (df_fuse_h512 && use_lm_w4a8 && lm_is_h512);
        const uint32_t df_eff_len = std::min(pos0 + B, MG_SLIDING_WINDOW);
        const bool use_df_nax_attn = df_h512 || (df_eff_len >= 512u);
        const uint32_t df_attn_splits = (df_eff_len >= 512u) ? 8u : ((df_eff_len >= 128u) ? 4u : 2u);
        for (int li = 0; li < 5; ++li) {
            const auto& dl = df_layers[li];
            // input_layernorm (plain) -> df_h (+ dual I8 output into df_c16 when W4A8 active; skipped for li>0 when fused into prev mlp_down!)
            const bool aconv_w4a8 = use_df_w4a8 && (dl.aconv_proj.dtype == MGQ_I4_G128 || dl.aconv_proj.dtype == MGQ_I4_G256 || dl.aconv_proj.dtype == MGQ_I4_H512 || dl.aconv_proj.dtype == MGQ_I8_H512);
            if (!(df_fuse_h512 && li > 0)) {
                MgNormArgs na{MG_HIDDEN, B, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                if (aconv_w4a8) {
                    [enc setComputePipelineState:(df_h512 ? pso_rms_norm_bf16_i8_h512 : (df_g256 ? pso_rms_norm_bf16_i8_g256 : pso_rms_norm_bf16_i8))];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:dl.input_ln.buf offset:dl.input_ln.offset atIndex:1];
                    [enc setBuffer:df_h offset:0 atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                } else {
                    [enc setComputePipelineState:pso_rms_norm];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:dl.input_ln.buf offset:dl.input_ln.offset atIndex:1];
                    [enc setBuffer:df_h offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(df_h512 ? 416 : 256, 1, 1)];
                barrier();
            }

            // attention_conv prep (Wave 23B: Fused SK-reduce + df_dyn write + conv_prep + RHT-512 I8 in 1 kernel!)
            if (df_fuse_h512) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.aconv_proj, 0, B, 1664u, MG_HIDDEN, 4u);
                barrier();
                uint32_t ca[2] = {B, 4u};
                [enc setComputePipelineState:pso_sk_df_conv_prep_i8_h512];
                [enc setBuffer:df_h offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:0 atIndex:1];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                [enc setBuffer:df_dyn offset:0 atIndex:3];
                [enc setBuffer:df_c16 offset:0 atIndex:4];
                [enc setBuffer:buf_act_sc offset:0 atIndex:5];
                [enc setBytes:ca length:sizeof(ca) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            } else {
                if (aconv_w4a8) {
                    encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.aconv_proj, 0, B, 1664u, MG_HIDDEN, 4u);
                    barrier();
                    encode_sk_reduce_bf16(enc, 0, df_dyn, 0, 1664u, MG_HIDDEN, 4u);
                } else {
                    encode_linear(enc, df_h, 0, dl.aconv_proj, df_dyn, 0, B, 1664u, MG_HIDDEN);
                }
                barrier();
                if (use_df_w4a8 && df_h512) {
                    uint32_t mt = B;
                    [enc setComputePipelineState:pso_df_conv_prep_i8_h512_batch];
                    [enc setBuffer:df_h offset:0 atIndex:0];
                    [enc setBuffer:df_dyn offset:0 atIndex:1];
                    [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    [enc setBytes:&mt length:sizeof(mt) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                } else if (use_df_w4a8) {
                    [enc setComputePipelineState:(df_g256 ? pso_df_conv_prep_i8_g256 : pso_df_conv_prep_i8)];
                    [enc setBuffer:df_h offset:0 atIndex:0];
                    [enc setBuffer:df_dyn offset:0 atIndex:1];
                    [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    uint32_t ng = df_g256 ? (MG_HIDDEN >> 8) : (MG_HIDDEN >> 7);
                    [enc dispatchThreadgroups:MTLSizeMake((ng + 7) / 8, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_df_conv_prep];
                    [enc setBuffer:df_h offset:0 atIndex:0];
                    [enc setBuffer:df_dyn offset:0 atIndex:1];
                    [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, (B + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
            }
            barrier();

            // Q, K, V concurrently via non-overlapping Split-K=4 slices
            constexpr NSUInteger kDfQPart  = 4ULL * 16ULL * 4096ULL * sizeof(float); // 1 MiB
            constexpr NSUInteger kDfKvPart = 4ULL * 16ULL * 1024ULL * sizeof(float); // 256 KiB
            if (use_df_w4a8) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.q_proj, 0,                    B, 4096u, MG_HIDDEN, 4u);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.k_proj, kDfQPart,             B, 1024u, MG_HIDDEN, 4u);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.v_proj, kDfQPart + kDfKvPart, B, 1024u, MG_HIDDEN, 4u);
            } else {
                encode_q4_sk_raw(enc, df_c16, 0, dl.q_proj, 0,                     4096u, MG_HIDDEN, 4u);
                encode_q4_sk_raw(enc, df_c16, 0, dl.k_proj, kDfQPart,              1024u, MG_HIDDEN, 4u);
                encode_q4_sk_raw(enc, df_c16, 0, dl.v_proj, kDfQPart + kDfKvPart,  1024u, MG_HIDDEN, 4u);
            }
            barrier();
            // Wave 13: FUSED Split-K Reduce(Q/K/V) + QK-norm + RoPE + Ring KV write! (Eliminates 15 reduces + 5 barriers!)
            {
                DfQkRopeArgsHost qa{B, pos0, 1u | (4u << 8)};
                [enc setComputePipelineState:pso_sk_df_qk_rope_kv];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:kDfQPart atIndex:1];
                [enc setBuffer:buf_sk_part offset:kDfQPart + kDfKvPart atIndex:2];
                [enc setBuffer:df_q offset:0 atIndex:3];
                [enc setBuffer:dl.q_norm.buf offset:dl.q_norm.offset atIndex:4];
                [enc setBuffer:dl.k_norm.buf offset:dl.k_norm.offset atIndex:5];
                [enc setBuffer:kc[li] offset:0 atIndex:6];
                [enc setBuffer:vc[li] offset:0 atIndex:7];
                [enc setBytes:&qa length:sizeof(qa) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(40u, B, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            barrier();

            // Non-causal block attention -> df_attn_out (Wave 23B: 0B-SRAM execution_simdgroup NAX FlashAttention!)
            if (use_df_w4a8 && use_df_nax_attn) {
                DfAttnNaxArgsHost na{pos0, df_attn_splits, sm_scale};
                [enc setComputePipelineState:pso_df_attn_nax_split];
                [enc setBuffer:df_q offset:0 atIndex:0];
                [enc setBuffer:kc[li] offset:0 atIndex:1];
                [enc setBuffer:vc[li] offset:0 atIndex:2];
                [enc setBuffer:buf_part_o offset:0 atIndex:3];
                [enc setBuffer:buf_part_m offset:0 atIndex:4];
                [enc setBuffer:buf_part_l offset:0 atIndex:5];
                [enc setBytes:&na length:sizeof(na) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(8u, 1u, df_attn_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                barrier();

                [enc setComputePipelineState:(df_h512 ? pso_df_attn_reduce_i8_h512 : (df_g256 ? pso_df_attn_reduce_i8_g256 : pso_df_attn_reduce_i8))];
                [enc setBuffer:buf_part_o offset:0 atIndex:0];
                [enc setBuffer:buf_part_m offset:0 atIndex:1];
                [enc setBuffer:buf_part_l offset:0 atIndex:2];
                [enc setBuffer:df_attn_out offset:0 atIndex:3];
                [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                [enc setBytes:&na length:sizeof(na) atIndex:5];
                if (df_h512) {
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(df_g256 ? 16u : 32u, B, 1) threadsPerThreadgroup:MTLSizeMake(df_g256 ? 64 : 32, 1, 1)];
                }
            } else if (use_df_w4a8) {
                DfAttnArgsHost aa{pos0, sm_scale};
                [enc setComputePipelineState:(df_g256 ? pso_df_attn_i8_g256 : pso_df_attn_i8)];
                [enc setBuffer:df_q offset:0 atIndex:0];
                [enc setBuffer:kc[li] offset:0 atIndex:1];
                [enc setBuffer:vc[li] offset:0 atIndex:2];
                [enc setBuffer:df_attn_out offset:0 atIndex:3];
                [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                [enc setBytes:&aa length:sizeof(aa) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(df_g256 ? 16u : 32u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                DfAttnArgsHost aa{pos0, sm_scale};
                [enc setComputePipelineState:pso_df_attn];
                [enc setBuffer:df_q offset:0 atIndex:0];
                [enc setBuffer:kc[li] offset:0 atIndex:1];
                [enc setBuffer:vc[li] offset:0 atIndex:2];
                [enc setBuffer:df_attn_out offset:0 atIndex:3];
                [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32u, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();

            // O_proj + FUSED Split-K Reduce + conv_finish_add (+ post_attn_ln + RHT-512 I8 in Wave 23B!)
            if (df_fuse_h512) {
                encode_w4a8_sk_raw(enc, df_attn_out, 0, buf_act_sc, 0, dl.o_proj, 0, B, MG_HIDDEN, 4096u, 4u);
                barrier();
                uint32_t fa[2] = {4u, 1u}; // sk=4, write_bf16=1
                [enc setComputePipelineState:pso_sk_df_conv_finish_norm_i8_h512];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:0 atIndex:1];
                [enc setBuffer:df_dyn offset:0 atIndex:2];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:3];
                [enc setBuffer:dl.post_attn_ln.buf offset:dl.post_attn_ln.offset atIndex:4];
                [enc setBuffer:df_h offset:0 atIndex:5];
                [enc setBuffer:df_c16 offset:0 atIndex:6];
                [enc setBuffer:buf_act_sc offset:0 atIndex:7];
                [enc setBytes:fa length:sizeof(fa) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                barrier();

                // mlp_conv prep (Wave 23B: Fused SK-reduce + df_dyn write + conv_prep + RHT-512 I8!)
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mconv_proj, 0, B, 1664u, MG_HIDDEN, 4u);
                barrier();
                uint32_t ca[2] = {B, 4u};
                [enc setComputePipelineState:pso_sk_df_conv_prep_i8_h512];
                [enc setBuffer:df_h offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:0 atIndex:1];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                [enc setBuffer:df_dyn offset:0 atIndex:3];
                [enc setBuffer:df_c16 offset:0 atIndex:4];
                [enc setBuffer:buf_act_sc offset:0 atIndex:5];
                [enc setBytes:ca length:sizeof(ca) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            } else {
                if (use_df_w4a8) {
                    encode_w4a8_sk_raw(enc, df_attn_out, 0, buf_act_sc, 0, dl.o_proj, 0, B, MG_HIDDEN, 4096u, 4u);
                    barrier();
                    uint32_t osk = 4u;
                    [enc setComputePipelineState:pso_sk_df_conv_finish];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:buf_sk_part offset:0 atIndex:1];
                    [enc setBuffer:df_dyn offset:0 atIndex:2];
                    [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:3];
                    [enc setBytes:&osk length:sizeof(osk) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, (B + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                } else {
                    encode_linear(enc, df_attn_out, 0, dl.o_proj, df_o, 0, B, MG_HIDDEN, 4096u);
                    barrier();
                    [enc setComputePipelineState:pso_df_conv_finish];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:df_o offset:0 atIndex:1];
                    [enc setBuffer:df_dyn offset:0 atIndex:2];
                    [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, (B + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
                barrier();

                // post_attention_layernorm (plain) -> df_h (+ dual I8 output into df_c16 when W4A8 active!)
                const bool mconv_w4a8 = use_df_w4a8 && (dl.mconv_proj.dtype == MGQ_I4_G128 || dl.mconv_proj.dtype == MGQ_I4_G256 || dl.mconv_proj.dtype == MGQ_I4_H512 || dl.mconv_proj.dtype == MGQ_I8_H512);
                {
                    MgNormArgs na{MG_HIDDEN, B, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                    if (mconv_w4a8) {
                        [enc setComputePipelineState:(df_h512 ? pso_rms_norm_bf16_i8_h512 : (df_g256 ? pso_rms_norm_bf16_i8_g256 : pso_rms_norm_bf16_i8))];
                        [enc setBuffer:df_x offset:0 atIndex:0];
                        [enc setBuffer:dl.post_attn_ln.buf offset:dl.post_attn_ln.offset atIndex:1];
                        [enc setBuffer:df_h offset:0 atIndex:2];
                        [enc setBuffer:df_c16 offset:0 atIndex:3];
                        [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                        [enc setBytes:&na length:sizeof(na) atIndex:5];
                    } else {
                        [enc setComputePipelineState:pso_rms_norm];
                        [enc setBuffer:df_x offset:0 atIndex:0];
                        [enc setBuffer:dl.post_attn_ln.buf offset:dl.post_attn_ln.offset atIndex:1];
                        [enc setBuffer:df_h offset:0 atIndex:2];
                        [enc setBytes:&na length:sizeof(na) atIndex:3];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(df_h512 ? 416 : 256, 1, 1)];
                }
                barrier();

                // mlp_conv prep (Native W4A8 for mconv_proj + zero-barrier I8 quant!)
                if (mconv_w4a8) {
                    encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mconv_proj, 0, B, 1664u, MG_HIDDEN, 4u);
                    barrier();
                    encode_sk_reduce_bf16(enc, 0, df_dyn, 0, 1664u, MG_HIDDEN, 4u);
                } else {
                    encode_linear(enc, df_h, 0, dl.mconv_proj, df_dyn, 0, B, 1664u, MG_HIDDEN);
                }
                barrier();
                if (use_df_w4a8 && df_h512) {
                    uint32_t mt = B;
                    [enc setComputePipelineState:pso_df_conv_prep_i8_h512_batch];
                    [enc setBuffer:df_h offset:0 atIndex:0];
                    [enc setBuffer:df_dyn offset:0 atIndex:1];
                    [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    [enc setBytes:&mt length:sizeof(mt) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                } else if (use_df_w4a8) {
                    [enc setComputePipelineState:(df_g256 ? pso_df_conv_prep_i8_g256 : pso_df_conv_prep_i8)];
                    [enc setBuffer:df_h offset:0 atIndex:0];
                    [enc setBuffer:df_dyn offset:0 atIndex:1];
                    [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    uint32_t ng = df_g256 ? (MG_HIDDEN >> 8) : (MG_HIDDEN >> 7);
                    [enc dispatchThreadgroups:MTLSizeMake((ng + 7) / 8, B, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_df_conv_prep];
                    [enc setBuffer:df_h offset:0 atIndex:0];
                    [enc setBuffer:df_dyn offset:0 atIndex:1];
                    [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, (B + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
            }
            barrier();

            // CONCURRENT MLP gate + up -> Wave 20 Direct BF16 (sk=1) or Fused Split-K SwiGLU
            static const uint32_t env_df_ms = getenv("MG_H512_MS") ? (uint32_t)std::max(1, atoi(getenv("MG_H512_MS"))) : 1u;
            static const bool env_par_sw = getenv("MG_PAR_SWIGLU") && atoi(getenv("MG_PAR_SWIGLU")) != 0;
            const uint32_t df_mlp_sk = use_df_w4a8 ? (df_h512 ? env_df_ms : (df_g256 ? 2u : 4u)) : 8u;
            const NSUInteger kDfMlpPart = (NSUInteger)df_mlp_sk * 16ULL * MG_INTERMEDIATE * sizeof(float);
            if (use_df_w4a8 && df_h512 && df_mlp_sk == 1u && !env_par_sw) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_gate, 0, B, MG_INTERMEDIATE, MG_HIDDEN, 1u, df_mgate, true);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_up,   0, B, MG_INTERMEDIATE, MG_HIDDEN, 1u, df_mup,   true);
                barrier();
                uint32_t dr[2] = {MG_INTERMEDIATE, B};
                [enc setComputePipelineState:pso_swiglu_bf16_i8_h512];
                [enc setBuffer:df_mgate offset:0 atIndex:0];
                [enc setBuffer:df_mup offset:0 atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:dr length:sizeof(dr) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            } else {
            if (use_df_w4a8) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_gate, 0,          B, MG_INTERMEDIATE, MG_HIDDEN, df_mlp_sk);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_up,   kDfMlpPart, B, MG_INTERMEDIATE, MG_HIDDEN, df_mlp_sk);
            } else {
                encode_q4_sk_raw(enc, df_c16, 0, dl.mlp_gate, 0,          MG_INTERMEDIATE, MG_HIDDEN, df_mlp_sk);
                encode_q4_sk_raw(enc, df_c16, 0, dl.mlp_up,   kDfMlpPart, MG_INTERMEDIATE, MG_HIDDEN, df_mlp_sk);
            }
            barrier();
            if (use_df_w4a8 && df_h512 && env_par_sw) {
                MgGemmArgs ga{B, MG_INTERMEDIATE, MG_HIDDEN, df_mlp_sk};
                [enc setComputePipelineState:pso_sk_swiglu_rht512_p1];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:kDfMlpPart atIndex:1];
                [enc setBuffer:df_mgate offset:0 atIndex:2];
                [enc setBuffer:df_mup offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8u, B, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
                barrier();
                [enc setComputePipelineState:pso_rht512_quant_i8_p2];
                [enc setBuffer:df_mgate offset:0 atIndex:0];
                [enc setBuffer:df_mup offset:0 atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(8u, B, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
            } else if (use_df_w4a8) {
                MgGemmArgs ga{B, MG_INTERMEDIATE, MG_HIDDEN, df_mlp_sk};
                [enc setComputePipelineState:(df_h512 ? pso_sk_reduce_swiglu_i8_h512 : (df_g256 ? pso_sk_reduce_swiglu_i8_g256 : pso_sk_reduce_swiglu_i8))];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:kDfMlpPart atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                if (df_h512) {
                    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else {
                    uint32_t ng = df_g256 ? (MG_INTERMEDIATE >> 8) : (MG_INTERMEDIATE >> 7);
                    [enc dispatchThreadgroups:MTLSizeMake((ng + 7) / 8, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                MgGemmArgs ga{B, MG_INTERMEDIATE, MG_HIDDEN, 8u};
                uint32_t total4 = (B * MG_INTERMEDIATE) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_swiglu];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:kDfMlpPart atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            }
            barrier();

            // MLP down + FUSED Split-K Reduce + conv_finish_add (+ next input_ln or final df_norm in Wave 23B!)
            if (df_fuse_h512 && (li < 4 || df_fused_final_norm)) {
                uint32_t df_dsk = 4u;
                encode_w4a8_sk_raw(enc, df_mact, 0, buf_act_sc, 0, dl.mlp_down, 0, B, MG_HIDDEN, MG_INTERMEDIATE, df_dsk);
                barrier();
                const bool is_final = (li == 4);
                const WeightView& next_ln = is_final ? df_norm : df_layers[li + 1].input_ln;
                uint32_t fa[2] = {df_dsk, is_final ? 2u : 1u}; // is_final -> shift_row1_for_lm=1, write_bf16=0
                [enc setComputePipelineState:pso_sk_df_conv_finish_norm_i8_h512];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:0 atIndex:1];
                [enc setBuffer:df_dyn offset:0 atIndex:2];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:3];
                [enc setBuffer:next_ln.buf offset:next_ln.offset atIndex:4];
                [enc setBuffer:(is_final ? df_c16 : df_h) offset:0 atIndex:5];
                [enc setBuffer:(is_final ? df_h : df_c16) offset:0 atIndex:6];
                [enc setBuffer:buf_act_sc offset:0 atIndex:7];
                [enc setBytes:fa length:sizeof(fa) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
            } else if (use_df_w4a8) {
                uint32_t df_dsk = df_h512 ? 4u : (df_g256 ? 8u : 16u);
                encode_w4a8_sk_raw(enc, df_mact, 0, buf_act_sc, 0, dl.mlp_down, 0, B, MG_HIDDEN, MG_INTERMEDIATE, df_dsk);
                barrier();
                [enc setComputePipelineState:pso_sk_df_conv_finish];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:0 atIndex:1];
                [enc setBuffer:df_dyn offset:0 atIndex:2];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:3];
                [enc setBytes:&df_dsk length:sizeof(df_dsk) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, (B + 3) / 4, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            } else {
                encode_linear(enc, df_mact, 0, dl.mlp_down, df_o, 0, B, MG_HIDDEN, MG_INTERMEDIATE);
                barrier();
                [enc setComputePipelineState:pso_df_conv_finish];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:df_o offset:0 atIndex:1];
                [enc setBuffer:df_dyn offset:0 atIndex:2];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, (B + 3) / 4, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            barrier();
        }

        // 3. Final norm on rows 1..15 (skipped when Wave 23B already fused it into L4 mlp_down!)
        if (!df_fused_final_norm) {
            if (use_lm_w4a8) {
                MgNormArgs na{MG_HIDDEN, B, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                [enc setComputePipelineState:(lm_is_h512 ? pso_rms_norm_i8_h512 : (lm_is_g256 ? pso_rms_norm_i8_g256 : pso_rms_norm_i8))];
                [enc setBuffer:df_x offset:(NSUInteger)MG_HIDDEN * 2 atIndex:0];
                [enc setBuffer:df_norm.buf offset:df_norm.offset atIndex:1];
                [enc setBuffer:df_h offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&na length:sizeof(na) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(lm_is_h512 ? 416 : 256, 1, 1)];
            } else {
                MgNormArgs na{MG_HIDDEN, B1, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                [enc setComputePipelineState:pso_rms_norm];
                [enc setBuffer:df_x offset:(NSUInteger)MG_HIDDEN * 2 atIndex:0];
                [enc setBuffer:df_norm.buf offset:df_norm.offset atIndex:1];
                [enc setBuffer:df_h offset:0 atIndex:2];
                [enc setBytes:&na length:sizeof(na) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();
        }

        // 4. Shared target LM head (Wave 20: Direct BF16 on H512 -> 2x less logit DRAM!) + candidate selector proj CONCURRENTLY!
        {
            constexpr NSUInteger kSelPartOff = 16ULL * 1024ULL * 1024ULL;
            const bool lm_bf16_fast = (use_lm_w4a8 && lm_is_h512);
            if (lm_bf16_fast) {
                encode_w4a8_sk_raw(enc, df_h, 0, buf_act_sc, 0, lm_use,      0,           B, MG_VOCAB, MG_HIDDEN, 1u, buf_sk_part, true);
                encode_w4a8_sk_raw(enc, df_h, 0, buf_act_sc, 0, df_sel_proj, kSelPartOff, B, 256u,     MG_HIDDEN, 8u);
            } else if (use_lm_w4a8) {
                encode_w4a8_sk_raw(enc, df_h, 0, buf_act_sc, 0, lm_use,      0,           B, MG_VOCAB, MG_HIDDEN, 1u);
                encode_w4a8_sk_raw(enc, df_h, 0, buf_act_sc, 0, df_sel_proj, kSelPartOff, B, 256u,     MG_HIDDEN, 8u);
            } else {
                encode_q4_sk_raw(enc, df_h, 0, lm_use, 0, MG_VOCAB, MG_HIDDEN, 1u);
                if (df_sel_proj.dtype == MGQ_I8_G128) {
                    encode_q4_sk_raw(enc, df_h, 0, df_sel_proj, kSelPartOff, 256u, MG_HIDDEN, 8u);
                } else {
                    encode_linear(enc, df_h, 0, df_sel_proj, df_sg_h, 0, B1, 256u, MG_HIDDEN, false);
                }
            }
            barrier();

            // 5a. LM_head_draft Chunk Top-16 Pass 1 CONCURRENTLY with df_sel_proj reduce!
            if (lm_bf16_fast) {
                DfTopkArgsHost ta{MG_VOCAB, B1, 64u};
                [enc setComputePipelineState:pso_df_topk_p1_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:df_p1_v offset:0 atIndex:1];
                [enc setBuffer:df_p1_i offset:0 atIndex:2];
                [enc setBytes:&ta length:sizeof(ta) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64u, B1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                struct DfSkTopkArgsHost { uint32_t vocab, rows, chunks, split_k, M_stride; };
                DfSkTopkArgsHost sta{MG_VOCAB, B1, 64u, 1u, 16u};
                [enc setComputePipelineState:pso_df_sk_topk_p1];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:df_p1_v offset:0 atIndex:1];
                [enc setBuffer:df_p1_i offset:0 atIndex:2];
                [enc setBytes:&sta length:sizeof(sta) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64u, B1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (df_sel_proj.dtype == MGQ_I8_G128 || df_sel_proj.dtype == MGQ_I8_G256 || df_sel_proj.dtype == MGQ_I8_H512) {
                encode_sk_reduce_bf16(enc, kSelPartOff, df_sg_h, 0, 256u, MG_HIDDEN, 8u);
            }
        }
        barrier();

        // 5b. Top-16 Pass 2
        {
            DfTopkArgsHost ta{MG_VOCAB, B1, 64u};
            [enc setComputePipelineState:pso_df_topk_p2];
            [enc setBuffer:df_p1_v offset:0 atIndex:0];
            [enc setBuffer:df_p1_i offset:0 atIndex:1];
            [enc setBuffer:df_uv offset:0 atIndex:2];
            [enc setBuffer:df_ui offset:0 atIndex:3];
            [enc setBytes:&ta length:sizeof(ta) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(B1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            barrier();
        }

        // 6. GPU Adaptive 16/32-Node Best-First Tree Builder -> MgTreeOut in df_out_tree
        {
            static const uint32_t env_invt = getenv("MG_TREE_INVT") ? (uint32_t)std::clamp(atoi(getenv("MG_TREE_INVT")), 0, 250) : 0u;
            DfWalkArgsHost wa{B1 | (env_invt << 8), MG_VOCAB, anchor_tok, max_nodes};
            [enc setComputePipelineState:pso_df_tree_build];
            [enc setBuffer:df_uv offset:0 atIndex:0];
            [enc setBuffer:df_ui offset:0 atIndex:1];
            [enc setBuffer:df_sg_h offset:0 atIndex:2];
            [enc setBuffer:df_pred_cb.buf offset:df_pred_cb.offset atIndex:3];
            [enc setBuffer:df_succ_cb.buf offset:df_succ_cb.offset atIndex:4];
            [enc setBuffer:tout offset:0 atIndex:5];
            [enc setBytes:&wa length:sizeof(wa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // TRUE BATCHED DFlash-2 Draft for K <= 32 concurrent slots in ONE 1.44 GiB weight sweep!
    // Wave 18: Direct dynamic_extent (SK=1, zero partials!) when df_batch_h512 && M_tot >= 128!
    void encode_df_draft_batch(id<MTLComputeCommandEncoder> enc,
                               int K,
                               const uint32_t* anchors,
                               const uint32_t* pos0s,
                               id<MTLBuffer> __strong * const * kc_ptrs,
                               id<MTLBuffer> __strong * const * vc_ptrs,
                               id<MTLBuffer> __strong * tree_outs)
    {
        if (K <= 0) return;
        if (K == 1) {
            encode_df_draft_block(enc, anchors[0], pos0s[0], kc_ptrs[0], vc_ptrs[0], tree_outs[0], 16u);
            return;
        }
        auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        const uint32_t M_tot = (uint32_t)(K * 16);
        const uint32_t M_pad = ((M_tot + 31u) / 32u) * 32u;
        const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);

        // 1. Raw block embeds for all K slots concurrently -> df_x[s*16 .. s*16+15]
        for (int s = 0; s < K; ++s) {
            DfEmbedArgsHost ea{anchors[s], 201818u};
            [enc setComputePipelineState:pso_df_block_embed];
            [enc setBuffer:embed_tokens.buf offset:embed_tokens.offset atIndex:0];
            [enc setBuffer:df_x offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:1];
            [enc setBytes:&ea length:sizeof(ea) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 2) + 63) / 64, 4u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        }
        barrier();

        const WeightView& lm_use = has_lm_head_draft ? lm_head_draft : lm_head;
        const bool df_batch_h512 = (
            M_tot >= 32u && (M_tot % 32u == 0u) &&
            (df_layers[0].mlp_gate.dtype == MGQ_I4_H512 || df_layers[0].mlp_gate.dtype == MGQ_I8_H512) &&
            (df_layers[0].aconv_proj.dtype == MGQ_I4_H512 || df_layers[0].aconv_proj.dtype == MGQ_I8_H512) &&
            (lm_use.dtype == MGQ_I4_H512 || lm_use.dtype == MGQ_I8_H512) &&
            df_sel_proj.dtype == MGQ_I8_H512);
        const bool df_batch_w4a8 = df_batch_h512 || (
            M_tot >= 64u && (M_tot % 64u == 0u) &&
            df_layers[0].mlp_gate.dtype == MGQ_I4_G256 &&
            df_layers[0].aconv_proj.dtype == MGQ_I4_G256 &&
            (lm_use.dtype == MGQ_I4_G256 || lm_use.dtype == MGQ_I8_G256) &&
            df_sel_proj.dtype == MGQ_I8_G256);

        // Helper: W4A8_H512 direct dynamic_extent (M_tot >= 128, ZERO partials!) or Split-K for M_tot < 128
        static const bool env_batch_direct = !getenv("MG_BATCH_DIRECT") || atoi(getenv("MG_BATCH_DIRECT")) != 0;
        const bool df_direct = (df_batch_h512 && M_tot >= 128u && env_batch_direct);
        const uint32_t sk_d   = df_batch_w4a8 ? ((M_tot <= 64u) ? (df_batch_h512 ? 2u : 4u) : 2u) : ((M_pad <= 64u) ? 4u : 2u);
        const uint32_t sk_qkv = df_batch_w4a8 ? 2u : sk_d;
        const uint32_t sk_mlp = df_batch_w4a8 ? ((M_tot <= 64u) ? (df_batch_h512 ? 1u : 2u) : 1u) : sk_d;
        const uint32_t sk_dm  = df_batch_w4a8 ? ((M_tot <= 64u) ? 4u : 2u) : ((M_pad <= 64u) ? 8u : 4u);
        auto run_df_lin = [&](id<MTLBuffer> x, const WeightView& W, id<MTLBuffer> y, uint32_t N, uint32_t Kdim, uint32_t sk) {
            if (W.dtype == MGQ_I4_G128 || W.dtype == MGQ_I4_G256) {
                MgGemmArgs a{M_pad, N, Kdim, sk};
                [enc setComputePipelineState:(W.dtype == MGQ_I4_G256 ? pso_i4_g256_nax_32x32_sk : pso_i4_nax_32x32_sk)];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, M_pad / 32, sk) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();
                uint32_t t4 = (M_pad * N) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:y offset:0 atIndex:1];
                [enc setBytes:&a length:sizeof(a) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((t4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_linear(enc, x, 0, W, y, 0, M_tot, N, Kdim, false);
            }
        };

        // 2. 5 Assistant layers: ONE weight sweep across ALL K*16 rows!
        const NSUInteger kDfQSk   = (NSUInteger)sk_qkv * M_pad * 4096ULL * sizeof(float);
        const NSUInteger kDfKvSk  = (NSUInteger)sk_qkv * M_pad * 1024ULL * sizeof(float);
        const NSUInteger kDfMlpSk = (NSUInteger)sk_mlp * M_pad * MG_INTERMEDIATE * sizeof(float);
        const bool df_batch_fuse = df_batch_h512 && !(getenv("MG_DF_FUSE") && atoi(getenv("MG_DF_FUSE")) == 0);
        for (int li = 0; li < 5; ++li) {
            const auto& dl = df_layers[li];
            if (!df_batch_fuse || li == 0) {
                MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                if (df_batch_w4a8) {
                    [enc setComputePipelineState:(df_batch_h512 ? pso_rms_norm_bf16_i8_h512 : pso_rms_norm_bf16_i8_g256)];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:dl.input_ln.buf offset:dl.input_ln.offset atIndex:1];
                    [enc setBuffer:df_h offset:0 atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                } else {
                    [enc setComputePipelineState:pso_rms_norm];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:dl.input_ln.buf offset:dl.input_ln.offset atIndex:1];
                    [enc setBuffer:df_h offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(df_batch_h512 ? 416 : 256, 1, 1)];
                barrier();
            }

            if (df_direct) {
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.aconv_proj, df_dyn, 0, M_tot, 1664u, MG_HIDDEN);
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.aconv_proj, 0, M_tot, 1664u, MG_HIDDEN, sk_d);
                barrier();
                encode_sk_reduce_bf16(enc, 0, df_dyn, 0, 1664u, MG_HIDDEN, sk_d, false, M_tot);
            } else {
                run_df_lin(df_h, dl.aconv_proj, df_dyn, 1664u, MG_HIDDEN, sk_d);
            }
            barrier();
            if (df_batch_w4a8) {
                [enc setComputePipelineState:(df_batch_h512 ? pso_df_conv_prep_i8_h512_batch : pso_df_conv_prep_i8_g256_batch)];
                [enc setBuffer:df_h offset:0 atIndex:0];
                [enc setBuffer:df_dyn offset:0 atIndex:1];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                [enc setBuffer:df_c16 offset:0 atIndex:3];
                [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                [enc setBytes:&M_tot length:sizeof(M_tot) atIndex:5];
                if (df_batch_h512) {
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 8) + 7u) / 8u, M_tot, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                for (int s = 0; s < K; ++s) {
                    [enc setComputePipelineState:pso_df_conv_prep];
                    [enc setBuffer:df_h   offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:0];
                    [enc setBuffer:df_dyn offset:(NSUInteger)s * 16ULL * 1664ULL * 2   atIndex:1];
                    [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, 4u, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
            }
            barrier();

            // Q, K, V concurrently via W4A8_H512 direct dynamic_extent (M>=128) or Split-K!
            if (df_direct) {
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.q_proj, df_q,     0, M_tot, 4096u, MG_HIDDEN);
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.k_proj, df_k_tmp, 0, M_tot, 1024u, MG_HIDDEN);
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.v_proj, df_v_tmp, 0, M_tot, 1024u, MG_HIDDEN);
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.q_proj, 0,                M_tot, 4096u, MG_HIDDEN, sk_qkv);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.k_proj, kDfQSk,           M_tot, 1024u, MG_HIDDEN, sk_qkv);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.v_proj, kDfQSk + kDfKvSk, M_tot, 1024u, MG_HIDDEN, sk_qkv);
                barrier();
                encode_sk_reduce_bf16(enc, 0,                df_q,     0, 4096u, MG_HIDDEN, sk_qkv, false, M_tot);
                encode_sk_reduce_bf16(enc, kDfQSk,           df_k_tmp, 0, 1024u, MG_HIDDEN, sk_qkv, false, M_tot);
                encode_sk_reduce_bf16(enc, kDfQSk + kDfKvSk, df_v_tmp, 0, 1024u, MG_HIDDEN, sk_qkv, false, M_tot);
            } else if (dl.q_proj.dtype == MGQ_I4_G128 || dl.q_proj.dtype == MGQ_I4_G256) {
                MgGemmArgs qa{M_pad, 4096u, MG_HIDDEN, sk_d}, kva{M_pad, 1024u, MG_HIDDEN, sk_d};
                [enc setComputePipelineState:(dl.q_proj.dtype == MGQ_I4_G256 ? pso_i4_g256_nax_32x32_sk : pso_i4_nax_32x32_sk)];
                [enc setBuffer:df_c16 offset:0 atIndex:0];
                [enc setBuffer:dl.q_proj.buf offset:dl.q_proj.offset atIndex:1];
                [enc setBuffer:dl.q_proj.buf offset:dl.q_proj.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&qa length:sizeof(qa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4096u / 32, M_pad / 32, sk_d) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setBuffer:dl.k_proj.buf offset:dl.k_proj.offset atIndex:1];
                [enc setBuffer:dl.k_proj.buf offset:dl.k_proj.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:kDfQSk atIndex:3];
                [enc setBytes:&kva length:sizeof(kva) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(1024u / 32, M_pad / 32, sk_d) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setBuffer:dl.v_proj.buf offset:dl.v_proj.offset atIndex:1];
                [enc setBuffer:dl.v_proj.buf offset:dl.v_proj.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:kDfQSk + kDfKvSk atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1024u / 32, M_pad / 32, sk_d) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();

                uint32_t q4 = (M_pad * 4096u) >> 2, kv4 = (M_pad * 1024u) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0]; [enc setBuffer:df_q offset:0 atIndex:1]; [enc setBytes:&qa length:sizeof(qa) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((q4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:buf_sk_part offset:kDfQSk atIndex:0]; [enc setBuffer:df_k_tmp offset:0 atIndex:1]; [enc setBytes:&kva length:sizeof(kva) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((kv4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:buf_sk_part offset:kDfQSk + kDfKvSk atIndex:0]; [enc setBuffer:df_v_tmp offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake((kv4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_linear(enc, df_c16, 0, dl.q_proj, df_q,     0, M_tot, 4096u, MG_HIDDEN, false);
                encode_linear(enc, df_c16, 0, dl.k_proj, df_k_tmp, 0, M_tot, 1024u, MG_HIDDEN, false);
                encode_linear(enc, df_c16, 0, dl.v_proj, df_v_tmp, 0, M_tot, 1024u, MG_HIDDEN, false);
            }
            barrier();

            for (int s = 0; s < K; ++s) {
                DfQkRopeArgsHost qa{16u, pos0s[s], 1u};
                [enc setComputePipelineState:pso_df_qk_rope_kv];
                [enc setBuffer:df_q     offset:(NSUInteger)s * 16ULL * 4096ULL * 2 atIndex:0];
                [enc setBuffer:df_k_tmp offset:(NSUInteger)s * 16ULL * 1024ULL * 2 atIndex:1];
                [enc setBuffer:df_v_tmp offset:(NSUInteger)s * 16ULL * 1024ULL * 2 atIndex:2];
                [enc setBuffer:dl.q_norm.buf offset:dl.q_norm.offset atIndex:3];
                [enc setBuffer:dl.k_norm.buf offset:dl.k_norm.offset atIndex:4];
                [enc setBuffer:kc_ptrs[s][li] offset:0 atIndex:5];
                [enc setBuffer:vc_ptrs[s][li] offset:0 atIndex:6];
                [enc setBytes:&qa length:sizeof(qa) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(40u, 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            barrier();

            if (df_batch_h512) {
                // Wave 23B: 0B-SRAM NAX execution_simdgroup Split-K df_attn for all K Swarm slots concurrently!
                const NSUInteger po_slot_bytes = 16ULL * 32ULL * max_splits * MG_HEAD_DIM * sizeof(float);
                const NSUInteger pm_slot_bytes = 16ULL * 32ULL * max_splits * sizeof(float);
                for (int s = 0; s < K; ++s) {
                    const uint32_t df_eff = std::min(pos0s[s] + 16u, MG_SLIDING_WINDOW);
                    const uint32_t df_sp  = std::min(max_splits, (df_eff >= 512u) ? 8u : ((df_eff >= 128u) ? 4u : 2u));
                    DfAttnNaxArgsHost na{pos0s[s], df_sp, sm_scale};
                    [enc setComputePipelineState:pso_df_attn_nax_split];
                    [enc setBuffer:df_q           offset:(NSUInteger)s * 16ULL * 4096ULL * 2 atIndex:0];
                    [enc setBuffer:kc_ptrs[s][li] offset:0 atIndex:1];
                    [enc setBuffer:vc_ptrs[s][li] offset:0 atIndex:2];
                    [enc setBuffer:buf_part_o     offset:(NSUInteger)s * po_slot_bytes atIndex:3];
                    [enc setBuffer:buf_part_m     offset:(NSUInteger)s * pm_slot_bytes atIndex:4];
                    [enc setBuffer:buf_part_l     offset:(NSUInteger)s * pm_slot_bytes atIndex:5];
                    [enc setBytes:&na length:sizeof(na) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(8u, 1u, df_sp) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                barrier();
                for (int s = 0; s < K; ++s) {
                    const uint32_t df_eff = std::min(pos0s[s] + 16u, MG_SLIDING_WINDOW);
                    const uint32_t df_sp  = std::min(max_splits, (df_eff >= 512u) ? 8u : ((df_eff >= 128u) ? 4u : 2u));
                    DfAttnNaxArgsHost na{pos0s[s], df_sp, sm_scale};
                    [enc setComputePipelineState:pso_df_attn_reduce_i8_h512];
                    [enc setBuffer:buf_part_o offset:(NSUInteger)s * po_slot_bytes atIndex:0];
                    [enc setBuffer:buf_part_m offset:(NSUInteger)s * pm_slot_bytes atIndex:1];
                    [enc setBuffer:buf_part_l offset:(NSUInteger)s * pm_slot_bytes atIndex:2];
                    [enc setBuffer:df_c16     offset:(NSUInteger)s * 16ULL * 4096ULL atIndex:3];
                    [enc setBuffer:buf_act_sc offset:(NSUInteger)s * 16ULL * sizeof(float) atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            } else {
                for (int s = 0; s < K; ++s) {
                    if (df_batch_w4a8 && !df_batch_h512) {
                        DfAttnArgsHost aa{pos0s[s], sm_scale, (uint32_t)(s * 16), M_tot};
                        [enc setComputePipelineState:pso_df_attn_i8_g256];
                        [enc setBuffer:df_q           offset:(NSUInteger)s * 16ULL * 4096ULL * 2 atIndex:0];
                        [enc setBuffer:kc_ptrs[s][li] offset:0 atIndex:1];
                        [enc setBuffer:vc_ptrs[s][li] offset:0 atIndex:2];
                        [enc setBuffer:df_attn_out    offset:(NSUInteger)s * 16ULL * 4096ULL atIndex:3];
                        [enc setBuffer:buf_act_sc     offset:0 atIndex:4];
                        [enc setBytes:&aa length:sizeof(aa) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(16u, 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        DfAttnArgsHost aa{pos0s[s], sm_scale};
                        [enc setComputePipelineState:pso_df_attn];
                        [enc setBuffer:df_q        offset:(NSUInteger)s * 16ULL * 4096ULL * 2 atIndex:0];
                        [enc setBuffer:kc_ptrs[s][li] offset:0 atIndex:1];
                        [enc setBuffer:vc_ptrs[s][li] offset:0 atIndex:2];
                        [enc setBuffer:df_attn_out offset:(NSUInteger)s * 16ULL * 4096ULL * 2 atIndex:3];
                        [enc setBytes:&aa length:sizeof(aa) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(32u, 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                barrier();
            }

            if (df_direct) {
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.o_proj, df_o, 0, M_tot, MG_HIDDEN, 4096u);
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_batch_h512 ? df_c16 : df_attn_out, 0, buf_act_sc, 0, dl.o_proj, 0, M_tot, MG_HIDDEN, 4096u, sk_d);
                barrier();
                encode_sk_reduce_bf16(enc, 0, df_o, 0, MG_HIDDEN, 4096u, sk_d, false, M_tot);
            } else {
                run_df_lin(df_attn_out, dl.o_proj, df_o, MG_HIDDEN, 4096u, sk_d);
            }
            barrier();
            if (df_batch_fuse) {
                uint32_t cf[2] = {M_tot, 1u};
                [enc setComputePipelineState:pso_df_conv_finish_norm_i8_h512_batch];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:df_o offset:0 atIndex:1];
                [enc setBuffer:df_dyn offset:0 atIndex:2];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:3];
                [enc setBuffer:dl.post_attn_ln.buf offset:dl.post_attn_ln.offset atIndex:4];
                [enc setBuffer:df_h offset:0 atIndex:5];
                [enc setBuffer:df_c16 offset:0 atIndex:6];
                [enc setBuffer:buf_act_sc offset:0 atIndex:7];
                [enc setBytes:cf length:sizeof(cf) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                barrier();
            } else {
            for (int s = 0; s < K; ++s) {
                [enc setComputePipelineState:pso_df_conv_finish];
                [enc setBuffer:df_x   offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:0];
                [enc setBuffer:df_o   offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:1];
                [enc setBuffer:df_dyn offset:(NSUInteger)s * 16ULL * 1664ULL * 2   atIndex:2];
                [enc setBuffer:dl.aconv_base.buf offset:dl.aconv_base.offset atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, 4u, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
            }
            barrier();

            {
                MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
                if (df_batch_w4a8) {
                    [enc setComputePipelineState:(df_batch_h512 ? pso_rms_norm_bf16_i8_h512 : pso_rms_norm_bf16_i8_g256)];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:dl.post_attn_ln.buf offset:dl.post_attn_ln.offset atIndex:1];
                    [enc setBuffer:df_h offset:0 atIndex:2];
                    [enc setBuffer:df_c16 offset:0 atIndex:3];
                    [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                } else {
                    [enc setComputePipelineState:pso_rms_norm];
                    [enc setBuffer:df_x offset:0 atIndex:0];
                    [enc setBuffer:dl.post_attn_ln.buf offset:dl.post_attn_ln.offset atIndex:1];
                    [enc setBuffer:df_h offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(df_batch_h512 ? 416 : 256, 1, 1)];
            }
            barrier();
            }

            if (df_direct) {
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.mconv_proj, df_dyn, 0, M_tot, 1664u, MG_HIDDEN);
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mconv_proj, 0, M_tot, 1664u, MG_HIDDEN, sk_d);
                barrier();
                encode_sk_reduce_bf16(enc, 0, df_dyn, 0, 1664u, MG_HIDDEN, sk_d, false, M_tot);
            } else {
                run_df_lin(df_h, dl.mconv_proj, df_dyn, 1664u, MG_HIDDEN, sk_d);
            }
            barrier();
            if (df_batch_w4a8) {
                [enc setComputePipelineState:(df_batch_h512 ? pso_df_conv_prep_i8_h512_batch : pso_df_conv_prep_i8_g256_batch)];
                [enc setBuffer:df_h offset:0 atIndex:0];
                [enc setBuffer:df_dyn offset:0 atIndex:1];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                [enc setBuffer:df_c16 offset:0 atIndex:3];
                [enc setBuffer:buf_act_sc offset:0 atIndex:4];
                [enc setBytes:&M_tot length:sizeof(M_tot) atIndex:5];
                if (df_batch_h512) {
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 8) + 7u) / 8u, M_tot, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else {
                for (int s = 0; s < K; ++s) {
                    [enc setComputePipelineState:pso_df_conv_prep];
                    [enc setBuffer:df_h   offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:0];
                    [enc setBuffer:df_dyn offset:(NSUInteger)s * 16ULL * 1664ULL * 2   atIndex:1];
                    [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:2];
                    [enc setBuffer:df_c16 offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, 4u, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
            }
            barrier();

            if (df_direct) {
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_gate, df_mgate, 0, M_tot, MG_INTERMEDIATE, MG_HIDDEN);
                encode_h512_pf(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_up,   df_mup,   0, M_tot, MG_INTERMEDIATE, MG_HIDDEN);
                barrier();
                uint32_t dr[2] = {MG_INTERMEDIATE, M_tot};
                [enc setComputePipelineState:pso_swiglu_bf16_i8_h512];
                [enc setBuffer:df_mgate offset:0 atIndex:0];
                [enc setBuffer:df_mup offset:0 atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:dr length:sizeof(dr) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_gate, 0,        M_tot, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp);
                encode_w4a8_sk_raw(enc, df_c16, 0, buf_act_sc, 0, dl.mlp_up,   kDfMlpSk, M_tot, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp);
                barrier();
                MgGemmArgs ma{M_tot, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp};
                [enc setComputePipelineState:(df_batch_h512 ? pso_sk_reduce_swiglu_i8_h512 : pso_sk_reduce_swiglu_i8_g256)];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:kDfMlpSk atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                if (df_batch_h512) {
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(((MG_INTERMEDIATE >> 8) + 7u) / 8u, M_tot, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            } else if (dl.mlp_gate.dtype == MGQ_I4_G128 || dl.mlp_gate.dtype == MGQ_I4_G256) {
                MgGemmArgs ma{M_pad, MG_INTERMEDIATE, MG_HIDDEN, sk_d};
                [enc setComputePipelineState:(dl.mlp_gate.dtype == MGQ_I4_G256 ? pso_i4_g256_nax_32x32_sk : pso_i4_nax_32x32_sk)];
                [enc setBuffer:df_c16 offset:0 atIndex:0];
                [enc setBuffer:dl.mlp_gate.buf offset:dl.mlp_gate.offset atIndex:1];
                [enc setBuffer:dl.mlp_gate.buf offset:dl.mlp_gate.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 31) / 32, M_pad / 32, sk_d) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setBuffer:dl.mlp_up.buf offset:dl.mlp_up.offset atIndex:1];
                [enc setBuffer:dl.mlp_up.buf offset:dl.mlp_up.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:kDfMlpSk atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 31) / 32, M_pad / 32, sk_d) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                barrier();

                uint32_t m4 = (M_pad * MG_INTERMEDIATE) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_swiglu];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:buf_sk_part offset:kDfMlpSk atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBytes:&ma length:sizeof(ma) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((m4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                encode_linear(enc, df_c16, 0, dl.mlp_gate, df_mgate, 0, M_tot, MG_INTERMEDIATE, MG_HIDDEN, false);
                encode_linear(enc, df_c16, 0, dl.mlp_up,   df_mup,   0, M_tot, MG_INTERMEDIATE, MG_HIDDEN, false);
                barrier();
                uint32_t count4 = (M_tot * MG_INTERMEDIATE) >> 2;
                [enc setComputePipelineState:pso_swiglu];
                [enc setBuffer:df_mgate offset:0 atIndex:0];
                [enc setBuffer:df_mup offset:0 atIndex:1];
                [enc setBuffer:df_mact offset:0 atIndex:2];
                [enc setBytes:&count4 length:sizeof(count4) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((count4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            if (df_direct) {
                encode_h512_pf(enc, df_mact, 0, buf_act_sc, 0, dl.mlp_down, df_o, 0, M_tot, MG_HIDDEN, MG_INTERMEDIATE);
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_mact, 0, buf_act_sc, 0, dl.mlp_down, 0, M_tot, MG_HIDDEN, MG_INTERMEDIATE, sk_dm);
                barrier();
                encode_sk_reduce_bf16(enc, 0, df_o, 0, MG_HIDDEN, MG_INTERMEDIATE, sk_dm, false, M_tot);
            } else {
                run_df_lin(df_mact, dl.mlp_down, df_o, MG_HIDDEN, MG_INTERMEDIATE, sk_dm);
            }
            barrier();
            if (df_batch_fuse) {
                const bool last_df = (li == 4);
                const WeightView& next_w = last_df ? df_norm : df_layers[li + 1].input_ln;
                uint32_t cf[2] = {M_tot, last_df ? 0u : 1u};
                [enc setComputePipelineState:pso_df_conv_finish_norm_i8_h512_batch];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:df_o offset:0 atIndex:1];
                [enc setBuffer:df_dyn offset:0 atIndex:2];
                [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:3];
                [enc setBuffer:next_w.buf offset:next_w.offset atIndex:4];
                [enc setBuffer:(last_df ? df_c16 : df_h) offset:0 atIndex:5];
                [enc setBuffer:(last_df ? df_h : df_c16) offset:0 atIndex:6];
                [enc setBuffer:buf_act_sc offset:0 atIndex:7];
                [enc setBytes:cf length:sizeof(cf) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                barrier();
            } else {
                for (int s = 0; s < K; ++s) {
                    [enc setComputePipelineState:pso_df_conv_finish];
                    [enc setBuffer:df_x   offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:0];
                    [enc setBuffer:df_o   offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:1];
                    [enc setBuffer:df_dyn offset:(NSUInteger)s * 16ULL * 1664ULL * 2   atIndex:2];
                    [enc setBuffer:dl.mconv_base.buf offset:dl.mconv_base.offset atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 63) / 64, 4u, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                }
                barrier();
            }
        }

        // 3. Final norm on all M_tot rows -> df_h (+ I8_H512/G256 quant when df_batch_w4a8!)
        if (!df_batch_fuse) {
            MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 0u};
            if (df_batch_w4a8) {
                [enc setComputePipelineState:(df_batch_h512 ? pso_rms_norm_i8_h512 : pso_rms_norm_i8_g256)];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:df_norm.buf offset:df_norm.offset atIndex:1];
                [enc setBuffer:df_h offset:0 atIndex:2];
                [enc setBuffer:buf_act_sc offset:0 atIndex:3];
                [enc setBytes:&na length:sizeof(na) atIndex:4];
            } else {
                [enc setComputePipelineState:pso_rms_norm];
                [enc setBuffer:df_x offset:0 atIndex:0];
                [enc setBuffer:df_norm.buf offset:df_norm.offset atIndex:1];
                [enc setBuffer:df_h offset:0 atIndex:2];
                [enc setBytes:&na length:sizeof(na) atIndex:3];
            }
            [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(df_batch_h512 ? 416 : 256, 1, 1)];
            barrier();
        }

        // 4. Batched lm_head_draft (Wave 20: BF16 -> -414 MB DRAM on C=32!) + df_sel_proj concurrently!
        const bool batch_lm_bf16 = df_direct || (df_batch_w4a8 && df_batch_h512);
        {
            if (df_direct) {
                encode_h512_pf(enc, df_h, 0, buf_act_sc, 0, lm_use, df_logits, 0, M_tot, MG_VOCAB, MG_HIDDEN, /*out_f32=*/false);
                encode_h512_pf(enc, df_h, 0, buf_act_sc, 0, df_sel_proj, df_sg_h, 0, M_tot, 256u, MG_HIDDEN);
            } else if (df_batch_w4a8) {
                encode_w4a8_sk_raw(enc, df_h, 0, buf_act_sc, 0, lm_use,      0, M_tot, MG_VOCAB, MG_HIDDEN, 1u, df_logits, batch_lm_bf16);
                encode_w4a8_sk_raw(enc, df_h, 0, buf_act_sc, 0, df_sel_proj, 0, M_tot, 256u,     MG_HIDDEN, 4u);
            } else {
                MgGemmArgs la{M_pad, MG_VOCAB, MG_HIDDEN, 1u};
                id<MTLComputePipelineState> lm_pso = pso_i8_nax_32x32_f32;
                if (lm_use.dtype == MGQ_I4_G128) lm_pso = pso_i4_nax_32x32_f32;
                else if (lm_use.dtype == MGQ_I4_G256) lm_pso = pso_i4_g256_nax_32x32_f32;
                else if (lm_use.dtype == MGQ_I8_G256) lm_pso = pso_i8_g256_nax_32x32_f32;
                [enc setComputePipelineState:lm_pso];
                [enc setBuffer:df_h offset:0 atIndex:0];
                [enc setBuffer:lm_use.buf offset:lm_use.offset atIndex:1];
                [enc setBuffer:lm_use.buf offset:lm_use.sb_offset atIndex:2];
                [enc setBuffer:df_logits offset:0 atIndex:3];
                [enc setBytes:&la length:sizeof(la) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((MG_VOCAB + 31) / 32, M_pad / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                encode_linear(enc, df_h, 0, df_sel_proj, df_sg_h, 0, M_tot, 256u, MG_HIDDEN, false);
            }
        }
        barrier();

        // 5. Wave 20: Single-Dispatch Batched Top-16 Pass 1 & Pass 2 + Tree Build across all K slots!
        constexpr NSUInteger kP1SlotF = 15ULL * 64ULL * 16ULL * sizeof(float);
        constexpr NSUInteger kP1SlotI = 15ULL * 64ULL * 16ULL * sizeof(uint32_t);
        constexpr NSUInteger kUSlotF  = 15ULL * 16ULL * sizeof(float);
        constexpr NSUInteger kUSlotI  = 15ULL * 16ULL * sizeof(uint32_t);
        if (df_batch_w4a8 && !df_direct) {
            encode_sk_reduce_bf16(enc, 0, df_sg_h, 0, 256u, MG_HIDDEN, 4u, false, M_tot);
        }
        if (batch_lm_bf16) {
            DfTopkArgsHost ta{MG_VOCAB, (uint32_t)(K * 15), 64u | (1u << 16)};
            [enc setComputePipelineState:pso_df_topk_p1_bf16];
            [enc setBuffer:df_logits offset:0 atIndex:0];
            [enc setBuffer:df_p1_v   offset:0 atIndex:1];
            [enc setBuffer:df_p1_i   offset:0 atIndex:2];
            [enc setBytes:&ta length:sizeof(ta) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64u, (uint32_t)(K * 15), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            for (int s = 0; s < K; ++s) {
                DfTopkArgsHost ta{MG_VOCAB, 15u, 64u};
                NSUInteger log_off = ((NSUInteger)s * 16ULL + 1ULL) * MG_VOCAB * sizeof(float);
                [enc setComputePipelineState:pso_df_topk_p1];
                [enc setBuffer:df_logits offset:log_off atIndex:0];
                [enc setBuffer:df_p1_v   offset:(NSUInteger)s * kP1SlotF atIndex:1];
                [enc setBuffer:df_p1_i   offset:(NSUInteger)s * kP1SlotI atIndex:2];
                [enc setBytes:&ta length:sizeof(ta) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64u, 15u, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        barrier();
        {
            DfTopkArgsHost ta{MG_VOCAB, (uint32_t)(K * 15), 64u};
            [enc setComputePipelineState:pso_df_topk_p2];
            [enc setBuffer:df_p1_v offset:0 atIndex:0];
            [enc setBuffer:df_p1_i offset:0 atIndex:1];
            [enc setBuffer:df_uv   offset:0 atIndex:2];
            [enc setBuffer:df_ui   offset:0 atIndex:3];
            [enc setBytes:&ta length:sizeof(ta) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((uint32_t)(K * 15), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier();
        static const uint32_t env_binvt = getenv("MG_BATCH_INVT") ? (uint32_t)std::clamp(atoi(getenv("MG_BATCH_INVT")), 0, 250) : 110u;
        const uint32_t batch_tree_arg = (env_binvt > 0u) ? (16u | 0x100u) : 16u;
        for (int s = 0; s < K; ++s) {
            DfWalkArgsHost wa{15u | (env_binvt << 8), MG_VOCAB, anchors[s], batch_tree_arg};
            NSUInteger sgh_off = ((NSUInteger)s * 16ULL + 1ULL) * 256ULL * 2ULL;
            [enc setComputePipelineState:pso_df_tree_build];
            [enc setBuffer:df_uv offset:(NSUInteger)s * kUSlotF atIndex:0];
            [enc setBuffer:df_ui offset:(NSUInteger)s * kUSlotI atIndex:1];
            [enc setBuffer:df_sg_h offset:sgh_off atIndex:2];
            [enc setBuffer:df_pred_cb.buf offset:df_pred_cb.offset atIndex:3];
            [enc setBuffer:df_succ_cb.buf offset:df_succ_cb.offset atIndex:4];
            [enc setBuffer:tree_outs[s] offset:0 atIndex:5];
            [enc setBytes:&wa length:sizeof(wa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    static std::string read_text(const std::string& p) {
        std::ifstream ifs(p);
        if (!ifs) throw std::runtime_error("Cannot open file: " + p);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    }

    id<MTLComputePipelineState> make_pso(const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) throw std::runtime_error(std::string("Missing Metal kernel: ") + name);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            throw std::runtime_error(std::string("PSO error for ") + name + ": " + err.localizedDescription.UTF8String);
        }
        return pso;
    }

    WeightView bind_tensor(const std::string& name) {
        if (is_mgq) {
            auto it = mgq_map.find(name);
            if (it == mgq_map.end()) throw std::runtime_error("Missing MGQ tensor: " + name);
            return it->second;
        }
        const auto& ti = store.get(name);
        WeightView w;
        w.buf = shard_bufs[ti.shard_idx];
        w.offset = (NSUInteger)ti.data_offset;
        w.dtype = MGQ_BF16;
        w.byte_len = ti.byte_length;
        return w;
    }

    // Launch raw Split-K Q4/I4/I8/Q8 NAX 16x64 into buf_sk_part + sk_off (caller handles barrier + reduce!)
    // When use_p16 == true and dtype is I4_G128 or I8_G128, writes 16-bit bfloat partials (2x less DRAM traffic!)
    void encode_q4_sk_raw(id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> x, NSUInteger x_off,
                          const WeightView& W,
                          NSUInteger sk_off,
                          uint32_t N, uint32_t K, uint32_t sk,
                          bool use_p16 = false)
    {
        MgGemmArgs args{16u, N, K, sk};
        id<MTLComputePipelineState> pso = pso_q4_nax_16x64_sk;
        if (W.dtype == MGQ_I4_G128)      pso = use_p16 ? pso_i4_nax_16x64_sk_p16 : pso_i4_nax_16x64_sk;
        else if (W.dtype == MGQ_I4_G256) pso = pso_i4_g256_nax_16x64_sk;
        else if (W.dtype == MGQ_I8_G128) pso = use_p16 ? pso_i8_nax_16x64_sk_p16 : pso_i8_nax_16x64_sk;
        else if (W.dtype == MGQ_I8_G256) pso = pso_i8_g256_nax_16x64_sk;
        else if (W.dtype == MGQ_Q8_G64)  pso = pso_q8_nax_16x64_sk;
        [enc setComputePipelineState:pso];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:W.buf offset:W.offset atIndex:1];
        [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
        [enc setBuffer:buf_sk_part offset:sk_off atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, sk)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    void encode_w4a8_sk_raw(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> x_i8, NSUInteger x_off,
                            id<MTLBuffer> x_sc, NSUInteger sc_off,
                            const WeightView& W,
                            NSUInteger sk_off,
                            uint32_t M, uint32_t N, uint32_t K, uint32_t sk,
                            id<MTLBuffer> dst_buf = nil,
                            bool out_bf16 = false)
    {
        MgGemmArgs args{M, N, K, sk};
        const bool is64 = (M >= 64u && (M % 64u == 0u) && N >= 1024u);
        const bool is32 = (!is64 && M >= 32u && (M % 32u == 0u) && N >= 1024u);
        const bool use_16x32 = (!is64 && !is32 && N < 16384u);
        id<MTLComputePipelineState> pso = nil;
        uint32_t bm = 16u, bn = 64u, tpg = 128u;
        if (W.dtype == MGQ_I4_H512 || W.dtype == MGQ_I8_H512) {
            bool is8 = (W.dtype == MGQ_I8_H512);
            if (is64) {
                if (out_bf16 && sk == 1u) {
                    pso = is8 ? pso_w8a8_h512_pf_64x64_sg2 : pso_w4a8_h512_pf_64x64_sg2;
                } else {
                    pso = is8 ? pso_w8a8_h512_nax_64x64_sk : pso_w4a8_h512_nax_64x64_sk;
                }
                bm = 64u; bn = 64u; tpg = 64u;
            } else if (is32 && N < 16384u) {
                pso = is8 ? pso_w8a8_h512_nax_32x32_sk : pso_w4a8_h512_nax_32x32_sk;
                bm = 32u; bn = 32u; tpg = 64u;
            } else if (is32) {
                if (out_bf16 && sk == 1u) {
                    pso = is8 ? pso_w8a8_h512_nax_32x64_bf16 : pso_w4a8_h512_nax_32x64_bf16;
                } else {
                    pso = is8 ? pso_w8a8_h512_nax_32x64_sk : pso_w4a8_h512_nax_32x64_sk;
                }
                bm = 32u; bn = 64u; tpg = 64u;
            } else if (use_16x32) {
                pso = is8 ? pso_w8a8_h512_nax_16x32_sk : pso_w4a8_h512_nax_16x32_sk;
                bm = 16u; bn = 32u; tpg = 64u;
            } else {
                if (out_bf16 && sk == 1u) {
                    pso = is8 ? pso_w8a8_h512_nax_16x64_sg2_bf16 : pso_w4a8_h512_nax_16x64_sg2_bf16;
                } else {
                    pso = is8 ? pso_w8a8_h512_nax_16x64_sg2_sk : pso_w4a8_h512_nax_16x64_sg2_sk;
                }
                bm = 16u; bn = 64u; tpg = 64u;
            }
        } else if (is64 && (W.dtype == MGQ_I4_G256 || W.dtype == MGQ_I8_G256)) {
            pso = (W.dtype == MGQ_I8_G256) ? pso_w8a8_g256_nax_64x64_sk : pso_w4a8_g256_nax_64x64_sk;
            bm = 64u; bn = 64u; tpg = 256u;
        } else if (use_16x32) {
            if (W.dtype == MGQ_I4_G256)      pso = pso_w4a8_g256_nax_16x32_sk;
            else if (W.dtype == MGQ_I8_G256) pso = pso_w8a8_g256_nax_16x32_sk;
            else if (W.dtype == MGQ_I8_G128) pso = pso_w8a8_nax_16x32_sk;
            else                             pso = pso_w4a8_nax_16x32_sk;
            bm = 16u; bn = 32u; tpg = 64u;
        } else if (!is32 && !is64 && (W.dtype == MGQ_I4_G256 || W.dtype == MGQ_I8_G256)) {
            pso = (W.dtype == MGQ_I8_G256) ? pso_w8a8_g256_nax_16x64_sg2_sk : pso_w4a8_g256_nax_16x64_sg2_sk;
            bm = 16u; bn = 64u; tpg = 64u;
        } else {
            if (W.dtype == MGQ_I4_G256)      pso = (is32 || is64) ? pso_w4a8_g256_nax_32x64_sk : pso_w4a8_g256_nax_16x64_sk;
            else if (W.dtype == MGQ_I8_G256) pso = (is32 || is64) ? pso_w8a8_g256_nax_32x64_sk : pso_w8a8_g256_nax_16x64_sk;
            else if (W.dtype == MGQ_I8_G128) pso = (is32 || is64) ? pso_w8a8_nax_32x64_sk : pso_w8a8_nax_16x64_sk;
            else                             pso = (is32 || is64) ? pso_w4a8_nax_32x64_sk : pso_w4a8_nax_16x64_sk;
            bm = (is32 || is64) ? 32u : 16u; bn = 64u; tpg = 128u;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:x_i8 offset:x_off atIndex:0];
        [enc setBuffer:x_sc offset:sc_off atIndex:1];
        [enc setBuffer:W.buf offset:W.offset atIndex:2];
        [enc setBuffer:W.buf offset:W.sb_offset atIndex:3];
        [enc setBuffer:(dst_buf ? dst_buf : buf_sk_part) offset:sk_off atIndex:4];
        [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + bn - 1u) / bn, (M + bm - 1u) / bm, sk)
            threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
    }

    void encode_sk_reduce_bf16(id<MTLComputeCommandEncoder> enc,
                               NSUInteger sk_off,
                               id<MTLBuffer> y, NSUInteger y_off,
                               uint32_t N, uint32_t K, uint32_t sk,
                               bool use_p16 = false, uint32_t M = 16u)
    {
        MgGemmArgs args{M, N, K, sk};
        uint32_t total4 = (M * N) >> 2;
        [enc setComputePipelineState:(use_p16 ? pso_sk_reduce_bf16_p16 : pso_sk_reduce_bf16)];
        [enc setBuffer:buf_sk_part offset:sk_off atIndex:0];
        [enc setBuffer:y offset:y_off atIndex:1];
        [enc setBytes:&args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_linear(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x, NSUInteger x_off,
                       const WeightView& W,
                       id<MTLBuffer> y, NSUInteger y_off,
                       uint32_t M, uint32_t N, uint32_t K,
                       bool allow_sk = true)
    {
        if (W.dtype == MGQ_I4_G128 || W.dtype == MGQ_I4_G256) {
            bool g256 = (W.dtype == MGQ_I4_G256);
            if (M == 1) {
                MgGemmArgs args{1, N, K, 1};
                [enc setComputePipelineState:(g256 ? pso_i4_g256_gemv : pso_i4_gemv)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M <= 16) {
                uint32_t sk = allow_sk ? ((K >= 16384) ? (g256 ? 8u : 16u) : ((N <= 6656) ? 4u : 8u)) : 1u;
                MgGemmArgs args{16u, N, K, sk};
                [enc setComputePipelineState:(g256 ? pso_i4_g256_nax_16x64_sk : pso_i4_nax_16x64_sk)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t total4 = (16u * N) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:y offset:y_off atIndex:1];
                [enc setBytes:&args length:sizeof(args) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t M_pad = ((M + 31) / 32) * 32;
                MgGemmArgs args{M_pad, N, K, 1};
                [enc setComputePipelineState:(g256 ? pso_i4_g256_nax_64x64 : pso_i4_nax_64x64)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, M_pad / 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            return;
        }
        if (W.dtype == MGQ_I8_G128 || W.dtype == MGQ_I8_G256) {
            bool g256 = (W.dtype == MGQ_I8_G256);
            if (M == 1) {
                MgGemmArgs args{1, N, K, 1};
                [enc setComputePipelineState:(g256 ? pso_i8_g256_gemv : pso_i8_gemv)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (M <= 16) {
                uint32_t sk = allow_sk ? ((N <= 2048) ? 8u : 4u) : 1u;
                MgGemmArgs args{16u, N, K, sk};
                [enc setComputePipelineState:(g256 ? pso_i8_g256_nax_16x64_sk : pso_i8_nax_16x64_sk)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t total4 = (16u * N) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:y offset:y_off atIndex:1];
                [enc setBytes:&args length:sizeof(args) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t M_pad = ((M + 31) / 32) * 32;
                MgGemmArgs args{M_pad, N, K, 1};
                [enc setComputePipelineState:(g256 ? pso_i8_g256_nax_64x64 : pso_i8_nax_64x64)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, M_pad / 32, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            return;
        }
        if (W.dtype == MGQ_Q4_G64) {
            if (M == 1) {
                MgGemmArgs args{1, N, K, 1};
                [enc setComputePipelineState:pso_q4_gemv];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (allow_sk && M <= 16 && K >= 4096) {
                uint32_t sk = (N <= 6656) ? 8u : 4u;
                MgGemmArgs args{16u, N, K, sk};
                [enc setComputePipelineState:pso_q4_nax_16x64_sk];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t total4 = (16u * N) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:y offset:y_off atIndex:1];
                [enc setBytes:&args length:sizeof(args) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                bool use64 = (M >= 64);
                uint32_t bm = use64 ? 64 : 16;
                uint32_t M_pad = ((M + bm - 1) / bm) * bm;
                MgGemmArgs args{M_pad, N, K, 1};
                [enc setComputePipelineState:(use64 ? pso_q4_nax_64x64 : pso_q4_nax_16x64)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, M_pad / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        if (W.dtype == MGQ_Q8_G64) {
            if (M == 1) {
                MgGemmArgs args{1, N, K, 1};
                [enc setComputePipelineState:pso_q8_gemv];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (allow_sk && M <= 16 && K >= 4096) {
                uint32_t sk = 8u;
                MgGemmArgs args{16u, N, K, sk};
                [enc setComputePipelineState:pso_q8_nax_16x64_sk];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:buf_sk_part offset:0 atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, sk)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t total4 = (16u * N) >> 2;
                [enc setComputePipelineState:pso_sk_reduce_bf16];
                [enc setBuffer:buf_sk_part offset:0 atIndex:0];
                [enc setBuffer:y offset:y_off atIndex:1];
                [enc setBytes:&args length:sizeof(args) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                bool use64 = (M >= 64);
                uint32_t bm = use64 ? 64 : 16;
                uint32_t M_pad = ((M + bm - 1) / bm) * bm;
                MgGemmArgs args{M_pad, N, K, 1};
                [enc setComputePipelineState:(use64 ? pso_q8_nax_64x64 : pso_q8_nax_16x64)];
                [enc setBuffer:x offset:x_off atIndex:0];
                [enc setBuffer:W.buf offset:W.offset atIndex:1];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:2];
                [enc setBuffer:y offset:y_off atIndex:3];
                [enc setBytes:&args length:sizeof(args) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, M_pad / bm, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        // BF16 path
        if (M == 1) {
            MgGemmArgs args{1, N, K, 1};
            [enc setComputePipelineState:pso_gemv];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:W.buf offset:W.offset atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            bool use64 = (M >= 64);
            uint32_t bm = use64 ? 64 : 16;
            uint32_t M_pad = ((M + bm - 1) / bm) * bm;
            MgGemmArgs args{M_pad, N, K, 1};
            [enc setComputePipelineState:(use64 ? pso_nax_64x64 : pso_nax_16x64)];
            [enc setBuffer:x offset:x_off atIndex:0];
            [enc setBuffer:W.buf offset:W.offset atIndex:1];
            [enc setBuffer:y offset:y_off atIndex:2];
            [enc setBytes:&args length:sizeof(args) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, M_pad / bm, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
};

GlimmerEngine::GlimmerEngine() : impl_(new Impl()) {}
GlimmerEngine::~GlimmerEngine() { delete impl_; }

bool GlimmerEngine::init(const std::string& model_dir,
                         const std::string& shader_dir,
                         uint32_t max_ctx)
{
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        impl_->max_ctx = max_ctx;
        impl_->dev = MTLCreateSystemDefaultDevice();
        if (!impl_->dev) {
            fprintf(stderr, "[glimmer] No Metal device found\n");
            return false;
        }
        impl_->queue = [impl_->dev newCommandQueue];
        impl_->pipe_event = [impl_->dev newEvent];
        printf("[glimmer] Device: %s | Working set: %.1f GiB | Metal 4: %d\n",
               impl_->dev.name.UTF8String,
               (double)impl_->dev.recommendedMaxWorkingSetSize / (1024.0*1024.0*1024.0),
               [impl_->dev supportsFamily:MTLGPUFamilyMetal4]);

        // 1. Concatenate & compile Metal 4.0 shaders at runtime (0.3s, zero offline toolchain needed)
        std::string common = Impl::read_text(shader_dir + "/mg_common.h");
        auto strip_inc = [](std::string s) {
            size_t pos = s.find("#include \"mg_common.h\"");
            if (pos != std::string::npos) s.replace(pos, 22, "// inlined mg_common.h");
            return s;
        };
        std::string full_src = common + "\n"
            + strip_inc(Impl::read_text(shader_dir + "/mg_ops.metal")) + "\n"
            + strip_inc(Impl::read_text(shader_dir + "/mg_gemm_nax.metal")) + "\n"
            + strip_inc(Impl::read_text(shader_dir + "/mg_quant_nax.metal")) + "\n"
            + strip_inc(Impl::read_text(shader_dir + "/mg_dflash2.metal")) + "\n"
            + strip_inc(Impl::read_text(shader_dir + "/mg_attn.metal")) + "\n";

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        impl_->lib = [impl_->dev newLibraryWithSource:[NSString stringWithUTF8String:full_src.c_str()]
                                              options:opts
                                                error:&err];
        if (!impl_->lib) {
            fprintf(stderr, "[glimmer] Metal 4.0 shader compile failed:\n%s\n",
                    err.localizedDescription.UTF8String);
            return false;
        }

        impl_->pso_embed_norm     = impl_->make_pso("mg_embed_rms_norm");
        impl_->pso_rms_norm       = impl_->make_pso("mg_rms_norm_gemma");
        impl_->pso_rms_norm_i8    = impl_->make_pso("mg_rms_norm_gemma_i8");
        impl_->pso_rms_norm_i8_g256 = impl_->make_pso("mg_rms_norm_gemma_i8_g256");
        impl_->pso_rms_norm_i8_h512 = impl_->make_pso("mg_rms_norm_gemma_i8_h512");
        impl_->pso_rms_norm_bf16_i8 = impl_->make_pso("mg_rms_norm_bf16_i8");
        impl_->pso_rms_norm_bf16_i8_g256 = impl_->make_pso("mg_rms_norm_bf16_i8_g256");
        impl_->pso_rms_norm_bf16_i8_h512 = impl_->make_pso("mg_rms_norm_bf16_i8_h512");
        impl_->pso_touch_slab     = impl_->make_pso("mg_touch_slab");
        impl_->pso_post_add_pre   = impl_->make_pso("mg_post_norm_add_pre_norm");
        impl_->pso_post_add_pre_i8 = impl_->make_pso("mg_post_norm_add_pre_norm_i8");
        impl_->pso_post_add_pre_i8_g256 = impl_->make_pso("mg_post_norm_add_pre_norm_i8_g256");
        impl_->pso_post_add_pre_i8_h512 = impl_->make_pso("mg_post_norm_add_pre_norm_i8_h512");
        impl_->pso_post_add_pre_i8_h512_tap = impl_->make_pso("mg_post_norm_add_pre_norm_i8_h512_tap");
        impl_->pso_sk_post_add_pre_i8_g256 = impl_->make_pso("mg_sk_reduce_post_add_pre_i8_g256");
        impl_->pso_sk_post_add_pre_i8_h512 = impl_->make_pso("mg_sk_reduce_post_add_pre_i8_h512");
        impl_->pso_sk_post_add_pre_i8_h512_tap = impl_->make_pso("mg_sk_reduce_post_add_pre_i8_h512_tap");
        impl_->pso_quant_i8_g256_row = impl_->make_pso("mg_quant_i8_g256_row");
        impl_->pso_quant_i8_g128_row = impl_->make_pso("mg_quant_i8_g128_row");
        impl_->pso_quant_i8_h512_row = impl_->make_pso("mg_quant_i8_h512_row");
        impl_->pso_quant_bf16_i8_g256 = impl_->make_pso("mg_quant_bf16_i8_g256");
        impl_->pso_quant_bf16_i8_h512 = impl_->make_pso("mg_quant_bf16_i8_h512");
        impl_->pso_swiglu_bf16_i8_g256 = impl_->make_pso("mg_swiglu_bf16_i8_g256");
        impl_->pso_swiglu_bf16_i8_h512 = impl_->make_pso("mg_swiglu_bf16_i8_h512");
        impl_->pso_w4a8_h512_gemv = impl_->make_pso("mg_w4a8_h512_gemv");
        impl_->pso_w4a8_h512_gemv_swiglu = impl_->make_pso("mg_w4a8_h512_gemv_swiglu");
        impl_->pso_w8a8_h512_gemv_swiglu = impl_->make_pso("mg_w8a8_h512_gemv_swiglu");
        impl_->pso_w8a8_h512_gemv = impl_->make_pso("mg_w8a8_h512_gemv");
        impl_->pso_w8a8_h512_lm_head = impl_->make_pso("mg_w8a8_h512_lm_head");
        impl_->pso_w8a8_h512_lm_head_argmax_p1 = impl_->make_pso("mg_w8a8_h512_lm_head_argmax_p1");
        impl_->pso_w4a8_g256_gemv = impl_->make_pso("mg_w4a8_g256_gemv");
        impl_->pso_w4a8_g256_gemv_swiglu = impl_->make_pso("mg_w4a8_g256_gemv_swiglu");
        impl_->pso_w8a8_g256_gemv = impl_->make_pso("mg_w8a8_g256_gemv");
        impl_->pso_w8a8_g256_lm_head = impl_->make_pso("mg_w8a8_g256_lm_head");
        impl_->pso_w4a8_g128_gemv = impl_->make_pso("mg_w4a8_g128_gemv");
        impl_->pso_w4a8_g128_gemv_swiglu = impl_->make_pso("mg_w4a8_g128_gemv_swiglu");
        impl_->pso_w8a8_g128_gemv = impl_->make_pso("mg_w8a8_g128_gemv");
        impl_->pso_w8a8_g128_lm_head = impl_->make_pso("mg_w8a8_g128_lm_head");
        impl_->pso_qk_rope_kv     = impl_->make_pso("mg_qk_norm_rope_kv");
        impl_->pso_qk_rope_kv_i8  = impl_->make_pso("mg_qk_norm_rope_kv_i8");
        impl_->pso_sk_qk_rope_kv    = impl_->make_pso("mg_sk_reduce_qk_rope_kv");
        impl_->pso_sk_qk_rope_kv_i8 = impl_->make_pso("mg_sk_reduce_qk_rope_kv_i8");
        impl_->pso_sigmoid_mul    = impl_->make_pso("mg_sigmoid_mul");
        impl_->pso_swiglu         = impl_->make_pso("mg_swiglu");
        impl_->pso_softcap_argmax = impl_->make_pso("mg_softcap_argmax");
        impl_->pso_gemv           = impl_->make_pso("mg_bf16_gemv");
        impl_->pso_gemv_swiglu    = impl_->make_pso("mg_bf16_gemv_swiglu");
        impl_->pso_lm_head_gemv   = impl_->make_pso("mg_bf16_lm_head_gemv");
        impl_->pso_nax_16x64      = impl_->make_pso("mg_nax_gemm_bf16_16x64");
        impl_->pso_nax_64x64      = impl_->make_pso("mg_nax_gemm_bf16_64x64");
        impl_->pso_q4_gemv        = impl_->make_pso("mg_q4_g64_gemv");
        impl_->pso_q4_gemv_swiglu = impl_->make_pso("mg_q4_g64_gemv_swiglu");
        impl_->pso_q8_gemv        = impl_->make_pso("mg_q8_g64_gemv");
        impl_->pso_q8_lm_head     = impl_->make_pso("mg_q8_g64_lm_head");
        impl_->pso_q4_nax_16x64   = impl_->make_pso("mg_q4_g64_nax_16x64");
        impl_->pso_q4_nax_64x64   = impl_->make_pso("mg_q4_g64_nax_64x64");
        impl_->pso_q8_nax_16x64   = impl_->make_pso("mg_q8_g64_nax_16x64");
        impl_->pso_q8_nax_64x64   = impl_->make_pso("mg_q8_g64_nax_64x64");
        impl_->pso_q8_nax_16x64_f32 = impl_->make_pso("mg_q8_g64_nax_16x64_f32");
        impl_->pso_q4_nax_16x64_sk  = impl_->make_pso("mg_q4_g64_nax_16x64_sk");
        impl_->pso_q8_nax_16x64_sk  = impl_->make_pso("mg_q8_g64_nax_16x64_sk");
        impl_->pso_sk_reduce_bf16   = impl_->make_pso("mg_splitk_reduce_bf16");
        impl_->pso_sk_reduce_bf16_p16 = impl_->make_pso("mg_splitk_reduce_bf16_p16");
        impl_->pso_sk_reduce_f32    = impl_->make_pso("mg_splitk_reduce_f32");
        impl_->pso_sk_reduce_swiglu = impl_->make_pso("mg_splitk_reduce_swiglu");
        impl_->pso_sk_reduce_swiglu_i8 = impl_->make_pso("mg_splitk_reduce_swiglu_i8");
        impl_->pso_sk_reduce_swiglu_i8_g256 = impl_->make_pso("mg_splitk_reduce_swiglu_i8_g256");
        impl_->pso_sk_reduce_swiglu_i8_h512 = impl_->make_pso("mg_splitk_reduce_swiglu_i8_h512");
        impl_->pso_sk_reduce_swiglu_p16 = impl_->make_pso("mg_splitk_reduce_swiglu_p16");
        impl_->pso_sk_reduce_argmax = impl_->make_pso("mg_splitk_reduce_argmax");
        impl_->pso_sk_topk64_p1     = impl_->make_pso("mg_sk_reduce_topk64_p1");
        impl_->pso_sk_topk64_p2     = impl_->make_pso("mg_sk_reduce_topk64_p2");
        impl_->pso_i4_gemv          = impl_->make_pso("mg_i4_g128_gemv");
        impl_->pso_i4_gemv_swiglu   = impl_->make_pso("mg_i4_g128_gemv_swiglu");
        impl_->pso_i4_nax_16x64_sk  = impl_->make_pso("mg_i4_g128_hw_nax_16x64_sk");
        impl_->pso_w4a8_nax_16x64_sk = impl_->make_pso("mg_w4a8_g128_hw_nax_16x64_sk");
        impl_->pso_w4a8_nax_16x32_sk = impl_->make_pso("mg_w4a8_g128_hw_nax_16x32_sk");
        impl_->pso_w4a8_nax_32x64_sk = impl_->make_pso("mg_w4a8_g128_hw_nax_32x64_sk");
        impl_->pso_i4_nax_16x32_sk  = impl_->make_pso("mg_i4_g128_hw_nax_16x32_sk");
        impl_->pso_i4_nax_32x32_sk  = impl_->make_pso("mg_i4_g128_hw_nax_32x32_sk");
        impl_->pso_i4_nax_16x64_sk_p16 = impl_->make_pso("mg_i4_g128_hw_nax_16x64_sk_p16");
        impl_->pso_i4_nax_64x64     = impl_->make_pso("mg_i4_g128_hw_nax_64x64");
        impl_->pso_i4_nax_32x32_f32 = impl_->make_pso("mg_i4_g128_hw_nax_32x32_f32");
        impl_->pso_i8_gemv          = impl_->make_pso("mg_i8_g128_gemv");
        impl_->pso_i8_lm_head       = impl_->make_pso("mg_i8_g128_lm_head");
        impl_->pso_w8a8_nax_16x64_sk = impl_->make_pso("mg_w8a8_g128_hw_nax_16x64_sk");
        impl_->pso_w8a8_nax_16x32_sk = impl_->make_pso("mg_w8a8_g128_hw_nax_16x32_sk");
        impl_->pso_w8a8_nax_32x64_sk = impl_->make_pso("mg_w8a8_g128_hw_nax_32x64_sk");
        impl_->pso_i8_nax_16x64_sk  = impl_->make_pso("mg_i8_g128_hw_nax_16x64_sk");
        impl_->pso_i8_nax_16x64_sk_p16 = impl_->make_pso("mg_i8_g128_hw_nax_16x64_sk_p16");
        impl_->pso_i8_nax_64x64     = impl_->make_pso("mg_i8_g128_hw_nax_64x64");
        impl_->pso_i8_nax_32x32_f32 = impl_->make_pso("mg_i8_g128_hw_nax_32x32_f32");
        impl_->pso_i4_g256_gemv     = impl_->make_pso("mg_i4_g256_gemv");
        impl_->pso_i4_g256_gemv_swiglu = impl_->make_pso("mg_i4_g256_gemv_swiglu");
        impl_->pso_i8_g256_gemv     = impl_->make_pso("mg_i8_g256_gemv");
        impl_->pso_i8_g256_lm_head  = impl_->make_pso("mg_i8_g256_lm_head");
        impl_->pso_w4a8_g256_nax_16x64_sk = impl_->make_pso("mg_w4a8_g256_hw_nax_16x64_sk");
        impl_->pso_w4a8_g256_nax_16x64_sg2_sk = impl_->make_pso("mg_w4a8_g256_hw_nax_16x64_sg2_sk");
        impl_->pso_w4a8_g256_nax_16x32_sk = impl_->make_pso("mg_w4a8_g256_hw_nax_16x32_sk");
        impl_->pso_w4a8_g256_nax_32x64_sk = impl_->make_pso("mg_w4a8_g256_hw_nax_32x64_sk");
        impl_->pso_w4a8_g256_nax_64x64_sk = impl_->make_pso("mg_w4a8_g256_hw_nax_64x64_sk");
        impl_->pso_w4a8_g256_pf_64x64_sg8 = impl_->make_pso("mg_w4a8_g256_hw_nax_64x64_sg8_bf16");
        impl_->pso_w8a8_g256_nax_16x64_sk = impl_->make_pso("mg_w8a8_g256_hw_nax_16x64_sk");
        impl_->pso_w8a8_g256_nax_16x64_sg2_sk = impl_->make_pso("mg_w8a8_g256_hw_nax_16x64_sg2_sk");
        impl_->pso_w8a8_g256_nax_16x32_sk = impl_->make_pso("mg_w8a8_g256_hw_nax_16x32_sk");
        impl_->pso_w8a8_g256_nax_32x64_sk = impl_->make_pso("mg_w8a8_g256_hw_nax_32x64_sk");
        impl_->pso_w8a8_g256_nax_64x64_sk = impl_->make_pso("mg_w8a8_g256_hw_nax_64x64_sk");
        impl_->pso_w8a8_g256_pf_64x64_sg8 = impl_->make_pso("mg_w8a8_g256_hw_nax_64x64_sg8_bf16");
        impl_->pso_i4_g256_nax_16x64_sk = impl_->make_pso("mg_i4_g256_hw_nax_16x64_sk");
        impl_->pso_i4_g256_nax_32x32_sk = impl_->make_pso("mg_i4_g256_hw_nax_32x32_sk");
        impl_->pso_i4_g256_nax_64x64    = impl_->make_pso("mg_i4_g256_hw_nax_64x64");
        impl_->pso_i4_g256_nax_32x32_f32 = impl_->make_pso("mg_i4_g256_hw_nax_32x32_f32");
        impl_->pso_i8_g256_nax_16x64_sk = impl_->make_pso("mg_i8_g256_hw_nax_16x64_sk");
        impl_->pso_i8_g256_nax_64x64    = impl_->make_pso("mg_i8_g256_hw_nax_64x64");
        impl_->pso_i8_g256_nax_32x32_f32 = impl_->make_pso("mg_i8_g256_hw_nax_32x32_f32");
        impl_->pso_w4a8_h512_nax_16x32_sk = impl_->make_pso("mg_w4a8_h512_nax_16x32_sk");
        impl_->pso_w8a8_h512_nax_16x32_sk = impl_->make_pso("mg_w8a8_h512_nax_16x32_sk");
        impl_->pso_w4a8_h512_nax_16x64_sg2_sk = impl_->make_pso("mg_w4a8_h512_nax_16x64_sg2_sk");
        impl_->pso_w8a8_h512_nax_16x64_sg2_sk = impl_->make_pso("mg_w8a8_h512_nax_16x64_sg2_sk");
        impl_->pso_w4a8_h512_nax_16x64_sg2_bf16 = impl_->make_pso("mg_w4a8_h512_nax_16x64_sg2_bf16");
        impl_->pso_w8a8_h512_nax_16x64_sg2_bf16 = impl_->make_pso("mg_w8a8_h512_nax_16x64_sg2_bf16");
        impl_->pso_w4a8_h512_nax_32x32_sk = impl_->make_pso("mg_w4a8_h512_nax_32x32_sk");
        impl_->pso_w8a8_h512_nax_32x32_sk = impl_->make_pso("mg_w8a8_h512_nax_32x32_sk");
        impl_->pso_w4a8_h512_nax_32x64_sk = impl_->make_pso("mg_w4a8_h512_nax_32x64_sk");
        impl_->pso_w8a8_h512_nax_32x64_sk = impl_->make_pso("mg_w8a8_h512_nax_32x64_sk");
        impl_->pso_w4a8_h512_nax_32x64_bf16 = impl_->make_pso("mg_w4a8_h512_nax_32x64_bf16");
        impl_->pso_w8a8_h512_nax_32x64_bf16 = impl_->make_pso("mg_w8a8_h512_nax_32x64_bf16");
        impl_->pso_w4a8_h512_nax_64x64_sk = impl_->make_pso("mg_w4a8_h512_nax_64x64_sk");
        impl_->pso_w8a8_h512_nax_64x64_sk = impl_->make_pso("mg_w8a8_h512_nax_64x64_sk");
        impl_->pso_w4a8_h512_pf_64x64_sg2 = impl_->make_pso("mg_w4a8_h512_pf_64x64_sg2_bf16");
        impl_->pso_w8a8_h512_pf_64x64_sg2 = impl_->make_pso("mg_w8a8_h512_pf_64x64_sg2_bf16");
        impl_->pso_w4a8_h512_pf_128x64_sg4 = impl_->make_pso("mg_w4a8_h512_pf_128x64_sg4_bf16");
        impl_->pso_w8a8_h512_pf_128x64_sg4 = impl_->make_pso("mg_w8a8_h512_pf_128x64_sg4_bf16");
        impl_->pso_w4a8_h512_pf_128x64_sg4_r = impl_->make_pso("mg_w4a8_h512_pf_128x64_sg4_r_bf16");
        impl_->pso_w8a8_h512_pf_128x64_sg4_r = impl_->make_pso("mg_w8a8_h512_pf_128x64_sg4_r_bf16");
        impl_->pso_w4a8_h512_pf_64x128_sg4 = impl_->make_pso("mg_w4a8_h512_pf_64x128_sg4_bf16");
        impl_->pso_w8a8_h512_pf_64x128_sg4 = impl_->make_pso("mg_w8a8_h512_pf_64x128_sg4_bf16");
        impl_->pso_w4a8_h512_pf_64x64_sg2_f32 = impl_->make_pso("mg_w4a8_h512_pf_64x64_sg2_f32");
        impl_->pso_w8a8_h512_pf_64x64_sg2_f32 = impl_->make_pso("mg_w8a8_h512_pf_64x64_sg2_f32");
        impl_->pso_w4a8_h512_pf_128x64_sg4_f32 = impl_->make_pso("mg_w4a8_h512_pf_128x64_sg4_f32");
        impl_->pso_w8a8_h512_pf_128x64_sg4_f32 = impl_->make_pso("mg_w8a8_h512_pf_128x64_sg4_f32");
        impl_->pso_sk_swiglu_rht512_p1 = impl_->make_pso("mg_sk_swiglu_rht512_p1");
        impl_->pso_rht512_quant_i8_p2 = impl_->make_pso("mg_rht512_quant_i8_p2");
        impl_->pso_quant_w8_to_w4_h512 = impl_->make_pso("mg_quant_w8_to_w4_h512");
        impl_->pso_w8a8_h512_lm_argmax_128x64_sg4 = impl_->make_pso("mg_w8a8_h512_lm_argmax_128x64_sg4");
        impl_->pso_w8a8_h512_lm_argmax_64x64_sg2  = impl_->make_pso("mg_w8a8_h512_lm_argmax_64x64_sg2");
        impl_->pso_w8a8_h512_lm_argmax_32x64_sg2  = impl_->make_pso("mg_w8a8_h512_lm_argmax_32x64_sg2");
        impl_->pso_w8a8_h512_lm_argmax_16x64_sg2  = impl_->make_pso("mg_w8a8_h512_lm_argmax_16x64_sg2");
        impl_->pso_argmax_tiles_p2                = impl_->make_pso("mg_argmax_tiles_p2");
        impl_->pso_df_tap         = impl_->make_pso("mg_df_tap");
        impl_->pso_df_block_embed = impl_->make_pso("mg_df_block_embed");
        impl_->pso_df_qk_rope_kv  = impl_->make_pso("mg_df_qk_norm_rope_kv");
        impl_->pso_df_conv_prep   = impl_->make_pso("mg_df_conv_prep");
        impl_->pso_df_conv_prep_i8 = impl_->make_pso("mg_df_conv_prep_i8");
        impl_->pso_df_conv_prep_i8_g256 = impl_->make_pso("mg_df_conv_prep_i8_g256");
        impl_->pso_df_conv_prep_i8_g256_batch = impl_->make_pso("mg_df_conv_prep_i8_g256_batch");
        impl_->pso_df_conv_prep_i8_h512_batch = impl_->make_pso("mg_df_conv_prep_i8_h512_batch");
        impl_->pso_df_conv_finish = impl_->make_pso("mg_df_conv_finish_add");
        impl_->pso_sk_df_qk_rope_kv = impl_->make_pso("mg_sk_reduce_df_qk_norm_rope_kv");
        impl_->pso_sk_df_conv_finish = impl_->make_pso("mg_sk_reduce_df_conv_finish_add");
        impl_->pso_sk_df_fc_norm_i8_h512 = impl_->make_pso("mg_sk_reduce_df_fc_norm_i8_h512");
        impl_->pso_sk_df_conv_prep_i8_h512 = impl_->make_pso("mg_sk_df_conv_prep_i8_h512");
        impl_->pso_sk_df_conv_finish_norm_i8_h512 = impl_->make_pso("mg_sk_df_conv_finish_norm_i8_h512");
        impl_->pso_df_conv_finish_norm_i8_h512_batch = impl_->make_pso("mg_df_conv_finish_norm_i8_h512_batch");
        impl_->pso_df_attn        = impl_->make_pso("mg_df_attn");
        impl_->pso_df_attn_i8     = impl_->make_pso("mg_df_attn_i8");
        impl_->pso_df_attn_i8_g256 = impl_->make_pso("mg_df_attn_i8_g256");
        impl_->pso_df_attn_nax_split = impl_->make_pso("mg_df_attn_nax_split");
        impl_->pso_df_attn_reduce_i8 = impl_->make_pso("mg_df_attn_reduce_i8");
        impl_->pso_df_attn_reduce_i8_g256 = impl_->make_pso("mg_df_attn_reduce_i8_g256");
        impl_->pso_df_attn_reduce_i8_h512 = impl_->make_pso("mg_df_attn_reduce_i8_h512");
        impl_->pso_df_topk_p1     = impl_->make_pso("mg_df_topk_p1");
        impl_->pso_df_topk_p1_bf16 = impl_->make_pso("mg_df_topk_p1_bf16");
        impl_->pso_df_sk_topk_p1  = impl_->make_pso("mg_df_sk_reduce_topk_p1");
        impl_->pso_df_topk_p2     = impl_->make_pso("mg_df_topk_p2");
        impl_->pso_df_walk        = impl_->make_pso("mg_df_walk");
        impl_->pso_df_tree_build  = impl_->make_pso("mg_df_tree_build");
        impl_->pso_compact_kv     = impl_->make_pso("mg_compact_kv_layer");
        impl_->pso_compact_kv_i8  = impl_->make_pso("mg_compact_kv_layer_i8");
        impl_->pso_compact_taps   = impl_->make_pso("mg_compact_df_taps");
        impl_->pso_gather_df_taps = impl_->make_pso("mg_gather_df_taps");
        impl_->pso_attn_split     = impl_->make_pso("mg_attn_gqa16_split");
        impl_->pso_attn_split_i8  = impl_->make_pso("mg_attn_gqa16_split_i8");
        impl_->pso_attn_nax_split = impl_->make_pso("mg_attn_nax_gqa16_split");
        impl_->pso_attn_nax_split_i8 = impl_->make_pso("mg_attn_nax_gqa16_split_i8");
        impl_->pso_attn_nax_prefill = impl_->make_pso("mg_attn_nax_prefill_gated");
        impl_->pso_attn_nax_prefill_i8 = impl_->make_pso("mg_attn_nax_prefill_gated_i8");
        impl_->pso_attn_reduce    = impl_->make_pso("mg_attn_reduce");
        impl_->pso_attn_reduce_gated = impl_->make_pso("mg_attn_reduce_gated");
        impl_->pso_attn_reduce_gated_i8 = impl_->make_pso("mg_attn_reduce_gated_i8");
        impl_->pso_attn_reduce_gated_i8_g256 = impl_->make_pso("mg_attn_reduce_gated_i8_g256");
        impl_->pso_attn_reduce_gated_i8_h512 = impl_->make_pso("mg_attn_reduce_gated_i8_h512");
        impl_->pso_attn_fused_i8 = impl_->make_pso("mg_attn_gqa16_fused_i8");
        impl_->pso_attn_fused_i8_kv8 = impl_->make_pso("mg_attn_gqa16_fused_i8_kv8");

        // 2. Load either MGQ4 binary container (native wired MTLBuffer for max 847+ GB/s!) or BF16 safetensors
        struct stat path_st{};
        if (stat(model_dir.c_str(), &path_st) != 0) {
            fprintf(stderr, "[glimmer] Cannot stat model path: %s\n", model_dir.c_str());
            return false;
        }
        size_t total_bytes = 0;
        if (S_ISREG(path_st.st_mode)) {
            impl_->is_mgq = true;
            total_bytes = (size_t)path_st.st_size;
            printf("[glimmer] Loading MGQ4 container %s (%.2f GiB) into native wired MTLBuffer...\n",
                   model_dir.c_str(), total_bytes / (1024.0*1024.0*1024.0));
            int fd = open(model_dir.c_str(), O_RDONLY);
            if (fd < 0) { perror("open mgq4"); return false; }
            fcntl(fd, F_NOCACHE, 1);

            id<MTLBuffer> mb = [impl_->dev newBufferWithLength:total_bytes options:MTLResourceStorageModeShared];
            if (!mb) { fprintf(stderr, "[glimmer] Failed to alloc %.2f GiB MTLBuffer\n", total_bytes / 1073741824.0); close(fd); return false; }

            // Wave 23A: GPU 16 KiB UltraFusion page-striping across all 80 cores / both dies before pread!
            if (!(getenv("MG_NO_TOUCH") && atoi(getenv("MG_NO_TOUCH")) != 0)) {
                uint32_t n_pages = (uint32_t)((total_bytes + 16383ULL) / 16384ULL);
                id<MTLCommandBuffer> tcb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> tenc = [tcb computeCommandEncoder];
                [tenc setComputePipelineState:impl_->pso_touch_slab];
                [tenc setBuffer:mb offset:0 atIndex:0];
                [tenc setBytes:&n_pages length:sizeof(n_pages) atIndex:1];
                [tenc dispatchThreadgroups:MTLSizeMake((n_pages + 255u) / 256u, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [tenc endEncoding]; [tcb commit]; [tcb waitUntilCompleted];
            }

            // Multi-threaded parallel pread into native MTLBuffer (~1.0s for 17 GiB!)
            uint8_t* dst = (uint8_t*)mb.contents;
            const int nthr = 16;
            const size_t chunk_sz = (total_bytes + nthr - 1) / nthr;
            std::vector<std::thread> ths;
            for (int t = 0; t < nthr; ++t) {
                size_t off = (size_t)t * chunk_sz;
                if (off >= total_bytes) break;
                size_t len = std::min(chunk_sz, total_bytes - off);
                ths.emplace_back([fd, dst, off, len]() {
                    size_t done = 0;
                    while (done < len) {
                        ssize_t r = pread(fd, dst + off + done, std::min<size_t>(len - done, 1ULL << 26), (off_t)(off + done));
                        if (r <= 0) break;
                        done += (size_t)r;
                    }
                });
            }
            for (auto& th : ths) th.join();
            close(fd);
            impl_->shard_bufs.push_back(mb);

            MgqHeader hdr{};
            std::memcpy(&hdr, dst, sizeof(hdr));
            if (hdr.magic != MGQ_MAGIC) {
                fprintf(stderr, "[glimmer] Invalid MGQ4 magic\n");
                return false;
            }
            const MgqTensorEntry* ents = reinterpret_cast<const MgqTensorEntry*>(dst + sizeof(MgqHeader));
            for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
                WeightView w{};
                w.buf = mb;
                w.offset = (NSUInteger)ents[i].data_offset;
                w.sb_offset = (NSUInteger)ents[i].sb_offset;
                w.dtype = ents[i].dtype;
                w.byte_len = ents[i].data_bytes;
                impl_->mgq_map.emplace(std::string(ents[i].name), w);
            }
        } else {
            printf("[glimmer] Loading safetensors from %s ...\n", model_dir.c_str());
            impl_->store.load_dir(model_dir);
            const size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
            for (size_t i = 0; i < impl_->store.shards.size(); ++i) {
                const auto& sh = impl_->store.shards[i];
                total_bytes += sh.file_size;
                size_t aligned_len = ((sh.file_size + page_sz - 1) / page_sz) * page_sz;
                id<MTLBuffer> mb = [impl_->dev newBufferWithBytesNoCopy:sh.base
                                                                 length:aligned_len
                                                                options:MTLResourceStorageModeShared
                                                            deallocator:nil];
                if (!mb) mb = [impl_->dev newBufferWithBytes:sh.base length:sh.file_size options:MTLResourceStorageModeShared];
                if (!mb) return false;
                impl_->shard_bufs.push_back(mb);
            }
        }

        // Bind all 52 text layers + embed/norm/lm_head
        impl_->embed_tokens = impl_->bind_tensor("model.language_model.embed_tokens.weight");
        impl_->final_norm   = impl_->bind_tensor("model.language_model.norm.weight");
        impl_->lm_head      = impl_->bind_tensor("lm_head.weight");
        if (impl_->is_mgq && impl_->mgq_map.count("lm_head_draft.weight")) {
            impl_->lm_head_draft = impl_->bind_tensor("lm_head_draft.weight");
            impl_->has_lm_head_draft = true;
        }

        for (uint32_t l = 0; l < MG_LAYERS; ++l) {
            std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = impl_->layers[l];
            lw.input_ln     = impl_->bind_tensor(p + "input_layernorm.weight");
            lw.q_proj       = impl_->bind_tensor(p + "self_attn.q_proj.weight");
            lw.k_proj       = impl_->bind_tensor(p + "self_attn.k_proj.weight");
            lw.v_proj       = impl_->bind_tensor(p + "self_attn.v_proj.weight");
            lw.attn_gate    = impl_->bind_tensor(p + "self_attn.gate_proj.weight");
            lw.o_proj       = impl_->bind_tensor(p + "self_attn.o_proj.weight");
            lw.post_attn_ln = impl_->bind_tensor(p + "post_attention_layernorm.weight");
            lw.pre_ffn_ln   = impl_->bind_tensor(p + "pre_feedforward_layernorm.weight");
            lw.mlp_gate     = impl_->bind_tensor(p + "mlp.gate_proj.weight");
            lw.mlp_up       = impl_->bind_tensor(p + "mlp.up_proj.weight");
            lw.mlp_down     = impl_->bind_tensor(p + "mlp.down_proj.weight");
            lw.post_ffn_ln  = impl_->bind_tensor(p + "post_feedforward_layernorm.weight");
        }

        // 3. Allocate KV caches:
        //    - 39 sliding layers: BF16 4096-slot ring (for W=2048 + 16 tree nodes)
        //    - 13 full NoPE layers: INT8 KV + half per-head scales (2x smaller memory & DRAM bandwidth!)
        size_t kv_bytes = 0;
        for (uint32_t l = 0; l < MG_LAYERS; ++l) {
            bool is_full = ((l % 4) == 3); // layers 3, 7, 11, ..., 51
            auto& lk = impl_->kv[l];
            lk.is_sliding = !is_full;
            lk.is_i8      = is_full;
            lk.stride     = is_full ? ((max_ctx + 63u) & ~63u) : (MG_SLIDING_WINDOW * 2u);
            lk.ring_mask  = is_full ? 0u : (MG_SLIDING_WINDOW * 2u - 1u);
            size_t elem_b = is_full ? 1ULL : 2ULL;
            size_t sz = (size_t)lk.stride * MG_KV_HEADS * MG_HEAD_DIM * elem_b;
            lk.k = [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
            lk.v = [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
            kv_bytes += sz * 2;
            if (is_full) {
                size_t sc_sz = (size_t)lk.stride * MG_KV_HEADS * 2ULL; // half scales
                lk.ks = [impl_->dev newBufferWithLength:sc_sz options:MTLResourceStorageModePrivate];
                lk.vs = [impl_->dev newBufferWithLength:sc_sz options:MTLResourceStorageModePrivate];
                kv_bytes += sc_sz * 2;
            }
        }

        // 4. Allocate scratch activation buffers
        auto alloc_priv = [&](size_t sz) {
            return [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        };
        auto alloc_shared = [&](size_t sz) {
            return [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        };
        if (getenv("MG_MAX_BATCH")) {
            uint32_t mb = (uint32_t)atoi(getenv("MG_MAX_BATCH"));
            if (mb >= 512u && mb <= 8192u) impl_->max_batch = mb;
        }
        const size_t B = impl_->max_batch;
        impl_->buf_ids     = alloc_shared(B * sizeof(uint32_t));
        impl_->buf_h       = alloc_priv(B * MG_HIDDEN * 2);
        impl_->buf_xnorm   = alloc_priv(B * MG_HIDDEN * 2);
        impl_->buf_act_sc  = alloc_priv(256ULL * B * sizeof(float)); // [G<=256, B] f32 dynamic scales
        impl_->buf_q       = alloc_priv(B * MG_Q_DIM * 2);
        impl_->buf_k       = alloc_priv(B * MG_KV_DIM * 2);
        impl_->buf_v       = alloc_priv(B * MG_KV_DIM * 2);
        impl_->buf_agate   = alloc_priv(B * MG_Q_DIM * 2);
        impl_->buf_attn    = alloc_priv(B * MG_Q_DIM * 2);
        impl_->buf_upd     = alloc_priv(B * MG_HIDDEN * 2);
        impl_->buf_mgate   = alloc_priv(B * MG_INTERMEDIATE * 2);
        impl_->buf_mup     = alloc_priv(B * MG_INTERMEDIATE * 2);
        impl_->buf_mact    = alloc_priv(B * MG_INTERMEDIATE * 2);
        impl_->buf_part_o  = alloc_priv(128ULL * MG_HEADS * impl_->max_splits * MG_HEAD_DIM * sizeof(float));
        impl_->buf_part_m  = alloc_priv(128ULL * MG_HEADS * impl_->max_splits * sizeof(float));
        impl_->buf_part_l  = alloc_priv(128ULL * MG_HEADS * impl_->max_splits * sizeof(float));
        impl_->buf_logits  = alloc_shared(128u * MG_VOCAB * sizeof(float));
        impl_->buf_out_tok = alloc_shared(128u * sizeof(uint32_t));
        impl_->buf_top64_v = alloc_shared(64ULL * 64ULL * sizeof(float));
        impl_->buf_top64_i = alloc_shared(64ULL * 64ULL * sizeof(uint32_t));
        impl_->buf_sk_part = alloc_priv(96ULL * 1024ULL * 1024ULL); // 96 MiB: C=4/C=8 32x32x128 SK Gate+Up/Down & LM_head

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        printf("[glimmer] Ready in %.2f s | Shards: %zu (%.2f GiB zero-copy) | KV (%u ctx): %.1f MiB\n",
               sec, impl_->shard_bufs.size(), total_bytes / (1024.0*1024.0*1024.0),
               max_ctx, kv_bytes / (1024.0*1024.0));
        return true;
    }
}

bool GlimmerEngine::load_drafter(const std::string& drafter_path) {
    @autoreleasepool {
        auto t0 = std::chrono::steady_clock::now();
        struct stat st{};
        if (stat(drafter_path.c_str(), &st) != 0) {
            fprintf(stderr, "[dflash2] Cannot stat %s\n", drafter_path.c_str());
            return false;
        }
        size_t total_bytes = (size_t)st.st_size;
        int fd = open(drafter_path.c_str(), O_RDONLY);
        if (fd < 0) { perror("open drafter"); return false; }
        fcntl(fd, F_NOCACHE, 1);

        id<MTLBuffer> mb = [impl_->dev newBufferWithLength:total_bytes options:MTLResourceStorageModeShared];
        if (!mb) { close(fd); return false; }
        if (!(getenv("MG_NO_TOUCH") && atoi(getenv("MG_NO_TOUCH")) != 0)) {
            uint32_t n_pages = (uint32_t)((total_bytes + 16383ULL) / 16384ULL);
            id<MTLCommandBuffer> tcb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> tenc = [tcb computeCommandEncoder];
            [tenc setComputePipelineState:impl_->pso_touch_slab];
            [tenc setBuffer:mb offset:0 atIndex:0];
            [tenc setBytes:&n_pages length:sizeof(n_pages) atIndex:1];
            [tenc dispatchThreadgroups:MTLSizeMake((n_pages + 255u) / 256u, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [tenc endEncoding]; [tcb commit]; [tcb waitUntilCompleted];
        }
        uint8_t* dst = (uint8_t*)mb.contents;
        const int nthr = 8;
        const size_t chunk_sz = (total_bytes + nthr - 1) / nthr;
        std::vector<std::thread> ths;
        for (int t = 0; t < nthr; ++t) {
            size_t off = (size_t)t * chunk_sz;
            if (off >= total_bytes) break;
            size_t len = std::min(chunk_sz, total_bytes - off);
            ths.emplace_back([fd, dst, off, len]() {
                size_t done = 0;
                while (done < len) {
                    ssize_t r = pread(fd, dst + off + done, std::min<size_t>(len - done, 1ULL << 26), (off_t)(off + done));
                    if (r <= 0) break;
                    done += (size_t)r;
                }
            });
        }
        for (auto& th : ths) th.join();
        close(fd);
        impl_->df_weight_buf = mb;

        MgqHeader hdr{};
        std::memcpy(&hdr, dst, sizeof(hdr));
        if (hdr.magic != MGQ_MAGIC) { fprintf(stderr, "[dflash2] Invalid MGQ4 magic\n"); return false; }
        const MgqTensorEntry* ents = reinterpret_cast<const MgqTensorEntry*>(dst + sizeof(MgqHeader));
        std::unordered_map<std::string, WeightView> dmap;
        for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
            WeightView w{};
            w.buf = mb;
            w.offset = (NSUInteger)ents[i].data_offset;
            w.sb_offset = (NSUInteger)ents[i].sb_offset;
            w.dtype = ents[i].dtype;
            w.byte_len = ents[i].data_bytes;
            dmap.emplace(std::string(ents[i].name), w);
        }
        auto get = [&](const std::string& name) -> WeightView {
            auto it = dmap.find(name);
            if (it == dmap.end()) throw std::runtime_error("Missing DFlash2 tensor: " + name);
            return it->second;
        };

        impl_->df_fc          = get("fc.weight");
        impl_->df_hidden_norm = get("hidden_norm.weight");
        impl_->df_norm        = get("norm.weight");
        impl_->df_sel_proj    = get("candidate_selector.hidden_projection.weight");
        impl_->df_pred_cb     = get("candidate_selector.predecessor_codebook");
        impl_->df_succ_cb     = get("candidate_selector.successor_codebook");

        for (int li = 0; li < 5; ++li) {
            std::string p = "layers." + std::to_string(li) + ".";
            auto& dl = impl_->df_layers[li];
            dl.input_ln     = get(p + "input_layernorm.weight");
            dl.aconv_base   = get(p + "attention_conv.base_kernel");
            dl.aconv_proj   = get(p + "attention_conv.kernel_projection.weight");
            dl.q_proj       = get(p + "self_attn.q_proj.weight");
            dl.k_proj       = get(p + "self_attn.k_proj.weight");
            dl.v_proj       = get(p + "self_attn.v_proj.weight");
            dl.o_proj       = get(p + "self_attn.o_proj.weight");
            dl.q_norm       = get(p + "self_attn.q_norm.weight");
            dl.k_norm       = get(p + "self_attn.k_norm.weight");
            dl.post_attn_ln = get(p + "post_attention_layernorm.weight");
            dl.mconv_base   = get(p + "mlp_conv.base_kernel");
            dl.mconv_proj   = get(p + "mlp_conv.kernel_projection.weight");
            dl.mlp_gate     = get(p + "mlp.gate_proj.weight");
            dl.mlp_up       = get(p + "mlp.up_proj.weight");
            dl.mlp_down     = get(p + "mlp.down_proj.weight");
        }

        // Allocate ring KV caches (5 layers x 4096 x 1024 bf16) & scratch
        auto alloc_priv = [&](size_t sz) { return [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModePrivate]; };
        auto alloc_shared = [&](size_t sz) { return [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModeShared]; };
        for (int li = 0; li < 5; ++li) {
            impl_->df_kc[li] = alloc_priv(4096ULL * 1024ULL * 2ULL);
            impl_->df_vc[li] = alloc_priv(4096ULL * 1024ULL * 2ULL);
        }
        if (getenv("MG_MAX_BATCH")) {
            uint32_t mb = (uint32_t)atoi(getenv("MG_MAX_BATCH"));
            if (mb >= 512u && mb <= 8192u) impl_->max_batch = mb;
        }
        const size_t B = impl_->max_batch;
        constexpr size_t DF_MAX = 128ULL; // supports true batched DFlash-2 draft up to C=8 (8 * 16 = 128 rows!)
        impl_->df_taps       = alloc_priv(B * 5ULL * MG_HIDDEN * 2ULL);
        impl_->df_taps_dense = alloc_priv(DF_MAX * 5ULL * MG_HIDDEN * 2ULL);
        impl_->df_ctx_raw    = alloc_priv(B * MG_HIDDEN * 2ULL);
        impl_->df_ctx        = alloc_priv(B * MG_HIDDEN * 2ULL);
        impl_->df_k_tmp      = alloc_priv(5ULL * B * 1024ULL * 2ULL);
        impl_->df_v_tmp      = alloc_priv(5ULL * B * 1024ULL * 2ULL);
        impl_->df_x          = alloc_priv(DF_MAX * MG_HIDDEN * 2ULL);
        impl_->df_h          = alloc_priv(DF_MAX * MG_HIDDEN * 2ULL);
        impl_->df_dyn        = alloc_priv(DF_MAX * 1664ULL * 2ULL);
        impl_->df_c16        = alloc_priv(DF_MAX * MG_HIDDEN * 2ULL);
        impl_->df_q          = alloc_priv(DF_MAX * 4096ULL * 2ULL);
        impl_->df_attn_out   = alloc_priv(DF_MAX * 4096ULL * 2ULL);
        impl_->df_o          = alloc_priv(DF_MAX * MG_HIDDEN * 2ULL);
        impl_->df_mgate      = alloc_priv(DF_MAX * MG_INTERMEDIATE * 2ULL);
        impl_->df_mup        = alloc_priv(DF_MAX * MG_INTERMEDIATE * 2ULL);
        impl_->df_mact       = alloc_priv(DF_MAX * MG_INTERMEDIATE * 2ULL);
        impl_->df_sg_h       = alloc_priv(DF_MAX * 256ULL * 2ULL);
        impl_->df_logits     = alloc_priv(DF_MAX * MG_VOCAB * sizeof(float));
        impl_->df_p1_v       = alloc_priv(8ULL * 15ULL * 64ULL * 16ULL * sizeof(float));
        impl_->df_p1_i       = alloc_priv(8ULL * 15ULL * 64ULL * 16ULL * sizeof(uint32_t));
        impl_->df_uv         = alloc_priv(8ULL * 15ULL * 16ULL * sizeof(float));
        impl_->df_ui         = alloc_priv(8ULL * 15ULL * 16ULL * sizeof(uint32_t));
        impl_->df_out_drafts = alloc_shared(16ULL * sizeof(uint32_t));
        impl_->df_out_tree   = alloc_shared(sizeof(MgTreeOut));

        // Wave 20: Auto-build instant (~3ms) GPU-quantized 4-bit lm_head_draft (0.67 GiB) from 8-bit lm_head!
        // Cuts DFlash-2 draft lm_head read 2x (1.34 GB -> 0.67 GB) while Target Verify keeps exact 8-bit lm_head!
        const bool want_lm4 = !(getenv("MG_DRAFT_LM4") && atoi(getenv("MG_DRAFT_LM4")) == 0);
        if (want_lm4 && impl_->lm_head.dtype == MGQ_I8_H512 && !impl_->has_lm_head_draft) {
            const NSUInteger q4_bytes = (NSUInteger)MG_VOCAB * (MG_HIDDEN / 2u);
            const NSUInteger sc_bytes = (NSUInteger)MG_VOCAB * sizeof(float);
            impl_->df_lm4_buf = alloc_priv(q4_bytes + sc_bytes);
            uint32_t nk[2] = {MG_VOCAB, MG_HIDDEN};
            id<MTLCommandBuffer> qcb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> qenc = [qcb computeCommandEncoder];
            [qenc setComputePipelineState:impl_->pso_quant_w8_to_w4_h512];
            [qenc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:0];
            [qenc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.sb_offset atIndex:1];
            [qenc setBuffer:impl_->df_lm4_buf offset:0 atIndex:2];
            [qenc setBuffer:impl_->df_lm4_buf offset:q4_bytes atIndex:3];
            [qenc setBytes:nk length:sizeof(nk) atIndex:4];
            [qenc dispatchThreadgroups:MTLSizeMake((MG_VOCAB + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [qenc endEncoding];
            [qcb commit];
            [qcb waitUntilCompleted];
            impl_->lm_head_draft = {impl_->df_lm4_buf, 0, q4_bytes, MGQ_I4_H512};
            impl_->has_lm_head_draft = true;
        }

        impl_->has_drafter = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[dflash2] Ready in %.2f s | %.2f GiB Q4 drafter loaded (block=16, taps=[1,13,25,37,49])\n",
               sec, total_bytes / (1024.0*1024.0*1024.0));
        return true;
    }
}

void GlimmerEngine::reset() {
    impl_->cur_pos = 0;
    impl_->kv_tokens.clear();
}

uint32_t GlimmerEngine::current_pos() const {
    return impl_->cur_pos;
}

uint32_t GlimmerEngine::forward_tokens(const std::vector<uint32_t>& tokens,
                                       std::vector<float>* out_logits)
{
    if (tokens.empty()) return 0;
    uint32_t last_tok = 0;
    size_t offset = 0;

    while (offset < tokens.size()) {
        uint32_t chunk = (uint32_t)std::min<size_t>(impl_->max_batch, tokens.size() - offset);
        bool is_last_chunk = (offset + chunk == tokens.size());
        // DFlash-2 assistant has a 4096-token ring KV cache; skip tap/ctx work for chunks strictly outside final 4096!
        bool need_df_ctx = impl_->has_drafter && (offset + chunk + 4096u > tokens.size());

        @autoreleasepool {
            std::memcpy(impl_->buf_ids.contents, tokens.data() + offset, chunk * sizeof(uint32_t));

            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
            static const bool pf_prof = getenv("MG_PF_PROFILE") && atoi(getenv("MG_PF_PROFILE")) != 0;
            double st_ms[12] = {};
            auto st_mark = [&](int idx) {
                if (!pf_prof) return;
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                st_ms[idx] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                cb = [impl_->queue commandBuffer];
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            };

            // 1. Embed + weightless RMSNorm -> h
            {
                MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                [enc setComputePipelineState:impl_->pso_embed_norm];
                [enc setBuffer:impl_->buf_ids offset:0 atIndex:0];
                [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
                [enc setBuffer:impl_->buf_h offset:0 atIndex:2];
                [enc setBytes:&na length:sizeof(na) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            barrier();

            auto is_h512_dt = [](uint32_t dt) { return dt == MGQ_I4_H512 || dt == MGQ_I8_H512; };
            const bool m1_is_h512 = (
                is_h512_dt(impl_->layers[0].q_proj.dtype) &&
                is_h512_dt(impl_->layers[0].o_proj.dtype) &&
                is_h512_dt(impl_->layers[0].mlp_gate.dtype) &&
                is_h512_dt(impl_->layers[0].mlp_down.dtype) &&
                is_h512_dt(impl_->layers[0].k_proj.dtype) &&
                is_h512_dt(impl_->lm_head.dtype));
            const bool m1_is_g256 = (
                impl_->layers[0].q_proj.dtype == MGQ_I4_G256 &&
                impl_->layers[0].o_proj.dtype == MGQ_I4_G256 &&
                impl_->layers[0].mlp_gate.dtype == MGQ_I4_G256 &&
                impl_->layers[0].mlp_down.dtype == MGQ_I4_G256 &&
                impl_->layers[0].k_proj.dtype == MGQ_I8_G256 &&
                impl_->lm_head.dtype == MGQ_I8_G256);
            const bool m1_is_g128 = (
                impl_->layers[0].q_proj.dtype == MGQ_I4_G128 &&
                impl_->layers[0].o_proj.dtype == MGQ_I4_G128 &&
                impl_->layers[0].mlp_gate.dtype == MGQ_I4_G128 &&
                impl_->layers[0].mlp_down.dtype == MGQ_I4_G128 &&
                impl_->layers[0].k_proj.dtype == MGQ_I8_G128 &&
                impl_->lm_head.dtype == MGQ_I8_G128);
            const bool m1_w4a8 = (chunk == 1u && (m1_is_h512 || m1_is_g256 || m1_is_g128));
            const bool pf_w4a8 = ((chunk >= 2u && m1_is_h512) || (chunk >= 64u && m1_is_g256));

            // 2. Layer 0 input_layernorm -> xnorm (+ I8 quant for M=1 parity & Wave 15 209-TFLOPS W4A8_H512 / G256 Prefill!)
            {
                MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                if (m1_w4a8 || pf_w4a8) {
                    id<MTLComputePipelineState> rn_pso = m1_is_h512
                        ? impl_->pso_rms_norm_i8_h512
                        : ((m1_is_g256 || pf_w4a8) ? impl_->pso_rms_norm_i8_g256 : impl_->pso_rms_norm_i8);
                    [enc setComputePipelineState:rn_pso];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:&na length:sizeof(na) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(m1_is_h512 ? 416 : 256, 1, 1)];
                } else {
                    [enc setComputePipelineState:impl_->pso_rms_norm];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            barrier();

            auto encode_pf_w4a8 = [&](id<MTLBuffer> x_i8, const WeightView& W, id<MTLBuffer> y, uint32_t N, uint32_t K) {
                if (m1_is_h512) {
                    impl_->encode_h512_pf(enc, x_i8, 0, impl_->buf_act_sc, 0, W, y, 0, chunk, N, K, false);
                } else {
                    MgGemmArgs ga{chunk, N, K, 1u};
                    bool is_i8 = (W.dtype == MGQ_I8_G256);
                    [enc setComputePipelineState:(is_i8 ? impl_->pso_w8a8_g256_pf_64x64_sg8 : impl_->pso_w4a8_g256_pf_64x64_sg8)];
                    [enc setBuffer:x_i8 offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:1];
                    [enc setBuffer:W.buf offset:W.offset atIndex:2];
                    [enc setBuffer:W.buf offset:W.sb_offset atIndex:3];
                    [enc setBuffer:y offset:0 atIndex:4];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (chunk + 63u) / 64u, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            };

            auto encode_m1_w4a8 = [&](id<MTLBuffer> x_i8, const WeightView& W, id<MTLBuffer> y, uint32_t N, uint32_t K, uint32_t sk) {
                MgGemmArgs ga{1u, N, K, sk};
                bool is_i8 = (W.dtype == MGQ_I8_H512 || W.dtype == MGQ_I8_G256 || W.dtype == MGQ_I8_G128);
                id<MTLComputePipelineState> pso = m1_is_h512
                    ? (is_i8 ? impl_->pso_w8a8_h512_gemv : impl_->pso_w4a8_h512_gemv)
                    : (m1_is_g256
                        ? (is_i8 ? impl_->pso_w8a8_g256_gemv : impl_->pso_w4a8_g256_gemv)
                        : (is_i8 ? impl_->pso_w8a8_g128_gemv : impl_->pso_w4a8_g128_gemv));
                [enc setComputePipelineState:pso];
                [enc setBuffer:x_i8 offset:0 atIndex:0];
                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:1];
                [enc setBuffer:W.buf offset:W.offset atIndex:2];
                [enc setBuffer:W.buf offset:W.sb_offset atIndex:3];
                [enc setBuffer:y offset:0 atIndex:4];
                [enc setBytes:&ga length:sizeof(ga) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };

            // 3. 52 transformer layers
            const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);
            for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                const auto& lw = impl_->layers[l];
                const auto& lk = impl_->kv[l];

                // Q, K, V, Attention Gate projections
                if (m1_w4a8) {
                    encode_m1_w4a8(impl_->buf_xnorm, lw.q_proj,    impl_->buf_q,     MG_Q_DIM,  MG_HIDDEN, 4u);
                    encode_m1_w4a8(impl_->buf_xnorm, lw.k_proj,    impl_->buf_k,     MG_KV_DIM, MG_HIDDEN, 8u);
                    encode_m1_w4a8(impl_->buf_xnorm, lw.v_proj,    impl_->buf_v,     MG_KV_DIM, MG_HIDDEN, 8u);
                    encode_m1_w4a8(impl_->buf_xnorm, lw.attn_gate, impl_->buf_agate, MG_Q_DIM,  MG_HIDDEN, 4u);
                } else if (pf_w4a8) {
                    encode_pf_w4a8(impl_->buf_xnorm, lw.q_proj,    impl_->buf_q,     MG_Q_DIM,  MG_HIDDEN);
                    encode_pf_w4a8(impl_->buf_xnorm, lw.k_proj,    impl_->buf_k,     MG_KV_DIM, MG_HIDDEN);
                    encode_pf_w4a8(impl_->buf_xnorm, lw.v_proj,    impl_->buf_v,     MG_KV_DIM, MG_HIDDEN);
                    encode_pf_w4a8(impl_->buf_xnorm, lw.attn_gate, impl_->buf_agate, MG_Q_DIM,  MG_HIDDEN);
                } else if (chunk > 1 && chunk <= 16 && lw.q_proj.dtype != MGQ_BF16) {
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.q_proj,    impl_->buf_q,     0, chunk, MG_Q_DIM,  MG_HIDDEN, true);
                    barrier();
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.attn_gate, impl_->buf_agate, 0, chunk, MG_Q_DIM,  MG_HIDDEN, true);
                    barrier();
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.k_proj,    impl_->buf_k,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.v_proj,    impl_->buf_v,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                } else {
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.q_proj,    impl_->buf_q,     0, chunk, MG_Q_DIM,  MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.k_proj,    impl_->buf_k,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.v_proj,    impl_->buf_v,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.attn_gate, impl_->buf_agate, 0, chunk, MG_Q_DIM,  MG_HIDDEN, false);
                }
                barrier();
                st_mark(0); // QKV+Gate GEMMs

                // QK-norm + RoPE (sliding BF16) / NoPE (full INT8 KV!) + KV write
                {
                    MgQkRopeArgs qa{};
                    qa.rows = chunk; qa.start_pos = impl_->cur_pos; qa.kv_stride = lk.stride;
                    qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f;
                    qa.is_tree = 0u;
                    impl_->encode_qk_rope_kv(enc, 0, 0, 0, lk, qa);
                }
                barrier();
                st_mark(1); // QK-RoPE + KV write

                // GQA=16 Attention: Fused Metal 4 NAX FlashAttention for prefill (chunk >= 16), Split-K scalar for M < 16!
                {
                    uint32_t seq_end = impl_->cur_pos + chunk;
                    uint32_t eff_len = lk.is_sliding ? std::min(seq_end, MG_SLIDING_WINDOW) : seq_end;
                    if (chunk >= 16u) {
                        MgAttnArgs aa{};
                        aa.rows = chunk; aa.start_pos = impl_->cur_pos; aa.kv_stride = lk.stride;
                        aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                        aa.splits = 1u; aa.sm_scale = sm_scale; aa.is_tree = 0u;
                        impl_->encode_attn_prefill(enc, lk, aa);
                    } else if (m1_w4a8 && eff_len < 512u) {
                        MgAttnArgs aa{};
                        aa.rows = chunk; aa.start_pos = impl_->cur_pos; aa.kv_stride = lk.stride;
                        aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                        aa.splits = m1_is_h512 ? 0u : (m1_is_g256 ? 256u : 128u); aa.sm_scale = sm_scale; aa.is_tree = 0u;
                        if (lk.is_i8) {
                            [enc setComputePipelineState:impl_->pso_attn_fused_i8_kv8];
                            [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
                            [enc setBuffer:lk.k offset:0 atIndex:1];
                            [enc setBuffer:lk.v offset:0 atIndex:2];
                            [enc setBuffer:lk.ks offset:0 atIndex:3];
                            [enc setBuffer:lk.vs offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_agate offset:0 atIndex:5];
                            [enc setBuffer:impl_->buf_attn offset:0 atIndex:6];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:7];
                            [enc setBytes:&aa length:sizeof(aa) atIndex:8];
                            [enc setBuffer:impl_->buf_ids offset:0 atIndex:9];
                        } else {
                            [enc setComputePipelineState:impl_->pso_attn_fused_i8];
                            [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
                            [enc setBuffer:lk.k offset:0 atIndex:1];
                            [enc setBuffer:lk.v offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_agate offset:0 atIndex:3];
                            [enc setBuffer:impl_->buf_attn offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                            [enc setBuffer:impl_->buf_ids offset:0 atIndex:7];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS >> 1, chunk, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (m1_is_h512) {
                            barrier();
                            uint32_t dr[2] = {MG_Q_DIM, chunk};
                            [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                            [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                            [enc setBytes:dr length:sizeof(dr) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    } else {
                        uint32_t splits = (eff_len >= 512) ? (lk.is_sliding ? 4u : 16u) : (eff_len >= 64 ? 4u : 1u);
                        MgAttnArgs aa{};
                        aa.rows = chunk; aa.start_pos = impl_->cur_pos; aa.kv_stride = lk.stride;
                        aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                        aa.splits = splits; aa.sm_scale = sm_scale; aa.is_tree = 0u;

                        impl_->encode_attn_split(enc, 0, 0, 0, 0, lk, aa, false);
                        barrier();

                        if (m1_w4a8) {
                            [enc setComputePipelineState:(m1_is_h512 ? impl_->pso_attn_reduce_gated_i8_h512 : (m1_is_g256 ? impl_->pso_attn_reduce_gated_i8_g256 : impl_->pso_attn_reduce_gated_i8))];
                            [enc setBuffer:impl_->buf_part_o offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_part_m offset:0 atIndex:1];
                            [enc setBuffer:impl_->buf_part_l offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_agate offset:0 atIndex:3];
                            [enc setBuffer:impl_->buf_attn offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                            if (m1_is_h512) {
                                [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            } else {
                                [enc dispatchThreadgroups:MTLSizeMake(m1_is_g256 ? (MG_HEADS >> 1) : MG_HEADS, chunk, 1)
                                    threadsPerThreadgroup:MTLSizeMake(m1_is_g256 ? 64 : 32, 1, 1)];
                            }
                        } else {
                            [enc setComputePipelineState:impl_->pso_attn_reduce_gated];
                            [enc setBuffer:impl_->buf_part_o offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_part_m offset:0 atIndex:1];
                            [enc setBuffer:impl_->buf_part_l offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_agate offset:0 atIndex:3];
                            [enc setBuffer:impl_->buf_attn offset:0 atIndex:4];
                            [enc setBytes:&aa length:sizeof(aa) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS, chunk, 1)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    }
                }
                barrier();
                st_mark(2); // FlashAttention

                // O_proj -> upd
                if (m1_w4a8) {
                    uint32_t eff_o = lk.is_sliding ? std::min(impl_->cur_pos + chunk, MG_SLIDING_WINDOW) : (impl_->cur_pos + chunk);
                    id<MTLBuffer> o_in = (m1_is_h512 && eff_o < 512u) ? impl_->buf_xnorm : impl_->buf_attn;
                    encode_m1_w4a8(o_in, lw.o_proj, impl_->buf_upd, MG_HIDDEN, MG_Q_DIM, 4u);
                } else if (pf_w4a8) {
                    uint32_t dr[2] = {MG_Q_DIM, chunk};
                    [enc setComputePipelineState:(m1_is_h512 ? impl_->pso_quant_bf16_i8_h512 : impl_->pso_quant_bf16_i8_g256)];
                    [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                    [enc setBytes:dr length:sizeof(dr) atIndex:3];
                    if (m1_is_h512) {
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(((MG_Q_DIM >> 8) + 7) / 8, chunk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    barrier();
                    st_mark(3); // Quant_O
                    encode_pf_w4a8(impl_->buf_xnorm, lw.o_proj, impl_->buf_upd, MG_HIDDEN, MG_Q_DIM);
                } else {
                    impl_->encode_linear(enc, impl_->buf_attn, 0, lw.o_proj, impl_->buf_upd, 0, chunk, MG_HIDDEN, MG_Q_DIM);
                }
                barrier();
                st_mark(4); // O_proj GEMM

                // Fused post_attention_layernorm + residual add + pre_feedforward_layernorm -> xnorm
                {
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    if (m1_w4a8 || pf_w4a8) {
                        [enc setComputePipelineState:(m1_is_h512 ? impl_->pso_post_add_pre_i8_h512 : ((m1_is_g256 || pf_w4a8) ? impl_->pso_post_add_pre_i8_g256 : impl_->pso_post_add_pre_i8))];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                        [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(m1_is_h512 ? 416 : 256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:impl_->pso_post_add_pre];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                        [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBytes:&na length:sizeof(na) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
                st_mark(5); // PostAddPre_Attn

                // MLP: Gate + Up + SwiGLU (concurrent gate & up on prefill!)
                if (m1_w4a8) {
                    MgGemmArgs ga{1, MG_INTERMEDIATE, MG_HIDDEN, m1_is_h512 ? 1u : (m1_is_g256 ? 2u : 4u)};
                    id<MTLComputePipelineState> sw_pso = m1_is_h512
                        ? ((lw.mlp_gate.dtype == MGQ_I8_H512) ? impl_->pso_w8a8_h512_gemv_swiglu : impl_->pso_w4a8_h512_gemv_swiglu)
                        : (m1_is_g256 ? impl_->pso_w4a8_g256_gemv_swiglu : impl_->pso_w4a8_g128_gemv_swiglu);
                    [enc setComputePipelineState:sw_pso];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:1];
                    [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.offset atIndex:2];
                    [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.sb_offset atIndex:3];
                    [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.offset atIndex:4];
                    [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.sb_offset atIndex:5];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:6];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 7) / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    uint32_t d_inter = MG_INTERMEDIATE;
                    if (m1_is_h512) {
                        [enc setComputePipelineState:impl_->pso_quant_i8_h512_row];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_mgate offset:0 atIndex:1];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                        [enc setBytes:&d_inter length:sizeof(d_inter) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else {
                        uint32_t ng = m1_is_g256 ? (MG_INTERMEDIATE >> 8) : (MG_INTERMEDIATE >> 7);
                        [enc setComputePipelineState:(m1_is_g256 ? impl_->pso_quant_i8_g256_row : impl_->pso_quant_i8_g128_row)];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_mgate offset:0 atIndex:1];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                        [enc setBytes:&d_inter length:sizeof(d_inter) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((ng + 7) / 8, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else if (pf_w4a8) {
                    encode_pf_w4a8(impl_->buf_xnorm, lw.mlp_gate, impl_->buf_mgate, MG_INTERMEDIATE, MG_HIDDEN);
                    encode_pf_w4a8(impl_->buf_xnorm, lw.mlp_up,   impl_->buf_mup,   MG_INTERMEDIATE, MG_HIDDEN);
                    barrier();
                    st_mark(6); // MLP Gate+Up GEMMs
                    uint32_t dr[2] = {MG_INTERMEDIATE, chunk};
                    [enc setComputePipelineState:(m1_is_h512 ? impl_->pso_swiglu_bf16_i8_h512 : impl_->pso_swiglu_bf16_i8_g256)];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:dr length:sizeof(dr) atIndex:4];
                    if (m1_is_h512) {
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(((MG_INTERMEDIATE >> 8) + 7) / 8, chunk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else if (chunk == 1) {
                    MgGemmArgs ga{1, MG_INTERMEDIATE, MG_HIDDEN, 1};
                    if (lw.mlp_gate.dtype == MGQ_I4_G128 || lw.mlp_gate.dtype == MGQ_I4_G256) {
                        [enc setComputePipelineState:(lw.mlp_gate.dtype == MGQ_I4_G256 ? impl_->pso_i4_g256_gemv_swiglu : impl_->pso_i4_gemv_swiglu)];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.offset atIndex:1];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.sb_offset atIndex:2];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.offset atIndex:3];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.sb_offset atIndex:4];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:5];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:6];
                    } else if (lw.mlp_gate.dtype == MGQ_Q4_G64) {
                        [enc setComputePipelineState:impl_->pso_q4_gemv_swiglu];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.offset atIndex:1];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.sb_offset atIndex:2];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.offset atIndex:3];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.sb_offset atIndex:4];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:5];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:6];
                    } else {
                        [enc setComputePipelineState:impl_->pso_gemv_swiglu];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.offset atIndex:1];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.offset atIndex:2];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:3];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 7) / 8, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    bool use_sk = (chunk <= 16 && lw.mlp_gate.dtype != MGQ_BF16);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_gate, impl_->buf_mgate, 0, chunk, MG_INTERMEDIATE, MG_HIDDEN, use_sk);
                    if (use_sk) barrier();
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_up,   impl_->buf_mup,   0, chunk, MG_INTERMEDIATE, MG_HIDDEN, use_sk);
                    barrier();
                    uint32_t count4 = (chunk * MG_INTERMEDIATE) >> 2;
                    [enc setComputePipelineState:impl_->pso_swiglu];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBytes:&count4 length:sizeof(count4) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((count4 + 255) / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
                st_mark(7); // SwiGLU + RHT-512

                // Down_proj -> upd
                if (m1_w4a8) {
                    encode_m1_w4a8(impl_->buf_mgate, lw.mlp_down, impl_->buf_upd, MG_HIDDEN, MG_INTERMEDIATE, m1_is_h512 ? 4u : (m1_is_g256 ? 8u : 16u));
                } else if (pf_w4a8) {
                    encode_pf_w4a8(impl_->buf_mact, lw.mlp_down, impl_->buf_upd, MG_HIDDEN, MG_INTERMEDIATE);
                } else {
                    impl_->encode_linear(enc, impl_->buf_mact, 0, lw.mlp_down, impl_->buf_upd, 0, chunk, MG_HIDDEN, MG_INTERMEDIATE);
                }
                barrier();
                st_mark(8); // MLP Down GEMM

                // Fused post_feedforward_layernorm + residual add + optional DFlash-2 tap + next pre-norm (or final plain norm on L51)
                int pf_tidx = need_df_ctx ? Impl::tap_index_for_layer(l) : -1;
                bool pf_fused_tap = false;
                {
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    if (m1_w4a8 || pf_w4a8) {
                        if (m1_is_h512 && pf_tidx >= 0) {
                            uint32_t ti = (uint32_t)pf_tidx;
                            [enc setComputePipelineState:impl_->pso_post_add_pre_i8_h512_tap];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                            [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                            [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&na length:sizeof(na) atIndex:6];
                            [enc setBuffer:impl_->df_taps offset:0 atIndex:7];
                            [enc setBytes:&ti length:sizeof(ti) atIndex:8];
                            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                            pf_fused_tap = true;
                        } else {
                            [enc setComputePipelineState:(m1_is_h512 ? impl_->pso_post_add_pre_i8_h512 : ((m1_is_g256 || pf_w4a8) ? impl_->pso_post_add_pre_i8_g256 : impl_->pso_post_add_pre_i8))];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                            [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                            [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&na length:sizeof(na) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(m1_is_h512 ? 416 : 256, 1, 1)];
                        }
                    } else {
                        [enc setComputePipelineState:impl_->pso_post_add_pre];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBytes:&na length:sizeof(na) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                barrier();
                st_mark(9); // PostAddPre_FFN

                // Capture DFlash-2 tap only if not already fused into PostAddPre_FFN
                if (pf_tidx >= 0 && !pf_fused_tap) {
                    DfTapArgsHost ta{chunk, (uint32_t)pf_tidx};
                    [enc setComputePipelineState:impl_->pso_df_tap];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->df_taps offset:0 atIndex:1];
                    [enc setBytes:&ta length:sizeof(ta) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 2) + 63) / 64, (chunk + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    barrier();
                }
            }

            // 4. LM Head + softcap + argmax on last row of last chunk (BEFORE encode_df_context_update which reuses buf_act_sc!)
            if (is_last_chunk) {
                NSUInteger last_row_off = (NSUInteger)(chunk - 1) * MG_HIDDEN * 2;
                MgGemmArgs la{pf_w4a8 ? chunk : 1u, MG_VOCAB, MG_HIDDEN, 1};
                if ((m1_w4a8 || pf_w4a8) && m1_is_h512 && !out_logits) {
                    // Wave 23A: Fused M=1 LM Head + Tile-Argmax (eliminates 1.6 MB logit DRAM + 202K tanh!)
                    NSUInteger last_i8_off = (NSUInteger)(chunk - 1) * MG_HIDDEN;
                    const uint32_t gridN = (MG_VOCAB + 15u) / 16u;
                    const NSUInteger idx_off = (((NSUInteger)gridN * sizeof(float)) + 255ULL) & ~255ULL;
                    [enc setComputePipelineState:impl_->pso_w8a8_h512_lm_head_argmax_p1];
                    [enc setBuffer:impl_->buf_xnorm offset:last_i8_off atIndex:0];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:1];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:2];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.sb_offset atIndex:3];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:4];
                    [enc setBuffer:impl_->buf_sk_part offset:idx_off atIndex:5];
                    [enc setBytes:&la length:sizeof(la) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(gridN, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    uint32_t rg[2] = {1u, gridN};
                    [enc setComputePipelineState:impl_->pso_argmax_tiles_p2];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_sk_part offset:idx_off atIndex:1];
                    [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:2];
                    [enc setBytes:rg length:sizeof(rg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    if (need_df_ctx) barrier();
                } else {
                if (m1_w4a8 || pf_w4a8) {
                    NSUInteger last_i8_off = (NSUInteger)(chunk - 1) * MG_HIDDEN;
                    [enc setComputePipelineState:(m1_is_h512 ? impl_->pso_w8a8_h512_lm_head : ((m1_is_g256 || pf_w4a8) ? impl_->pso_w8a8_g256_lm_head : impl_->pso_w8a8_g128_lm_head))];
                    [enc setBuffer:impl_->buf_xnorm offset:last_i8_off atIndex:0];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:1];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:2];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.sb_offset atIndex:3];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:4];
                    [enc setBytes:&la length:sizeof(la) atIndex:5];
                } else if (impl_->lm_head.dtype == MGQ_I8_G128 || impl_->lm_head.dtype == MGQ_I8_G256 || impl_->lm_head.dtype == MGQ_Q8_G64) {
                    id<MTLComputePipelineState> lm_pso = impl_->pso_q8_lm_head;
                    if (impl_->lm_head.dtype == MGQ_I8_G128) lm_pso = impl_->pso_i8_lm_head;
                    else if (impl_->lm_head.dtype == MGQ_I8_G256) lm_pso = impl_->pso_i8_g256_lm_head;
                    [enc setComputePipelineState:lm_pso];
                    [enc setBuffer:impl_->buf_xnorm offset:last_row_off atIndex:0];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:1];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:3];
                    [enc setBytes:&la length:sizeof(la) atIndex:4];
                } else {
                    [enc setComputePipelineState:impl_->pso_lm_head_gemv];
                    [enc setBuffer:impl_->buf_xnorm offset:last_row_off atIndex:0];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:1];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:2];
                    [enc setBytes:&la length:sizeof(la) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake((MG_VOCAB + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                barrier();

                MgSoftcapArgs sa{MG_VOCAB, 1, MG_OUT_MULT, MG_SOFTCAP};
                [enc setComputePipelineState:impl_->pso_softcap_argmax];
                [enc setBuffer:impl_->buf_logits offset:0 atIndex:0];
                [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:1];
                [enc setBytes:&sa length:sizeof(sa) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (need_df_ctx) barrier();
                }
            }

            // Update DFlash-2 context KV only for chunks within final 4096 tokens
            if (need_df_ctx) {
                impl_->encode_df_context_update(enc, chunk, impl_->cur_pos);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (pf_prof && chunk >= 64u) {
                st_ms[10] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                double tot_g = 0.0; for (int i = 0; i <= 10; ++i) tot_g += st_ms[i];
                double gemm_ms = st_ms[0] + st_ms[4] + st_ms[6] + st_ms[8];
                double other_ms = tot_g - gemm_ms;
                printf("[pf_prof chunk=%u pos=%u] TotalGPU=%.1f ms | GEMMs=%.1f ms (QKV=%.1f O=%.1f GU=%.1f Down=%.1f) | NonGEMM=%.1f ms (QKRoPE=%.1f Attn=%.1f QuantO=%.1f NormA=%.1f SwiGLU=%.1f NormF=%.1f LM=%.1f)\n",
                       chunk, impl_->cur_pos, tot_g, gemm_ms, st_ms[0], st_ms[4], st_ms[6], st_ms[8],
                       other_ms, st_ms[1], st_ms[2], st_ms[3], st_ms[5], st_ms[7], st_ms[9], st_ms[10]);
            }
            if (cb.error) {
                throw std::runtime_error(std::string("Metal CB error: ") + cb.error.localizedDescription.UTF8String);
            }

            impl_->cur_pos += chunk;
            impl_->kv_tokens.insert(impl_->kv_tokens.end(), tokens.begin() + offset, tokens.begin() + offset + chunk);
            if (is_last_chunk) {
                last_tok = *(const uint32_t*)impl_->buf_out_tok.contents;
                if (out_logits) {
                    out_logits->resize(MG_VOCAB);
                    std::memcpy(out_logits->data(), impl_->buf_logits.contents, MG_VOCAB * sizeof(float));
                }
            }
        }
        offset += chunk;
    }
    return last_tok;
}

void GlimmerEngine::collect_bf16_layer_inputs(
    const std::vector<std::vector<uint32_t>>& seqs,
    const std::function<void(uint32_t layer,
                             const std::vector<uint16_t>& x_attn,
                             const std::vector<uint16_t>& x_o,
                             const std::vector<uint16_t>& x_mlp,
                             const std::vector<uint16_t>& x_down,
                             uint32_t tot_rows)>& on_layer)
{
    if (seqs.empty()) return;
    const size_t S = seqs.size();
    uint32_t max_len = 0, tot_rows = 0;
    for (const auto& sq : seqs) {
        max_len = std::max<uint32_t>(max_len, (uint32_t)sq.size());
        tot_rows += (uint32_t)sq.size();
    }
    if (max_len > impl_->max_batch) {
        throw std::runtime_error("collect_bf16_layer_inputs: seq len exceeds max_batch");
    }

    @autoreleasepool {
        id<MTLBuffer> stg_h    = [impl_->dev newBufferWithLength:(size_t)max_len * MG_HIDDEN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> stg_attn = [impl_->dev newBufferWithLength:(size_t)max_len * MG_HIDDEN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> stg_o    = [impl_->dev newBufferWithLength:(size_t)max_len * MG_Q_DIM * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> stg_mlp  = [impl_->dev newBufferWithLength:(size_t)max_len * MG_HIDDEN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> stg_down = [impl_->dev newBufferWithLength:(size_t)max_len * MG_INTERMEDIATE * 2 options:MTLResourceStorageModeShared];

        std::vector<std::vector<uint16_t>> h_states(S);
        // Step 0: Embed + initial weightless RMSNorm for each sequence
        for (size_t s = 0; s < S; ++s) {
            uint32_t chunk = (uint32_t)seqs[s].size();
            std::memcpy(impl_->buf_ids.contents, seqs[s].data(), chunk * sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
            [enc setComputePipelineState:impl_->pso_embed_norm];
            [enc setBuffer:impl_->buf_ids offset:0 atIndex:0];
            [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
            [enc setBuffer:impl_->buf_h offset:0 atIndex:2];
            [enc setBytes:&na length:sizeof(na) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:impl_->buf_h sourceOffset:0 toBuffer:stg_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
            [bl endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            h_states[s].resize((size_t)chunk * MG_HIDDEN);
            std::memcpy(h_states[s].data(), stg_h.contents, (size_t)chunk * MG_HIDDEN * 2);
        }

        std::vector<uint16_t> all_attn((size_t)tot_rows * MG_HIDDEN);
        std::vector<uint16_t> all_o((size_t)tot_rows * MG_Q_DIM);
        std::vector<uint16_t> all_mlp((size_t)tot_rows * MG_HIDDEN);
        std::vector<uint16_t> all_down((size_t)tot_rows * MG_INTERMEDIATE);
        const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);

        for (uint32_t l = 0; l < MG_LAYERS; ++l) {
            const auto& lw = impl_->layers[l];
            const auto& lk = impl_->kv[l];
            size_t row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_h.contents, h_states[s].data(), (size_t)chunk * MG_HIDDEN * 2);

                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:stg_h sourceOffset:0 toBuffer:impl_->buf_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    // input_ln -> buf_xnorm
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_rms_norm];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:lw.input_ln.buf offset:lw.input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_xnorm sourceOffset:0 toBuffer:stg_attn destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.q_proj,    impl_->buf_q,     0, chunk, MG_Q_DIM,  MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.k_proj,    impl_->buf_k,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.v_proj,    impl_->buf_v,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.attn_gate, impl_->buf_agate, 0, chunk, MG_Q_DIM,  MG_HIDDEN, false);
                    barrier();
                    MgQkRopeArgs qa{};
                    qa.rows = chunk; qa.start_pos = 0; qa.kv_stride = lk.stride;
                    qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f; qa.is_tree = 0u;
                    impl_->encode_qk_rope_kv(enc, 0, 0, 0, lk, qa);
                    barrier();
                    MgAttnArgs aa{};
                    aa.rows = chunk; aa.start_pos = 0; aa.kv_stride = lk.stride;
                    aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                    aa.splits = 1u; aa.sm_scale = sm_scale; aa.is_tree = 0u;
                    impl_->encode_attn_prefill(enc, lk, aa);
                    barrier();
                    impl_->encode_linear(enc, impl_->buf_attn, 0, lw.o_proj, impl_->buf_upd, 0, chunk, MG_HIDDEN, MG_Q_DIM, false);
                    barrier();
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                    [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_attn  sourceOffset:0 toBuffer:stg_o   destinationOffset:0 size:(size_t)chunk * MG_Q_DIM * 2];
                    [bl copyFromBuffer:impl_->buf_xnorm sourceOffset:0 toBuffer:stg_mlp destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_gate, impl_->buf_mgate, 0, chunk, MG_INTERMEDIATE, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_up,   impl_->buf_mup,   0, chunk, MG_INTERMEDIATE, MG_HIDDEN, false);
                    barrier();
                    uint32_t count4 = (chunk * MG_INTERMEDIATE) >> 2;
                    [enc setComputePipelineState:impl_->pso_swiglu];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBytes:&count4 length:sizeof(count4) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((count4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    impl_->encode_linear(enc, impl_->buf_mact, 0, lw.mlp_down, impl_->buf_upd, 0, chunk, MG_HIDDEN, MG_INTERMEDIATE, false);
                    barrier();
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                    [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_mact sourceOffset:0 toBuffer:stg_down destinationOffset:0 size:(size_t)chunk * MG_INTERMEDIATE * 2];
                    [bl copyFromBuffer:impl_->buf_h    sourceOffset:0 toBuffer:stg_h    destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                [cb commit]; [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);

                std::memcpy(all_attn.data() + row_off * MG_HIDDEN,       stg_attn.contents, (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(all_o.data()    + row_off * MG_Q_DIM,        stg_o.contents,    (size_t)chunk * MG_Q_DIM * 2);
                std::memcpy(all_mlp.data()  + row_off * MG_HIDDEN,       stg_mlp.contents,  (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(all_down.data() + row_off * MG_INTERMEDIATE, stg_down.contents, (size_t)chunk * MG_INTERMEDIATE * 2);
                std::memcpy(h_states[s].data(),                          stg_h.contents,    (size_t)chunk * MG_HIDDEN * 2);
                row_off += chunk;
            }
            on_layer(l, all_attn, all_o, all_mlp, all_down, tot_rows);
        }
    }
}

void GlimmerEngine::collect_dual_layer_inputs(
    const std::vector<std::vector<uint32_t>>& seqs,
    const DualLayerCalibCallbacks& cb_hooks)
{
    @autoreleasepool {
        const size_t S = seqs.size();
        if (S == 0) return;
        uint32_t max_len = 0, tot_rows = 0;
        for (const auto& sq : seqs) {
            max_len = std::max(max_len, (uint32_t)sq.size());
            tot_rows += (uint32_t)sq.size();
        }
        auto mk_sh = [&](size_t sz) {
            return [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        };
        id<MTLBuffer> stg_h    = mk_sh((size_t)max_len * MG_HIDDEN * 2);
        id<MTLBuffer> stg_attn = mk_sh((size_t)max_len * MG_HIDDEN * 2);
        id<MTLBuffer> stg_o    = mk_sh((size_t)max_len * MG_Q_DIM * 2);
        id<MTLBuffer> stg_mlp  = mk_sh((size_t)max_len * MG_HIDDEN * 2);
        id<MTLBuffer> stg_down = mk_sh((size_t)max_len * MG_INTERMEDIATE * 2);

        // Reusable shared Metal weight/scale buffers for exact quantized W4A8/W8A8 H512 propagation
        id<MTLBuffer> w_a  = mk_sh(144ULL * 1024ULL * 1024ULL);
        id<MTLBuffer> w_b  = mk_sh(144ULL * 1024ULL * 1024ULL);
        id<MTLBuffer> w_c  = mk_sh(16ULL  * 1024ULL * 1024ULL);
        id<MTLBuffer> w_d  = mk_sh(16ULL  * 1024ULL * 1024ULL);
        id<MTLBuffer> sc_a = mk_sh(128ULL * 1024ULL);
        id<MTLBuffer> sc_b = mk_sh(128ULL * 1024ULL);
        id<MTLBuffer> sc_c = mk_sh(128ULL * 1024ULL);
        id<MTLBuffer> sc_d = mk_sh(128ULL * 1024ULL);

        auto upload_slice = [&](const QuantTensorSlice& sl, id<MTLBuffer> wb, id<MTLBuffer> sb) {
            size_t wb_len = (sl.dtype == MGQ_I4_H512)
                ? ((size_t)sl.rows * (sl.cols / 2))
                : ((size_t)sl.rows * sl.cols);
            std::memcpy(wb.contents, sl.data, wb_len);
            std::memcpy(sb.contents, sl.scales, (size_t)sl.rows * sizeof(float));
        };
        auto encode_q_lin = [&](id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> x_i8, id<MTLBuffer> x_sc,
                                const QuantTensorSlice& sl, id<MTLBuffer> wb, id<MTLBuffer> sb,
                                id<MTLBuffer> y_bf16, uint32_t M) {
            MgGemmArgs ga{M, sl.rows, sl.cols, 1u};
            bool is_i8 = (sl.dtype == MGQ_I8_H512);
            [enc setComputePipelineState:(is_i8 ? impl_->pso_w8a8_h512_pf_64x64_sg2 : impl_->pso_w4a8_h512_pf_64x64_sg2)];
            [enc setBuffer:x_i8 offset:0 atIndex:0];
            [enc setBuffer:x_sc offset:0 atIndex:1];
            [enc setBuffer:wb offset:0 atIndex:2];
            [enc setBuffer:sb offset:0 atIndex:3];
            [enc setBuffer:y_bf16 offset:0 atIndex:4];
            [enc setBytes:&ga length:sizeof(ga) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((sl.rows + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        };

        // 0. Embed + weightless RMSNorm for all sequences -> h_bf16[s] & h_q[s]
        std::vector<std::vector<uint16_t>> h_bf16(S), h_q(S);
        for (size_t s = 0; s < S; ++s) {
            uint32_t chunk = (uint32_t)seqs[s].size();
            std::memcpy(impl_->buf_ids.contents, seqs[s].data(), chunk * sizeof(uint32_t));
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
            [enc setComputePipelineState:impl_->pso_embed_norm];
            [enc setBuffer:impl_->buf_ids offset:0 atIndex:0];
            [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
            [enc setBuffer:impl_->buf_h offset:0 atIndex:2];
            [enc setBytes:&na length:sizeof(na) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:impl_->buf_h sourceOffset:0 toBuffer:stg_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
            [bl endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            h_bf16[s].resize((size_t)chunk * MG_HIDDEN);
            std::memcpy(h_bf16[s].data(), stg_h.contents, (size_t)chunk * MG_HIDDEN * 2);
            h_q[s] = h_bf16[s];
        }

        std::vector<uint16_t> all_attn_bf((size_t)tot_rows * MG_HIDDEN);
        std::vector<uint16_t> all_o_bf((size_t)tot_rows * MG_Q_DIM);
        std::vector<uint16_t> all_mlp_bf((size_t)tot_rows * MG_HIDDEN);
        std::vector<uint16_t> all_down_bf((size_t)tot_rows * MG_INTERMEDIATE);

        std::vector<uint16_t> all_attn_q((size_t)tot_rows * MG_HIDDEN);
        std::vector<uint16_t> all_o_q((size_t)tot_rows * MG_Q_DIM);
        std::vector<uint16_t> all_mlp_q((size_t)tot_rows * MG_HIDDEN);
        std::vector<uint16_t> all_down_q((size_t)tot_rows * MG_INTERMEDIATE);

        const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);

        for (uint32_t l = 0; l < MG_LAYERS; ++l) {
            const auto& lw = impl_->layers[l];
            const auto& lk = impl_->kv[l];

            // --- PASS 1: Exact BF16 forward for layer l (collects all 4 BF16 inputs + updates h_bf16) ---
            size_t row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_h.contents, h_bf16[s].data(), (size_t)chunk * MG_HIDDEN * 2);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:stg_h sourceOffset:0 toBuffer:impl_->buf_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_rms_norm];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:lw.input_ln.buf offset:lw.input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_xnorm sourceOffset:0 toBuffer:stg_attn destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.q_proj,    impl_->buf_q,     0, chunk, MG_Q_DIM,  MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.k_proj,    impl_->buf_k,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.v_proj,    impl_->buf_v,     0, chunk, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.attn_gate, impl_->buf_agate, 0, chunk, MG_Q_DIM,  MG_HIDDEN, false);
                    barrier();
                    MgQkRopeArgs qa{};
                    qa.rows = chunk; qa.start_pos = 0; qa.kv_stride = lk.stride;
                    qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f; qa.is_tree = 0u;
                    impl_->encode_qk_rope_kv(enc, 0, 0, 0, lk, qa);
                    barrier();
                    MgAttnArgs aa{};
                    aa.rows = chunk; aa.start_pos = 0; aa.kv_stride = lk.stride;
                    aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                    aa.splits = 1u; aa.sm_scale = sm_scale; aa.is_tree = 0u;
                    impl_->encode_attn_prefill(enc, lk, aa);
                    barrier();
                    impl_->encode_linear(enc, impl_->buf_attn, 0, lw.o_proj, impl_->buf_upd, 0, chunk, MG_HIDDEN, MG_Q_DIM, false);
                    barrier();
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                    [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_attn  sourceOffset:0 toBuffer:stg_o   destinationOffset:0 size:(size_t)chunk * MG_Q_DIM * 2];
                    [bl copyFromBuffer:impl_->buf_xnorm sourceOffset:0 toBuffer:stg_mlp destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_gate, impl_->buf_mgate, 0, chunk, MG_INTERMEDIATE, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_up,   impl_->buf_mup,   0, chunk, MG_INTERMEDIATE, MG_HIDDEN, false);
                    barrier();
                    uint32_t count4 = (chunk * MG_INTERMEDIATE) >> 2;
                    [enc setComputePipelineState:impl_->pso_swiglu];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBytes:&count4 length:sizeof(count4) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((count4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                    impl_->encode_linear(enc, impl_->buf_mact, 0, lw.mlp_down, impl_->buf_upd, 0, chunk, MG_HIDDEN, MG_INTERMEDIATE, false);
                    barrier();
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                    [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_mact sourceOffset:0 toBuffer:stg_down destinationOffset:0 size:(size_t)chunk * MG_INTERMEDIATE * 2];
                    [bl copyFromBuffer:impl_->buf_h    sourceOffset:0 toBuffer:stg_h    destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                [cb commit]; [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(cb.error.localizedDescription.UTF8String);

                std::memcpy(all_attn_bf.data() + row_off * MG_HIDDEN,       stg_attn.contents, (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(all_o_bf.data()    + row_off * MG_Q_DIM,        stg_o.contents,    (size_t)chunk * MG_Q_DIM * 2);
                std::memcpy(all_mlp_bf.data()  + row_off * MG_HIDDEN,       stg_mlp.contents,  (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(all_down_bf.data() + row_off * MG_INTERMEDIATE, stg_down.contents, (size_t)chunk * MG_INTERMEDIATE * 2);
                std::memcpy(h_bf16[s].data(),                               stg_h.contents,    (size_t)chunk * MG_HIDDEN * 2);
                row_off += chunk;
            }

            // --- PASS 2A: Quantized Attention Q/G/K/V ---
            row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_h.contents, h_q[s].data(), (size_t)chunk * MG_HIDDEN * 2);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:stg_h sourceOffset:0 toBuffer:impl_->buf_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2]; [bl endEncoding]; }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_rms_norm];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:lw.input_ln.buf offset:lw.input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:impl_->buf_xnorm sourceOffset:0 toBuffer:stg_attn destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2]; [bl endEncoding]; }
                [cb commit]; [cb waitUntilCompleted];
                std::memcpy(all_attn_q.data() + row_off * MG_HIDDEN, stg_attn.contents, (size_t)chunk * MG_HIDDEN * 2);
                row_off += chunk;
            }

            QuantTensorSlice q_sl{}, g_sl{}, k_sl{}, v_sl{};
            cb_hooks.on_attn_qkv(l, all_attn_bf, all_attn_q, tot_rows, q_sl, g_sl, k_sl, v_sl);
            upload_slice(q_sl, w_a, sc_a); upload_slice(g_sl, w_b, sc_b);
            upload_slice(k_sl, w_c, sc_c); upload_slice(v_sl, w_d, sc_d);

            row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_attn.contents, all_attn_q.data() + row_off * MG_HIDDEN, (size_t)chunk * MG_HIDDEN * 2);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:stg_attn sourceOffset:0 toBuffer:impl_->buf_upd destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2]; [bl endEncoding]; }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    uint32_t dr[2] = {MG_HIDDEN, chunk};
                    [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                    [enc setBytes:dr length:sizeof(dr) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    barrier();
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, q_sl, w_a, sc_a, impl_->buf_q,     chunk);
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, g_sl, w_b, sc_b, impl_->buf_agate, chunk);
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, k_sl, w_c, sc_c, impl_->buf_k,     chunk);
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, v_sl, w_d, sc_d, impl_->buf_v,     chunk);
                    barrier();
                    MgQkRopeArgs qa{};
                    qa.rows = chunk; qa.start_pos = 0; qa.kv_stride = lk.stride;
                    qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f; qa.is_tree = 0u;
                    impl_->encode_qk_rope_kv(enc, 0, 0, 0, lk, qa);
                    barrier();
                    MgAttnArgs aa{};
                    aa.rows = chunk; aa.start_pos = 0; aa.kv_stride = lk.stride;
                    aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                    aa.splits = 1u; aa.sm_scale = sm_scale; aa.is_tree = 0u;
                    impl_->encode_attn_prefill(enc, lk, aa);
                    [enc endEncoding];
                }
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:impl_->buf_attn sourceOffset:0 toBuffer:stg_o destinationOffset:0 size:(size_t)chunk * MG_Q_DIM * 2]; [bl endEncoding]; }
                [cb commit]; [cb waitUntilCompleted];
                std::memcpy(all_o_q.data() + row_off * MG_Q_DIM, stg_o.contents, (size_t)chunk * MG_Q_DIM * 2);
                row_off += chunk;
            }

            // --- PASS 2B: Quantized O_proj -> h_q (post-attn) + all_mlp_q ---
            QuantTensorSlice o_sl{};
            cb_hooks.on_attn_o(l, all_o_bf, all_o_q, tot_rows, o_sl);
            upload_slice(o_sl, w_a, sc_a);

            row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_h.contents, h_q[s].data(), (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(stg_o.contents, all_o_q.data() + row_off * MG_Q_DIM, (size_t)chunk * MG_Q_DIM * 2);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:stg_h sourceOffset:0 toBuffer:impl_->buf_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl copyFromBuffer:stg_o sourceOffset:0 toBuffer:impl_->buf_attn destinationOffset:0 size:(size_t)chunk * MG_Q_DIM * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    uint32_t dr[2] = {MG_Q_DIM, chunk};
                    [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                    [enc setBytes:dr length:sizeof(dr) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    barrier();
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, o_sl, w_a, sc_a, impl_->buf_upd, chunk);
                    barrier();
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                    [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:impl_->buf_h     sourceOffset:0 toBuffer:stg_h   destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl copyFromBuffer:impl_->buf_xnorm sourceOffset:0 toBuffer:stg_mlp destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl endEncoding];
                }
                [cb commit]; [cb waitUntilCompleted];
                std::memcpy(h_q[s].data(), stg_h.contents, (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(all_mlp_q.data() + row_off * MG_HIDDEN, stg_mlp.contents, (size_t)chunk * MG_HIDDEN * 2);
                row_off += chunk;
            }

            // --- PASS 2C: Quantized MLP Gate + Up -> SwiGLU -> all_down_q ---
            QuantTensorSlice mg_sl{}, mu_sl{};
            cb_hooks.on_mlp_gu(l, all_mlp_bf, all_mlp_q, tot_rows, mg_sl, mu_sl);
            upload_slice(mg_sl, w_a, sc_a); upload_slice(mu_sl, w_b, sc_b);

            row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_mlp.contents, all_mlp_q.data() + row_off * MG_HIDDEN, (size_t)chunk * MG_HIDDEN * 2);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:stg_mlp sourceOffset:0 toBuffer:impl_->buf_upd destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2]; [bl endEncoding]; }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    uint32_t dr[2] = {MG_HIDDEN, chunk};
                    [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                    [enc setBytes:dr length:sizeof(dr) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    barrier();
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, mg_sl, w_a, sc_a, impl_->buf_mgate, chunk);
                    encode_q_lin(enc, impl_->buf_xnorm, impl_->buf_act_sc, mu_sl, w_b, sc_b, impl_->buf_mup,   chunk);
                    barrier();
                    uint32_t count4 = (chunk * MG_INTERMEDIATE) >> 2;
                    [enc setComputePipelineState:impl_->pso_swiglu];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBytes:&count4 length:sizeof(count4) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((count4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:impl_->buf_mact sourceOffset:0 toBuffer:stg_down destinationOffset:0 size:(size_t)chunk * MG_INTERMEDIATE * 2]; [bl endEncoding]; }
                [cb commit]; [cb waitUntilCompleted];
                std::memcpy(all_down_q.data() + row_off * MG_INTERMEDIATE, stg_down.contents, (size_t)chunk * MG_INTERMEDIATE * 2);
                row_off += chunk;
            }

            // --- PASS 2D: Quantized MLP Down -> h_q (layer l+1 input!) ---
            QuantTensorSlice md_sl{};
            cb_hooks.on_mlp_down(l, all_down_bf, all_down_q, tot_rows, md_sl);
            upload_slice(md_sl, w_a, sc_a);

            row_off = 0;
            for (size_t s = 0; s < S; ++s) {
                uint32_t chunk = (uint32_t)seqs[s].size();
                std::memcpy(stg_h.contents, h_q[s].data(), (size_t)chunk * MG_HIDDEN * 2);
                std::memcpy(stg_down.contents, all_down_q.data() + row_off * MG_INTERMEDIATE, (size_t)chunk * MG_INTERMEDIATE * 2);
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                {
                    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                    [bl copyFromBuffer:stg_h    sourceOffset:0 toBuffer:impl_->buf_h    destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2];
                    [bl copyFromBuffer:stg_down sourceOffset:0 toBuffer:impl_->buf_mact destinationOffset:0 size:(size_t)chunk * MG_INTERMEDIATE * 2];
                    [bl endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                    uint32_t dr[2] = {MG_INTERMEDIATE, chunk};
                    [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                    [enc setBytes:dr length:sizeof(dr) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    barrier();
                    encode_q_lin(enc, impl_->buf_mgate, impl_->buf_act_sc, md_sl, w_a, sc_a, impl_->buf_upd, chunk);
                    barrier();
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                    [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                { id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder]; [bl copyFromBuffer:impl_->buf_h sourceOffset:0 toBuffer:stg_h destinationOffset:0 size:(size_t)chunk * MG_HIDDEN * 2]; [bl endEncoding]; }
                [cb commit]; [cb waitUntilCompleted];
                std::memcpy(h_q[s].data(), stg_h.contents, (size_t)chunk * MG_HIDDEN * 2);
                row_off += chunk;
            }
        }
    }
}

std::vector<uint32_t> GlimmerEngine::generate_greedy(
    const std::vector<uint32_t>& prompt_tokens,
    int max_new_tokens,
    GenStats* stats,
    bool ignore_eos,
    const std::function<void(const uint32_t*, size_t)>& on_tokens,
    bool reuse_prefix,
    SampleParams sample)
{
    std::vector<uint32_t> out;
    if (prompt_tokens.empty() || max_new_tokens <= 0) return out;
    out.reserve((size_t)max_new_tokens);

    const bool do_sample = (sample.temperature > 1e-5f);
    const int eff_topk = std::clamp(sample.top_k, 1, 64);
    const float eff_topp = std::clamp(sample.top_p, 1e-4f, 1.0f);
    auto splitmix64 = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    auto sample_top64 = [&](const float* vals, const uint32_t* ids, uint64_t pos_key) -> uint32_t {
        float probs[64];
        float inv_t = 1.0f / sample.temperature;
        float mx = vals[0];
        double sum = 0.0;
        for (int i = 0; i < eff_topk; ++i) {
            probs[i] = std::exp((vals[i] - mx) * inv_t);
            sum += probs[i];
        }
        double inv_s = 1.0 / std::max(sum, 1e-30);
        double cum = 0.0;
        int cut = eff_topk;
        for (int i = 0; i < eff_topk; ++i) {
            probs[i] = (float)(probs[i] * inv_s);
            cum += probs[i];
            if (cum >= eff_topp) { cut = i + 1; break; }
        }
        double csum = 0.0;
        for (int i = 0; i < cut; ++i) csum += probs[i];
        double u = (double)(splitmix64(sample.seed ^ (pos_key * 0x9e3779b97f4a7c15ULL)) >> 11) * (1.0 / (double)(1ULL << 53));
        double acc = 0.0;
        for (int i = 0; i < cut; ++i) {
            acc += probs[i] / std::max(csum, 1e-30);
            if (u < acc) return ids[i];
        }
        return ids[cut - 1];
    };
    auto sample_full_logits = [&](const std::vector<float>& logits, uint64_t pos_key) -> uint32_t {
        std::pair<float, uint32_t> top[64];
        int cnt = 0;
        for (uint32_t v = 0; v < (uint32_t)logits.size(); ++v) {
            float val = logits[v];
            if (cnt < eff_topk) {
                top[cnt++] = {val, v};
                if (cnt == eff_topk) std::sort(top, top + cnt, [](auto& a, auto& b){ return a.first > b.first || (a.first == b.first && a.second < b.second); });
            } else if (val > top[eff_topk - 1].first) {
                int j = eff_topk - 1;
                while (j > 0 && (val > top[j - 1].first || (val == top[j - 1].first && v < top[j - 1].second))) { top[j] = top[j - 1]; --j; }
                top[j] = {val, v};
            }
        }
        float vals[64]; uint32_t ids[64];
        for (int i = 0; i < cnt; ++i) { vals[i] = top[i].first; ids[i] = top[i].second; }
        return sample_top64(vals, ids, pos_key);
    };

    auto t0 = std::chrono::steady_clock::now();
    uint32_t cached_lcp = 0;
    if (reuse_prefix && !impl_->kv_tokens.empty() && impl_->cur_pos == impl_->kv_tokens.size()) {
        size_t max_lcp = std::min(impl_->kv_tokens.size(), prompt_tokens.size() - 1);
        while (cached_lcp < max_lcp && impl_->kv_tokens[cached_lcp] == prompt_tokens[cached_lcp]) {
            ++cached_lcp;
        }
        // Safe rollback inside 4096-slot sliding & DFlash-2 rings (W=2048 -> rollback <= 2000 preserves 100% window!)
        if (cached_lcp > 0 && (impl_->cur_pos - cached_lcp) <= 2000u) {
            impl_->cur_pos = cached_lcp;
            impl_->kv_tokens.resize(cached_lcp);
        } else {
            cached_lcp = 0;
            reset();
        }
    } else {
        reset();
    }

    uint32_t tok = 0;
    std::vector<float> first_logits;
    if (cached_lcp > 0) {
        std::vector<uint32_t> suffix(prompt_tokens.begin() + cached_lcp, prompt_tokens.end());
        tok = forward_tokens(suffix, do_sample ? &first_logits : nullptr);
    } else {
        tok = forward_tokens(prompt_tokens, do_sample ? &first_logits : nullptr);
    }
    if (do_sample) tok = sample_full_logits(first_logits, (uint64_t)prompt_tokens.size());
    auto t1 = std::chrono::steady_clock::now();
    out.push_back(tok);
    if (on_tokens) on_tokens(&tok, 1);

    double ttft_s = std::chrono::duration<double>(t1 - t0).count();
    auto td0 = std::chrono::steady_clock::now();
    int spec_steps = 0;
    double tot_verify_ms = 0.0, tot_draft_ms = 0.0;

    if (impl_->has_drafter && (impl_->lm_head.dtype == MGQ_I8_G128 || impl_->lm_head.dtype == MGQ_I8_G256 || impl_->lm_head.dtype == MGQ_I8_H512 || impl_->lm_head.dtype == MGQ_Q8_G64)) {
        // Wave 6: 100% Lossless 15-Node Adaptive DFlash-2 Branching Tree + Hybrid Prompt-Copy Fast-Path!
        std::vector<uint32_t> history;
        history.reserve(prompt_tokens.size() + (size_t)max_new_tokens + 16);
        history.insert(history.end(), prompt_tokens.begin(), prompt_tokens.end());
        history.push_back(tok);

        // Smart 10-gram -> 8-gram Prompt-Copy: enters copy mode ONLY on 10-gram match inside prompt
        // (zero false triggers on 16K generative code!), then allows 8-gram while copy_streak >= 1!
        std::unordered_map<uint64_t, uint32_t> ngram8, ngram10;
        ngram8.reserve(8192); ngram10.reserve(8192);
        auto hash_n = [](const uint32_t* p, int n) -> uint64_t {
            static constexpr uint64_t M[10] = {
                0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0x517CC1B727220A95ULL,
                0x2545F4914F6CDD1DULL, 0xD6E8FEB86659FD93ULL, 0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL,
                0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL
            };
            uint64_t h = 0;
            for (int k = 0; k < n; ++k) h ^= (uint64_t)p[k] * M[k];
            return h ^ (h >> 33);
        };
        const size_t prompt_len = prompt_tokens.size();
        // Index ONLY prompt tokens (prevents false self-repetition matches inside generated functions!)
        for (size_t i = 7; i + 1 < prompt_len; ++i) ngram8[hash_n(&history[i - 7], 8)] = (uint32_t)i;
        for (size_t i = 9; i + 1 < prompt_len; ++i) ngram10[hash_n(&history[i - 9], 10)] = (uint32_t)i;
        auto index_up_to = [&](size_t, size_t) {};

        int copy_streak = 0;
        auto try_prompt_copy = [&](uint32_t anchor_tok, MgTreeOut& out_tree) -> bool {
            if (prompt_len < 180) return false;
            const size_t H = history.size();
            uint32_t p = 0;
            bool hit = false;
            if (H >= 10) {
                auto it10 = ngram10.find(hash_n(&history[H - 10], 10));
                if (it10 != ngram10.end()) {
                    uint32_t cand = it10->second;
                    if (cand >= 9 && cand + 15 < prompt_len) {
                        hit = true;
                        for (int k = 0; k < 10; ++k) if (history[cand - 9 + k] != history[H - 10 + k]) { hit = false; break; }
                        if (hit) p = cand;
                    }
                }
            }
            if (!hit && copy_streak >= 1 && H >= 8) {
                auto it8 = ngram8.find(hash_n(&history[H - 8], 8));
                if (it8 != ngram8.end()) {
                    uint32_t cand = it8->second;
                    if (cand >= 7 && cand + 15 < prompt_len) {
                        hit = true;
                        for (int k = 0; k < 8; ++k) if (history[cand - 7 + k] != history[H - 8 + k]) { hit = false; break; }
                        if (hit) p = cand;
                    }
                }
            }
            if (!hit) return false;

            out_tree.tokens[0] = anchor_tok;
            out_tree.parent[0] = 0xffffffffu;
            out_tree.depth[0] = 0u;
            out_tree.anc_mask[0] = 1u;
            out_tree.n_nodes = 16u;
            for (uint32_t k = 1; k < 16; ++k) {
                out_tree.tokens[k] = history[p + k];
                out_tree.parent[k] = k - 1u;
                out_tree.depth[k] = k;
                out_tree.anc_mask[k] = (1ULL << (k + 1u)) - 1ULL;
            }
            return true;
        };

        uint32_t anchor = tok;
        MgTreeOut tree{};
        int copy_cooldown = 0;
        bool last_was_copy = false;
        int copy_steps = 0;

        static const int env_wide_mode = getenv("MG_WIDE32") ? atoi(getenv("MG_WIDE32")) : -1;
        const bool is_h512 = (impl_->layers[0].q_proj.dtype == MGQ_I4_H512 || impl_->layers[0].q_proj.dtype == MGQ_I8_H512);
        const bool always_wide64 = (env_wide_mode == 3) && is_h512;
        const bool always_wide32 = always_wide64 || (env_wide_mode == 2) || (env_wide_mode < 0 && is_h512);
        const uint32_t env_max_nodes = always_wide64 ? 64u : ((always_wide32 || env_wide_mode == 1) ? 32u : 16u);
        const bool q_g256 = (impl_->layers[0].q_proj.dtype == MGQ_I4_G256);
        const bool o_g256 = (impl_->layers[0].o_proj.dtype == MGQ_I4_G256);
        const bool m_g256 = (impl_->layers[0].mlp_gate.dtype == MGQ_I4_G256);
        const bool d_g256 = (impl_->layers[0].mlp_down.dtype == MGQ_I4_G256);
        const bool use_w4a8 = (
            (impl_->layers[0].mlp_gate.dtype == MGQ_I4_G128 || m_g256 || is_h512) &&
            (impl_->layers[0].k_proj.dtype == MGQ_I8_G128 || impl_->layers[0].k_proj.dtype == MGQ_I8_G256 || impl_->layers[0].k_proj.dtype == MGQ_I8_H512) &&
            (impl_->lm_head.dtype == MGQ_I8_G128 || impl_->lm_head.dtype == MGQ_I8_G256 || impl_->lm_head.dtype == MGQ_I8_H512));
        const bool hybrid_od = false;
        // Zero-Bubble Draft->Verify GPU Pipelining: Verify CB reads df_out_tree directly on GPU!
        // Eliminates the inter-CB waitUntilCompleted & hides ~0.6 ms Verify CPU encoding behind Draft GPU!
        // Works for BOTH classic 16-node AND always_wide32 (since chunk is deterministically 32 on draft, 16 on copy)!
        const bool gpu_pipe = ((always_wide32 || env_max_nodes == 16u) && use_w4a8);

        const uint32_t tree_arg = (env_max_nodes | (always_wide32 ? 0x100u : 0u)) | (do_sample ? ((uint32_t)std::clamp((int)std::lrintf(sample.temperature * 100.0f), 1, 500) << 16) : 0u);
        id<MTLCommandBuffer> pending_draft_cb = nil;
        // Initial draft (Prompt-Copy if strong match, else DFlash-2 Adaptive Tree)
        if (try_prompt_copy(anchor, tree)) {
            if (gpu_pipe) std::memcpy(impl_->df_out_tree.contents, &tree, sizeof(MgTreeOut));
            last_was_copy = true;
            ++copy_steps;
        } else {
            @autoreleasepool {
                auto td_a = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                impl_->encode_df_draft_block(enc, anchor, impl_->cur_pos, nullptr, nullptr, nil, tree_arg);
                [enc endEncoding];
                if (gpu_pipe) {
                    [cb encodeSignalEvent:impl_->pipe_event value:++impl_->pipe_val];
                }
                [cb commit];
                if (gpu_pipe) {
                    pending_draft_cb = cb;
                } else {
                    [cb waitUntilCompleted];
                    std::memcpy(&tree, impl_->df_out_tree.contents, sizeof(MgTreeOut));
                }
                tot_draft_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - td_a).count() * 1000.0;
            }
            last_was_copy = false;
        }

        int wide_steps = 0;
        double tot_verify_gpu_ms = 0.0, tot_draft_gpu_ms = 0.0;
        while ((int)out.size() < max_new_tokens) {
            if (!ignore_eos && (anchor == 200001u || anchor == 200008u)) break;
            uint32_t pos0 = impl_->cur_pos;
            const uint32_t chunk = always_wide64 ? (last_was_copy ? 16u : 64u) : (always_wide32 ? (last_was_copy ? 16u : 32u) : ((!gpu_pipe && tree.n_nodes == 32u) ? 32u : 16u));
            if (chunk >= 32u) ++wide_steps;

            uint32_t preds[64];
            @autoreleasepool {
                auto tv_a = std::chrono::steady_clock::now();
                if (!gpu_pipe) std::memcpy(impl_->buf_ids.contents, tree.tokens, chunk * sizeof(uint32_t));
                id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
                if (gpu_pipe && pending_draft_cb != nil) {
                    [cb encodeWaitForEvent:impl_->pipe_event value:impl_->pipe_val];
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
                static const bool v_prof_en = getenv("MG_VERIFY_PROFILE") && atoi(getenv("MG_VERIFY_PROFILE")) != 0;
                const bool v_prof = v_prof_en && (spec_steps == 5);
                double vp_ms[12] = {};
                auto vp_mark = [&](int idx) {
                    if (!v_prof) return;
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    vp_ms[idx] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    cb = [impl_->queue commandBufferWithUnretainedReferences];
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                };

                const bool is32 = (chunk == 32u);

                // Embed + L0 norm (Zero-Barrier I8_G128 / I8_G256 quant when W4A8/W8A8 NAX is active!)
                {
                    MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_embed_norm];
                    [enc setBuffer:(gpu_pipe ? impl_->df_out_tree : impl_->buf_ids) offset:0 atIndex:0];
                    [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    if (use_w4a8) {
                        [enc setComputePipelineState:(is_h512 ? impl_->pso_rms_norm_i8_h512 : (q_g256 ? impl_->pso_rms_norm_i8_g256 : impl_->pso_rms_norm_i8))];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                        [enc setBytes:&na length:sizeof(na) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(is_h512 ? 416 : 256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:impl_->pso_rms_norm];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                        [enc setBytes:&na length:sizeof(na) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    barrier();
                }

                // 52 layers: Native Hardware W4A8 / W8A8 NAX for M=16!
                // Optimal Split-K: exact 13 groups/TG sweet spot (mlp_sk=2 for G256/H512, 4 for G128; down_sk=4 for H512, 8 for G256, 16 for G128)
                const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);
                const bool use_p16 = false;
                const NSUInteger elem_sz = 4ULL;
                static const uint32_t env_qsk = getenv("MG_H512_QS") ? (uint32_t)std::max(1, atoi(getenv("MG_H512_QS"))) : 4u;
                static const uint32_t env_osk = getenv("MG_H512_OS") ? (uint32_t)std::max(1, atoi(getenv("MG_H512_OS"))) : 4u;
                static const uint32_t env_msk = getenv("MG_H512_MS") ? (uint32_t)std::max(1, atoi(getenv("MG_H512_MS"))) : 1u;
                static const uint32_t env_dsk = getenv("MG_H512_DSK") ? (uint32_t)std::max(1, atoi(getenv("MG_H512_DSK"))) : 4u;
                static const bool env_par_sw = getenv("MG_PAR_SWIGLU") && atoi(getenv("MG_PAR_SWIGLU")) != 0;
                const uint32_t q_sk  = is_h512 ? env_qsk : 4u;
                const uint32_t kv_sk = 8u;
                const uint32_t o_sk  = is_h512 ? env_osk : 4u;
                const NSUInteger kQPartBytes   = (NSUInteger)q_sk  * chunk * MG_Q_DIM * elem_sz;
                const NSUInteger kKvPartBytes  = (NSUInteger)kv_sk * chunk * MG_KV_DIM * elem_sz;
                const uint32_t mlp_sk = use_w4a8 ? (is_h512 ? env_msk : (m_g256 ? 2u : 4u)) : 8u;
                const NSUInteger kMlpPartBytes = (NSUInteger)mlp_sk * chunk * MG_INTERMEDIATE * elem_sz;
                for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                    const auto& lw = impl_->layers[l];
                    const auto& lk = impl_->kv[l];

                    if (use_w4a8) {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.q_proj,    0,                              chunk, MG_Q_DIM,  MG_HIDDEN, q_sk);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.attn_gate, kQPartBytes,                    chunk, MG_Q_DIM,  MG_HIDDEN, q_sk);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.k_proj,    2 * kQPartBytes,                chunk, MG_KV_DIM, MG_HIDDEN, kv_sk);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.v_proj,    2 * kQPartBytes + kKvPartBytes, chunk, MG_KV_DIM, MG_HIDDEN, kv_sk);
                        barrier();
                        vp_mark(0); // QKV GEMMs
                        // Wave 13: Fused Split-K Reduce(Q/K/V) + QK-Norm + RoPE + KV write CONCURRENTLY with Gate reduce!
                        // Eliminates 156 reduce_bf16 dispatches + 52 MTLBarriers!
                        impl_->encode_sk_reduce_bf16(enc, kQPartBytes, impl_->buf_agate, 0, MG_Q_DIM, MG_HIDDEN, q_sk, false, chunk);
                        {
                            MgQkRopeArgs qa{};
                            qa.rows = chunk; qa.start_pos = pos0; qa.kv_stride = lk.stride;
                            qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f;
                            qa.is_tree = (gpu_pipe ? 3u : 1u) | (q_sk << 8) | (kv_sk << 16);
                            if (!gpu_pipe) for (uint32_t ti = 0; ti < chunk; ++ti) qa.tree_depth[ti] = tree.depth[ti];
                            if (lk.is_i8) {
                                [enc setComputePipelineState:impl_->pso_sk_qk_rope_kv_i8];
                                [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                                [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes atIndex:1];
                                [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes + kKvPartBytes atIndex:2];
                                [enc setBuffer:impl_->buf_q offset:0 atIndex:3];
                                [enc setBuffer:lk.k offset:0 atIndex:4];
                                [enc setBuffer:lk.v offset:0 atIndex:5];
                                [enc setBuffer:lk.ks offset:0 atIndex:6];
                                [enc setBuffer:lk.vs offset:0 atIndex:7];
                                [enc setBytes:&qa length:sizeof(qa) atIndex:8];
                                [enc setBuffer:impl_->df_out_tree offset:0 atIndex:9];
                            } else {
                                [enc setComputePipelineState:impl_->pso_sk_qk_rope_kv];
                                [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                                [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes atIndex:1];
                                [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes + kKvPartBytes atIndex:2];
                                [enc setBuffer:impl_->buf_q offset:0 atIndex:3];
                                [enc setBuffer:lk.k offset:0 atIndex:4];
                                [enc setBuffer:lk.v offset:0 atIndex:5];
                                [enc setBytes:&qa length:sizeof(qa) atIndex:6];
                                [enc setBuffer:impl_->df_out_tree offset:0 atIndex:7];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS + MG_KV_HEADS, chunk, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        barrier();
                        vp_mark(1); // QKRoPE+GateRed
                    } else if (!is32) {
                        impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, lw.q_proj,    0,                              MG_Q_DIM,  MG_HIDDEN, 4u, use_p16);
                        impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, lw.attn_gate, kQPartBytes,                    MG_Q_DIM,  MG_HIDDEN, 4u, use_p16);
                        impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, lw.k_proj,    2 * kQPartBytes,                MG_KV_DIM, MG_HIDDEN, 8u, use_p16);
                        impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, lw.v_proj,    2 * kQPartBytes + kKvPartBytes, MG_KV_DIM, MG_HIDDEN, 8u, use_p16);
                        barrier();
                        impl_->encode_sk_reduce_bf16(enc, 0,                              impl_->buf_q,     0, MG_Q_DIM,  MG_HIDDEN, 4u, use_p16);
                        impl_->encode_sk_reduce_bf16(enc, kQPartBytes,                    impl_->buf_agate, 0, MG_Q_DIM,  MG_HIDDEN, 4u, use_p16);
                        impl_->encode_sk_reduce_bf16(enc, 2 * kQPartBytes,                impl_->buf_k,     0, MG_KV_DIM, MG_HIDDEN, 8u, use_p16);
                        impl_->encode_sk_reduce_bf16(enc, 2 * kQPartBytes + kKvPartBytes, impl_->buf_v,     0, MG_KV_DIM, MG_HIDDEN, 8u, use_p16);
                        barrier();
                    } else {
                        MgGemmArgs qa_g{32u, MG_Q_DIM, MG_HIDDEN, 4u}, kva{32u, MG_KV_DIM, MG_HIDDEN, 8u};
                        [enc setComputePipelineState:impl_->pso_i4_nax_32x32_sk];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:lw.q_proj.buf offset:lw.q_proj.offset atIndex:1];
                        [enc setBuffer:lw.q_proj.buf offset:lw.q_proj.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                        [enc setBytes:&qa_g length:sizeof(qa_g) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_Q_DIM + 31) / 32, 1, 4u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:lw.attn_gate.buf offset:lw.attn_gate.offset atIndex:1];
                        [enc setBuffer:lw.attn_gate.buf offset:lw.attn_gate.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:kQPartBytes atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_Q_DIM + 31) / 32, 1, 4u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setComputePipelineState:impl_->pso_i8_nax_16x64_sk];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:lw.k_proj.buf offset:lw.k_proj.offset atIndex:1];
                        [enc setBuffer:lw.k_proj.buf offset:lw.k_proj.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes atIndex:3];
                        [enc setBytes:&kva length:sizeof(kva) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_KV_DIM + 63) / 64, 2, 8u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setBuffer:lw.v_proj.buf offset:lw.v_proj.offset atIndex:1];
                        [enc setBuffer:lw.v_proj.buf offset:lw.v_proj.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes + kKvPartBytes atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_KV_DIM + 63) / 64, 2, 8u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier();

                        uint32_t q4 = (32u * MG_Q_DIM) >> 2, kv4 = (32u * MG_KV_DIM) >> 2;
                        [enc setComputePipelineState:impl_->pso_sk_reduce_bf16];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0]; [enc setBuffer:impl_->buf_q offset:0 atIndex:1]; [enc setBytes:&qa_g length:sizeof(qa_g) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((q4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:impl_->buf_sk_part offset:kQPartBytes atIndex:0]; [enc setBuffer:impl_->buf_agate offset:0 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake((q4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes atIndex:0]; [enc setBuffer:impl_->buf_k offset:0 atIndex:1]; [enc setBytes:&kva length:sizeof(kva) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((kv4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:impl_->buf_sk_part offset:2 * kQPartBytes + kKvPartBytes atIndex:0]; [enc setBuffer:impl_->buf_v offset:0 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake((kv4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }

                    if (!use_w4a8) {
                        MgQkRopeArgs qa{};
                        qa.rows = chunk; qa.start_pos = pos0; qa.kv_stride = lk.stride;
                        qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f;
                        qa.is_tree = 1u;
                        for (uint32_t ti = 0; ti < chunk; ++ti) qa.tree_depth[ti] = tree.depth[ti];
                        impl_->encode_qk_rope_kv(enc, 0, 0, 0, lk, qa);
                        barrier();
                    }
                    bool o_from_xnorm = false;
                    {
                        static const uint32_t env_nax_min = getenv("MG_NAX_ATTN_MIN") ? (uint32_t)std::max(0, atoi(getenv("MG_NAX_ATTN_MIN"))) : 0u;
                        const uint32_t nax_thresh = (is_h512 && !do_sample) ? env_nax_min : 512u;
                        uint32_t seq_end = pos0 + chunk;
                        uint32_t eff_len = lk.is_sliding ? std::min(seq_end, MG_SLIDING_WINDOW) : seq_end;
                        bool use_fused_short = (use_w4a8 && !hybrid_od && eff_len < nax_thresh);
                        bool use_nax_attn = (!use_fused_short && eff_len >= nax_thresh);
                        uint32_t splits = use_fused_short ? (is_h512 ? 0u : (o_g256 ? 256u : 128u))
                                        : (use_nax_attn ? (eff_len >= 4096u ? 16u : (eff_len >= 512u ? 8u : (eff_len >= 128u ? 4u : 2u))) : (eff_len >= 64u ? 4u : 1u));
                        MgAttnArgs aa{};
                        aa.rows = chunk; aa.start_pos = pos0; aa.kv_stride = lk.stride;
                        aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                        aa.splits = splits; aa.sm_scale = sm_scale; aa.is_tree = gpu_pipe ? 3u : 1u;
                        if (!gpu_pipe) {
                            for (uint32_t ti = 0; ti < chunk; ++ti) {
                                aa.tree_depth[ti] = tree.depth[ti];
                                aa.tree_mask[ti]  = tree.anc_mask[ti];
                            }
                        }
                        if (use_fused_short) {
                            if (lk.is_i8) {
                                [enc setComputePipelineState:impl_->pso_attn_fused_i8_kv8];
                                [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
                                [enc setBuffer:lk.k offset:0 atIndex:1];
                                [enc setBuffer:lk.v offset:0 atIndex:2];
                                [enc setBuffer:lk.ks offset:0 atIndex:3];
                                [enc setBuffer:lk.vs offset:0 atIndex:4];
                                [enc setBuffer:impl_->buf_agate offset:0 atIndex:5];
                                [enc setBuffer:impl_->buf_attn offset:0 atIndex:6];
                                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:7];
                                [enc setBytes:&aa length:sizeof(aa) atIndex:8];
                                [enc setBuffer:impl_->df_out_tree offset:0 atIndex:9];
                            } else {
                                [enc setComputePipelineState:impl_->pso_attn_fused_i8];
                                [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
                                [enc setBuffer:lk.k offset:0 atIndex:1];
                                [enc setBuffer:lk.v offset:0 atIndex:2];
                                [enc setBuffer:impl_->buf_agate offset:0 atIndex:3];
                                [enc setBuffer:impl_->buf_attn offset:0 atIndex:4];
                                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                                [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                                [enc setBuffer:impl_->df_out_tree offset:0 atIndex:7];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS >> 1, chunk, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            barrier();
                            if (is_h512) {
                                uint32_t dr[2] = {MG_Q_DIM, chunk};
                                [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                                [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                                [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                                [enc setBytes:dr length:sizeof(dr) atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                barrier();
                                o_from_xnorm = true;
                            }
                        } else {
                            impl_->encode_attn_split(enc, 0, 0, 0, 0, lk, aa, use_nax_attn);
                            barrier();

                            if (use_w4a8 && !hybrid_od) {
                                [enc setComputePipelineState:(is_h512 ? impl_->pso_attn_reduce_gated_i8_h512 : (o_g256 ? impl_->pso_attn_reduce_gated_i8_g256 : impl_->pso_attn_reduce_gated_i8))];
                                [enc setBuffer:impl_->buf_part_o offset:0 atIndex:0];
                                [enc setBuffer:impl_->buf_part_m offset:0 atIndex:1];
                                [enc setBuffer:impl_->buf_part_l offset:0 atIndex:2];
                                [enc setBuffer:impl_->buf_agate offset:0 atIndex:3];
                                [enc setBuffer:impl_->buf_attn offset:0 atIndex:4];
                                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                                [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                                if (is_h512) {
                                    [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    [enc dispatchThreadgroups:MTLSizeMake(o_g256 ? (MG_HEADS >> 1) : MG_HEADS, chunk, 1)
                                        threadsPerThreadgroup:MTLSizeMake(o_g256 ? 64 : 32, 1, 1)];
                                }
                            } else {
                                [enc setComputePipelineState:impl_->pso_attn_reduce_gated];
                                [enc setBuffer:impl_->buf_part_o offset:0 atIndex:0];
                                [enc setBuffer:impl_->buf_part_m offset:0 atIndex:1];
                                [enc setBuffer:impl_->buf_part_l offset:0 atIndex:2];
                                [enc setBuffer:impl_->buf_agate offset:0 atIndex:3];
                                [enc setBuffer:impl_->buf_attn offset:0 atIndex:4];
                                [enc setBytes:&aa length:sizeof(aa) atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS, chunk, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            }
                            barrier();
                        }
                    }
                    if (use_w4a8 && is_h512) {
                        vp_mark(2); // Attn+QuantO
                        impl_->encode_w4a8_sk_raw(enc, o_from_xnorm ? impl_->buf_xnorm : impl_->buf_attn, 0, impl_->buf_act_sc, 0, lw.o_proj, 0, chunk, MG_HIDDEN, MG_Q_DIM, o_sk);
                        barrier();
                        vp_mark(3); // O_proj GEMM
                        MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                        [enc setComputePipelineState:impl_->pso_sk_post_add_pre_i8_h512];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                        [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                        [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc setBytes:&o_sk length:sizeof(o_sk) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                        barrier();
                        vp_mark(4); // NormA
                    } else {
                    if (use_w4a8 && !hybrid_od) {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_attn, 0, impl_->buf_act_sc, 0, lw.o_proj, 0, chunk, MG_HIDDEN, MG_Q_DIM, o_sk);
                        barrier();
                        impl_->encode_sk_reduce_bf16(enc, 0, impl_->buf_upd, 0, MG_HIDDEN, MG_Q_DIM, o_sk, false, chunk);
                        barrier();
                    } else if (!is32) {
                        impl_->encode_q4_sk_raw(enc, impl_->buf_attn, 0, lw.o_proj, 0, MG_HIDDEN, MG_Q_DIM, 4u, use_p16);
                        barrier();
                        impl_->encode_sk_reduce_bf16(enc, 0, impl_->buf_upd, 0, MG_HIDDEN, MG_Q_DIM, 4u, use_p16);
                        barrier();
                    } else {
                        MgGemmArgs oa{32u, MG_HIDDEN, MG_Q_DIM, 4u};
                        [enc setComputePipelineState:impl_->pso_i4_nax_32x32_sk];
                        [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                        [enc setBuffer:lw.o_proj.buf offset:lw.o_proj.offset atIndex:1];
                        [enc setBuffer:lw.o_proj.buf offset:lw.o_proj.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                        [enc setBytes:&oa length:sizeof(oa) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 31) / 32, 1, 4u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();
                        uint32_t o4 = (32u * MG_HIDDEN) >> 2;
                        [enc setComputePipelineState:impl_->pso_sk_reduce_bf16];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBytes:&oa length:sizeof(oa) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((o4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                    {
                        MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                        if (use_w4a8) {
                            [enc setComputePipelineState:(m_g256 ? impl_->pso_post_add_pre_i8_g256 : impl_->pso_post_add_pre_i8)];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                            [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                            [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&na length:sizeof(na) atIndex:6];
                        } else {
                            [enc setComputePipelineState:impl_->pso_post_add_pre];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                            [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                            [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBytes:&na length:sizeof(na) atIndex:5];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                    }
                    // MLP Gate + Up -> Wave 20 Direct BF16 (sk=1, -266 MB DRAM!) or Fused Split-K Reduce + SwiGLU
                    const bool h512_direct_gu = (use_w4a8 && !hybrid_od && is_h512 && mlp_sk == 1u && !env_par_sw);
                    if (h512_direct_gu) {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, 0, chunk, MG_INTERMEDIATE, MG_HIDDEN, 1u, impl_->buf_mgate, true);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   0, chunk, MG_INTERMEDIATE, MG_HIDDEN, 1u, impl_->buf_mup,   true);
                        barrier();
                        vp_mark(5); // MLP GU
                        uint32_t dr[2] = {MG_INTERMEDIATE, chunk};
                        [enc setComputePipelineState:impl_->pso_swiglu_bf16_i8_h512];
                        [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                        [enc setBytes:dr length:sizeof(dr) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        barrier();
                        vp_mark(6); // SwiGLU
                    } else {
                    if (use_w4a8) {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, 0,             chunk, MG_INTERMEDIATE, MG_HIDDEN, mlp_sk);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   kMlpPartBytes, chunk, MG_INTERMEDIATE, MG_HIDDEN, mlp_sk);
                    } else if (!is32) {
                        impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, lw.mlp_gate, 0,             MG_INTERMEDIATE, MG_HIDDEN, mlp_sk, use_p16);
                        impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, lw.mlp_up,   kMlpPartBytes, MG_INTERMEDIATE, MG_HIDDEN, mlp_sk, use_p16);
                    } else {
                        MgGemmArgs ga{32u, MG_INTERMEDIATE, MG_HIDDEN, mlp_sk};
                        [enc setComputePipelineState:impl_->pso_i4_nax_32x32_sk];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.offset atIndex:1];
                        [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 31) / 32, 1, mlp_sk) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.offset atIndex:1];
                        [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:kMlpPartBytes atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 31) / 32, 1, mlp_sk) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    barrier();
                    if (use_w4a8 && !hybrid_od) {
                        MgGemmArgs ga{chunk, MG_INTERMEDIATE, MG_HIDDEN, mlp_sk};
                        if (is_h512 && env_par_sw) {
                            [enc setComputePipelineState:impl_->pso_sk_swiglu_rht512_p1];
                            [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_sk_part offset:kMlpPartBytes atIndex:1];
                            [enc setBuffer:impl_->buf_mgate offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_mup offset:0 atIndex:3];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(8u, chunk, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
                            barrier();
                            [enc setComputePipelineState:impl_->pso_rht512_quant_i8_p2];
                            [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                            [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(8u, chunk, 1) threadsPerThreadgroup:MTLSizeMake(160, 1, 1)];
                        } else {
                            [enc setComputePipelineState:(is_h512 ? impl_->pso_sk_reduce_swiglu_i8_h512 : (d_g256 ? impl_->pso_sk_reduce_swiglu_i8_g256 : impl_->pso_sk_reduce_swiglu_i8))];
                            [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_sk_part offset:kMlpPartBytes atIndex:1];
                            [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                            [enc setBytes:&ga length:sizeof(ga) atIndex:4];
                            if (is_h512) {
                                [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                            } else {
                                uint32_t ng = d_g256 ? (MG_INTERMEDIATE >> 8) : (MG_INTERMEDIATE >> 7);
                                [enc dispatchThreadgroups:MTLSizeMake((ng + 7) / 8, chunk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            }
                        }
                        barrier();
                    } else {
                        MgGemmArgs ga{chunk, MG_INTERMEDIATE, MG_HIDDEN, mlp_sk};
                        uint32_t total4 = (chunk * MG_INTERMEDIATE) >> 2;
                        [enc setComputePipelineState:impl_->pso_sk_reduce_swiglu];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_sk_part offset:kMlpPartBytes atIndex:1];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                        [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((total4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                    }
                    int tidx = Impl::tap_index_for_layer(l);
                    bool fused_tap = false;
                    if (use_w4a8 && is_h512) {
                        uint32_t dsk = env_dsk;
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_mact, 0, impl_->buf_act_sc, 0, lw.mlp_down, 0, chunk, MG_HIDDEN, MG_INTERMEDIATE, dsk);
                        barrier();
                        vp_mark(7); // Down GEMM
                        bool last_l = (l == MG_LAYERS - 1);
                        const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                        MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                        if (tidx >= 0) {
                            uint32_t ti = (uint32_t)tidx;
                            [enc setComputePipelineState:impl_->pso_sk_post_add_pre_i8_h512_tap];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                            [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                            [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&na length:sizeof(na) atIndex:6];
                            [enc setBytes:&dsk length:sizeof(dsk) atIndex:7];
                            [enc setBuffer:impl_->df_taps offset:0 atIndex:8];
                            [enc setBytes:&ti length:sizeof(ti) atIndex:9];
                            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                            fused_tap = true;
                        } else {
                            [enc setComputePipelineState:impl_->pso_sk_post_add_pre_i8_h512];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                            [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                            [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&na length:sizeof(na) atIndex:6];
                            [enc setBytes:&dsk length:sizeof(dsk) atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                        }
                        barrier();
                        vp_mark(8); // NormF+Tap
                    } else {
                    if (use_w4a8 && !hybrid_od) {
                        uint32_t dsk = d_g256 ? 8u : (is32 ? 12u : 16u);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_mact, 0, impl_->buf_act_sc, 0, lw.mlp_down, 0, chunk, MG_HIDDEN, MG_INTERMEDIATE, dsk);
                        barrier();
                        impl_->encode_sk_reduce_bf16(enc, 0, impl_->buf_upd, 0, MG_HIDDEN, MG_INTERMEDIATE, dsk, false, chunk);
                        barrier();
                    } else if (!is32) {
                        uint32_t dsk = d_g256 ? 8u : 16u;
                        impl_->encode_q4_sk_raw(enc, impl_->buf_mact, 0, lw.mlp_down, 0, MG_HIDDEN, MG_INTERMEDIATE, dsk, use_p16);
                        barrier();
                        impl_->encode_sk_reduce_bf16(enc, 0, impl_->buf_upd, 0, MG_HIDDEN, MG_INTERMEDIATE, dsk, use_p16);
                        barrier();
                    } else {
                        MgGemmArgs da{32u, MG_HIDDEN, MG_INTERMEDIATE, 12u};
                        [enc setComputePipelineState:impl_->pso_i4_nax_32x32_sk];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:0];
                        [enc setBuffer:lw.mlp_down.buf offset:lw.mlp_down.offset atIndex:1];
                        [enc setBuffer:lw.mlp_down.buf offset:lw.mlp_down.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                        [enc setBytes:&da length:sizeof(da) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 31) / 32, 1, 12u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();
                        uint32_t d4 = (32u * MG_HIDDEN) >> 2;
                        [enc setComputePipelineState:impl_->pso_sk_reduce_bf16];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBytes:&da length:sizeof(da) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((d4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                    {
                        bool last_l = (l == MG_LAYERS - 1);
                        const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                        MgNormArgs na{MG_HIDDEN, chunk, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                        if (use_w4a8) {
                            bool next_g256 = last_l ? (impl_->lm_head.dtype == MGQ_I8_G256) : q_g256;
                            [enc setComputePipelineState:(next_g256 ? impl_->pso_post_add_pre_i8_g256 : impl_->pso_post_add_pre_i8)];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                            [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                            [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&na length:sizeof(na) atIndex:6];
                        } else {
                            [enc setComputePipelineState:impl_->pso_post_add_pre];
                            [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                            [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                            [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                            [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                            [enc setBytes:&na length:sizeof(na) atIndex:5];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }
                    }
                    if (tidx >= 0 && !fused_tap) {
                        DfTapArgsHost ta{chunk, (uint32_t)tidx};
                        [enc setComputePipelineState:impl_->pso_df_tap];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->df_taps offset:0 atIndex:1];
                        [enc setBytes:&ta length:sizeof(ta) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 2) + 63) / 64, (chunk + 3) / 4, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                        barrier();
                    }
                }

                // LM Head (M=16 or M=32: Wave 22A Fused Tile-Argmax for greedy or Native Hardware W8A8 SK=1)
                if (use_w4a8) {
                    static const bool fuse_lm_am = !getenv("MG_FUSE_LM_ARGMAX") || atoi(getenv("MG_FUSE_LM_ARGMAX")) != 0;
                    if (!do_sample && is_h512 && fuse_lm_am && impl_->lm_head.dtype == MGQ_I8_H512) {
                        impl_->encode_h512_lm_argmax(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0,
                                                     impl_->buf_sk_part, impl_->buf_out_tok,
                                                     chunk, MG_VOCAB, MG_HIDDEN);
                    } else {
                    MgGemmArgs la{chunk, MG_VOCAB, MG_HIDDEN, 1u};
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, impl_->lm_head, 0, chunk, MG_VOCAB, MG_HIDDEN, 1u);
                    barrier();

                    if (do_sample) {
                        MgGemmArgs p1a{chunk, MG_VOCAB, 64u, 1u};
                        [enc setComputePipelineState:impl_->pso_sk_topk64_p1];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->df_p1_v offset:0 atIndex:1];
                        [enc setBuffer:impl_->df_p1_i offset:0 atIndex:2];
                        [enc setBytes:&p1a length:sizeof(p1a) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(64u, chunk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();

                        MgGemmArgs p2a{chunk, 64u, 1024u, 1u};
                        [enc setComputePipelineState:impl_->pso_sk_topk64_p2];
                        [enc setBuffer:impl_->df_p1_v offset:0 atIndex:0];
                        [enc setBuffer:impl_->df_p1_i offset:0 atIndex:1];
                        [enc setBuffer:impl_->buf_top64_v offset:0 atIndex:2];
                        [enc setBuffer:impl_->buf_top64_i offset:0 atIndex:3];
                        [enc setBytes:&p2a length:sizeof(p2a) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:impl_->pso_sk_reduce_argmax];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:1];
                        [enc setBytes:&la length:sizeof(la) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(chunk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    }
                } else if (!is32) {
                    MgGemmArgs la{16u, MG_VOCAB, MG_HIDDEN, 2u};
                    impl_->encode_q4_sk_raw(enc, impl_->buf_xnorm, 0, impl_->lm_head, 0, MG_VOCAB, MG_HIDDEN, 2u);
                    barrier();

                    [enc setComputePipelineState:impl_->pso_sk_reduce_argmax];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:1];
                    [enc setBytes:&la length:sizeof(la) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    MgGemmArgs la{32u, MG_VOCAB, MG_HIDDEN, 1u};
                    [enc setComputePipelineState:impl_->pso_i8_nax_32x32_f32];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:1];
                    [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:3];
                    [enc setBytes:&la length:sizeof(la) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_VOCAB + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    barrier();

                    MgSoftcapArgs sa{MG_VOCAB, 32u, MG_OUT_MULT, MG_SOFTCAP};
                    [enc setComputePipelineState:impl_->pso_softcap_argmax];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:1];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (v_prof) {
                    vp_ms[9] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    double vtot = 0.0; for (int i = 0; i <= 9; ++i) vtot += vp_ms[i];
                    printf("[verify_prof M=%u pos=%u] Total=%.2f ms | QKV=%.2f QKRoPE=%.2f Attn=%.2f O=%.2f NormA=%.2f GU=%.2f SwiGLU=%.2f Down=%.2f NormF=%.2f LM=%.2f\n",
                           chunk, pos0, vtot, vp_ms[0], vp_ms[1], vp_ms[2], vp_ms[3], vp_ms[4], vp_ms[5], vp_ms[6], vp_ms[7], vp_ms[8], vp_ms[9]);
                }
                if (pending_draft_cb != nil) {
                    tot_draft_gpu_ms += (pending_draft_cb.GPUEndTime - pending_draft_cb.GPUStartTime) * 1000.0;
                    pending_draft_cb = nil;
                }
                if (gpu_pipe) std::memcpy(&tree, impl_->df_out_tree.contents, sizeof(MgTreeOut));
                if (do_sample && use_w4a8) {
                    const float* tv = (const float*)impl_->buf_top64_v.contents;
                    const uint32_t* ti = (const uint32_t*)impl_->buf_top64_i.contents;
                    for (uint32_t r = 0; r < chunk; ++r) {
                        uint64_t pos_key = (uint64_t)pos0 + (uint64_t)tree.depth[r] + 1ULL;
                        preds[r] = sample_top64(tv + (size_t)r * 64u, ti + (size_t)r * 64u, pos_key);
                    }
                } else {
                    std::memcpy(preds, impl_->buf_out_tok.contents, chunk * sizeof(uint32_t));
                }
                tot_verify_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tv_a).count() * 1000.0;
                tot_verify_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }

            // 2. Exact greedy tree walk over all `chunk` (16 or 32) nodes!
            uint32_t win_rows[16];
            uint32_t n_commit = 0;
            uint32_t cur = 0;
            win_rows[n_commit++] = 0;
            bool needs_compact = false;
            while (n_commit < 16) {
                uint32_t target_tok = preds[cur];
                int found = -1;
                for (uint32_t c = cur + 1; c < chunk; ++c) {
                    if (tree.parent[c] == cur && tree.tokens[c] == target_tok) {
                        found = (int)c;
                        break;
                    }
                }
                if (found < 0) break;
                cur = (uint32_t)found;
                if (cur != n_commit) needs_compact = true;
                win_rows[n_commit++] = cur;
            }

            size_t old_hist_sz = history.size();
            size_t emitted_start = out.size();
            bool hit_eos = false;
            for (uint32_t i = 0; i < n_commit && (int)out.size() < max_new_tokens; ++i) {
                uint32_t emitted = preds[win_rows[i]];
                out.push_back(emitted);
                history.push_back(emitted);
                if (!ignore_eos && (emitted == 200001u || emitted == 200008u)) { hit_eos = true; break; }
            }
            if (on_tokens && out.size() > emitted_start) {
                on_tokens(out.data() + emitted_start, out.size() - emitted_start);
            }
            index_up_to(old_hist_sz, history.size());

            ++spec_steps;
            anchor = preds[cur];

            if (last_was_copy) {
                if (n_commit >= 8) ++copy_streak;
                else { copy_streak = 0; if (n_commit <= 4) copy_cooldown = 6; }
            } else if (copy_cooldown > 0) --copy_cooldown;

            if (hit_eos || (int)out.size() >= max_new_tokens) {
                // Keep cur_pos & kv_tokens at pos0 (last compacted & DFlash-synced state) for 100% lossless prefix reuse!
                impl_->cur_pos = pos0;
                break;
            }

            impl_->cur_pos = pos0 + n_commit;
            for (uint32_t i = 0; i < n_commit; ++i) {
                impl_->kv_tokens.push_back(tree.tokens[win_rows[i]]);
            }

            // Decide next draft source: Smart 10->8-gram Prompt-Copy Fast-Path vs DFlash-2 15-Node Tree!
            MgTreeOut next_tree{};
            bool use_copy = (copy_cooldown == 0) && try_prompt_copy(anchor, next_tree);
            if (use_copy) ++copy_steps;

            // 3. MERGED CB: compact winning tree KV/taps (if non-contiguous) + commit taps + optional DFlash-2 tree draft!
            @autoreleasepool {
                auto td_a = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

                if (needs_compact) {
                    MgCompactArgs ca{};
                    ca.n_commit = n_commit;
                    ca.pos0 = pos0;
                    for (uint32_t i = 0; i < 16; ++i) ca.win_rows[i] = (i < n_commit) ? win_rows[i] : i;
                    // Compact all 52 target KV layers (BF16 sliding + INT8 full) + df_taps CONCURRENTLY (~0.02 ms!)
                    for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                        impl_->encode_compact_kv(enc, impl_->kv[l], ca);
                    }
                    ca.ring_mask = 0u;
                    [enc setComputePipelineState:impl_->pso_compact_taps];
                    [enc setBuffer:impl_->df_taps offset:0 atIndex:0];
                    [enc setBytes:&ca length:sizeof(ca) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake((((5u * MG_HIDDEN) >> 2) + 255) / 256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                impl_->encode_df_context_update(enc, n_commit, pos0);
                if (!use_copy) {
                    impl_->encode_df_draft_block(enc, anchor, impl_->cur_pos, nullptr, nullptr, nil, tree_arg);
                } else if (gpu_pipe) {
                    std::memcpy(impl_->df_out_tree.contents, &next_tree, sizeof(MgTreeOut));
                }
                [enc endEncoding];
                if (gpu_pipe) {
                    [cb encodeSignalEvent:impl_->pipe_event value:++impl_->pipe_val];
                }
                [cb commit];
                if (gpu_pipe) {
                    pending_draft_cb = cb;
                } else {
                    [cb waitUntilCompleted];
                    if (!use_copy) {
                        std::memcpy(&tree, impl_->df_out_tree.contents, sizeof(MgTreeOut));
                    } else {
                        tree = next_tree;
                    }
                    tot_draft_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                }
                last_was_copy = use_copy;
                tot_draft_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - td_a).count() * 1000.0;
            }
        }
        if (pending_draft_cb != nil) {
            [pending_draft_cb waitUntilCompleted];
            pending_draft_cb = nil;
        }
        if (spec_steps > 0) {
            double wall_step = (tot_verify_ms + tot_draft_ms) / spec_steps;
            printf("[profile] Avg Verify CB: %.2f ms (GPU %.2f ms) | Avg Draft+Ctx CB: %.2f ms (GPU %.2f ms) | Total/step: %.2f ms (pipe=%d copy=%d wide32=%d/%d)\n",
                   tot_verify_ms / spec_steps, tot_verify_gpu_ms / spec_steps,
                   tot_draft_ms / spec_steps, tot_draft_gpu_ms / spec_steps,
                   wall_step, (int)gpu_pipe, copy_steps, wide_steps, spec_steps);
        }
    } else {
        std::vector<float> step_logits;
        for (int i = 1; i < max_new_tokens; ++i) {
            if (!ignore_eos && (tok == 200001u || tok == 200008u)) break;
            tok = forward_tokens({tok}, do_sample ? &step_logits : nullptr);
            if (do_sample) tok = sample_full_logits(step_logits, (uint64_t)impl_->cur_pos);
            out.push_back(tok);
            if (on_tokens) on_tokens(&tok, 1);
        }
    }
    auto td1 = std::chrono::steady_clock::now();
    double dec_s = std::chrono::duration<double>(td1 - td0).count();

    if (stats) {
        stats->prompt_tokens = (int)prompt_tokens.size();
        stats->cached_prefix_tokens = (int)cached_lcp;
        stats->gen_tokens = (int)out.size();
        stats->ttft_ms = ttft_s * 1000.0;
        uint32_t eval_toks = (uint32_t)prompt_tokens.size() - cached_lcp;
        stats->prefill_tps = (ttft_s > 0.0) ? (eval_toks / ttft_s) : 0.0;
        stats->decode_tps = (dec_s > 0.0 && out.size() > 1) ? ((out.size() - 1) / dec_s) : 0.0;
        stats->spec_steps = spec_steps;
        stats->mean_accept = (spec_steps > 0 && out.size() > 1) ? ((double)(out.size() - 1) / spec_steps) : 1.0;
    }
    return out;
}

std::vector<std::vector<uint32_t>> GlimmerEngine::generate_batch_greedy(
    const std::vector<std::vector<uint32_t>>& prompts,
    int max_new_tokens,
    BatchStats* stats,
    bool ignore_eos)
{
    const int C = (int)prompts.size();
    std::vector<std::vector<uint32_t>> outs(C);
    if (C <= 0 || max_new_tokens <= 0) return outs;
    if (C == 1) {
        GenStats gs{};
        outs[0] = generate_greedy(prompts[0], max_new_tokens, &gs, ignore_eos);
        if (stats) {
            stats->concurrency = 1;
            stats->total_prompt_tokens = gs.prompt_tokens;
            stats->total_gen_tokens = gs.gen_tokens;
            stats->prefill_ms = gs.ttft_ms;
            stats->prefill_tps = gs.prefill_tps;
            stats->agg_decode_tps = gs.decode_tps;
            stats->per_slot_tps = gs.decode_tps;
            stats->spec_steps = gs.spec_steps;
            stats->mean_accept_per_slot = gs.mean_accept;
        }
        return outs;
    }
    const int max_c = impl_->has_drafter ? 32 : 64;
    if (C > max_c) {
        throw std::runtime_error(impl_->has_drafter
            ? "generate_batch_greedy with drafter supports C <= 32 concurrent slots"
            : "generate_batch_greedy without drafter supports C <= 64 concurrent slots");
    }

    struct SlotState {
        LayerKV kv[MG_LAYERS];
        id<MTLBuffer> df_kc[5] = {};
        id<MTLBuffer> df_vc[5] = {};
        id<MTLBuffer> tree_buf = nil;
        uint32_t cur_pos = 0;
        uint32_t anchor = 0;
        MgTreeOut tree{};
        bool done = false;
        std::vector<uint32_t> history;
        std::unordered_map<uint64_t, uint32_t> ngram8;
        std::unordered_map<uint64_t, uint32_t> ngram10;
        size_t prompt_len = 0;
        int copy_streak = 0;
        int copy_cooldown = 0;
        bool last_was_copy = false;
    };

    auto hash_n = [](const uint32_t* p, int n) -> uint64_t {
        static constexpr uint64_t M[10] = {
            0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0x517CC1B727220A95ULL,
            0x2545F4914F6CDD1DULL, 0xD6E8FEB86659FD93ULL, 0xA0761D6478BD642FULL, 0xE7037ED1A0B428DBULL,
            0x8EBC6AF09C88C6E3ULL, 0x589965CC75374CC3ULL
        };
        uint64_t h = 0;
        for (int k = 0; k < n; ++k) h ^= (uint64_t)p[k] * M[k];
        return h ^ (h >> 33);
    };
    auto index_slot_prompt = [&](SlotState& sl) {
        for (size_t i = 7; i + 1 < sl.prompt_len; ++i) sl.ngram8[hash_n(&sl.history[i - 7], 8)] = (uint32_t)i;
        for (size_t i = 9; i + 1 < sl.prompt_len; ++i) sl.ngram10[hash_n(&sl.history[i - 9], 10)] = (uint32_t)i;
    };
    auto try_copy_slot = [&](const SlotState& sl, MgTreeOut& out_tree) -> bool {
        if (sl.prompt_len < 180 || sl.copy_cooldown > 0) return false;
        const size_t H = sl.history.size();
        uint32_t p = 0;
        bool hit = false;
        if (H >= 10) {
            auto it10 = sl.ngram10.find(hash_n(&sl.history[H - 10], 10));
            if (it10 != sl.ngram10.end()) {
                uint32_t cand = it10->second;
                if (cand >= 9 && cand + 15 < sl.prompt_len) {
                    hit = true;
                    for (int k = 0; k < 10; ++k) if (sl.history[cand - 9 + k] != sl.history[H - 10 + k]) { hit = false; break; }
                    if (hit) p = cand;
                }
            }
        }
        if (!hit && sl.copy_streak >= 1 && H >= 8) {
            auto it8 = sl.ngram8.find(hash_n(&sl.history[H - 8], 8));
            if (it8 != sl.ngram8.end()) {
                uint32_t cand = it8->second;
                if (cand >= 7 && cand + 15 < sl.prompt_len) {
                    hit = true;
                    for (int k = 0; k < 8; ++k) if (sl.history[cand - 7 + k] != sl.history[H - 8 + k]) { hit = false; break; }
                    if (hit) p = cand;
                }
            }
        }
        if (!hit) return false;
        out_tree.tokens[0] = sl.anchor; out_tree.parent[0] = 0xffffffffu; out_tree.depth[0] = 0u; out_tree.anc_mask[0] = 1u; out_tree.n_nodes = 16u;
        for (uint32_t k = 1; k < 16; ++k) {
            out_tree.tokens[k] = sl.history[p + k];
            out_tree.parent[k] = k - 1u; out_tree.depth[k] = k; out_tree.anc_mask[k] = (1ULL << (k + 1u)) - 1ULL;
        }
        return true;
    };

    std::vector<SlotState> slots(C);
    // Save slot 0's default KV/DFlash buffers, allocate independent buffers for slots 1..C-1
    @autoreleasepool {
        for (uint32_t l = 0; l < MG_LAYERS; ++l) slots[0].kv[l] = impl_->kv[l];
        for (int li = 0; li < 5; ++li) { slots[0].df_kc[li] = impl_->df_kc[li]; slots[0].df_vc[li] = impl_->df_vc[li]; }
        slots[0].tree_buf = impl_->df_out_tree;

        for (int s = 1; s < C; ++s) {
            for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                auto& lk = slots[s].kv[l];
                lk.is_sliding = impl_->kv[l].is_sliding;
                lk.is_i8      = impl_->kv[l].is_i8;
                lk.stride     = impl_->kv[l].stride;
                lk.ring_mask  = impl_->kv[l].ring_mask;
                size_t elem_b = lk.is_i8 ? 1ULL : 2ULL;
                size_t sz = (size_t)lk.stride * MG_KV_HEADS * MG_HEAD_DIM * elem_b;
                lk.k = [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
                lk.v = [impl_->dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
                if (lk.is_i8) {
                    size_t sc_sz = (size_t)lk.stride * MG_KV_HEADS * 2ULL;
                    lk.ks = [impl_->dev newBufferWithLength:sc_sz options:MTLResourceStorageModePrivate];
                    lk.vs = [impl_->dev newBufferWithLength:sc_sz options:MTLResourceStorageModePrivate];
                }
            }
            if (impl_->has_drafter) {
                for (int li = 0; li < 5; ++li) {
                    slots[s].df_kc[li] = [impl_->dev newBufferWithLength:4096ULL * 1024ULL * 2ULL options:MTLResourceStorageModePrivate];
                    slots[s].df_vc[li] = [impl_->dev newBufferWithLength:4096ULL * 1024ULL * 2ULL options:MTLResourceStorageModePrivate];
                }
                slots[s].tree_buf = [impl_->dev newBufferWithLength:sizeof(MgTreeOut) options:MTLResourceStorageModeShared];
            }
        }
    }

    // 1. Prefill each slot into its own KV + DFlash-2 KV using 62.3 TFLOPS Prefill Turbo!
    auto tp0 = std::chrono::steady_clock::now();
    int total_prompt_toks = 0;
    for (int s = 0; s < C; ++s) {
        for (uint32_t l = 0; l < MG_LAYERS; ++l) impl_->kv[l] = slots[s].kv[l];
        for (int li = 0; li < 5; ++li) { impl_->df_kc[li] = slots[s].df_kc[li]; impl_->df_vc[li] = slots[s].df_vc[li]; }
        impl_->cur_pos = 0;
        uint32_t first_tok = forward_tokens(prompts[s]);
        slots[s].cur_pos = impl_->cur_pos;
        slots[s].anchor = first_tok;
        slots[s].prompt_len = prompts[s].size();
        slots[s].history.reserve(prompts[s].size() + (size_t)max_new_tokens + 16);
        slots[s].history.insert(slots[s].history.end(), prompts[s].begin(), prompts[s].end());
        slots[s].history.push_back(first_tok);
        index_slot_prompt(slots[s]);
        outs[s].push_back(first_tok);
        total_prompt_toks += (int)prompts[s].size();
    }
    // Restore slot 0 pointers in impl_ & invalidate prefix cache (batch overwrote slot 0 KV)
    for (uint32_t l = 0; l < MG_LAYERS; ++l) impl_->kv[l] = slots[0].kv[l];
    for (int li = 0; li < 5; ++li) { impl_->df_kc[li] = slots[0].df_kc[li]; impl_->df_vc[li] = slots[0].df_vc[li]; }
    impl_->cur_pos = 0;
    impl_->kv_tokens.clear();
    double prefill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();

    // =========================================================================
    // Wave 18: PLAIN BATCHED DECODE (No Drafter, C <= 64, M_tot = C!)
    // Delivers ~1,200 tok/s (C=32) to ~2,000+ tok/s (C=64) on ANY free-form prose!
    // =========================================================================
    if (!impl_->has_drafter) {
        const uint32_t M_tot = (uint32_t)C;
        const uint32_t M_pad = ((M_tot + 15u) / 16u) * 16u;
        impl_->ensure_batch_buffers(M_pad, C);
        const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);
        auto is_h512_dt = [](uint32_t dt) { return dt == MGQ_I4_H512 || dt == MGQ_I8_H512; };
        const bool plain_h512 = (
            is_h512_dt(impl_->layers[0].q_proj.dtype) &&
            is_h512_dt(impl_->layers[0].o_proj.dtype) &&
            is_h512_dt(impl_->layers[0].mlp_gate.dtype) &&
            is_h512_dt(impl_->layers[0].mlp_down.dtype) &&
            is_h512_dt(impl_->layers[0].k_proj.dtype) &&
            is_h512_dt(impl_->lm_head.dtype));
        if (!plain_h512) {
            throw std::runtime_error("Plain batched decode without drafter currently requires MGQ4v4 / MGQ5 / MGQ8 (H512) weights");
        }
        const bool use_direct_pf = false; // 64x64_sk saturates all 80 cores on M=64 (~1.5x faster than sk=1!)
        const uint32_t sk_q    = (M_pad <= 16u) ? 4u : 2u;
        const uint32_t sk_o    = (M_pad <= 16u) ? 4u : 2u;
        const uint32_t sk_mlp  = (M_pad <= 16u) ? 2u : 1u;
        const uint32_t sk_down = 4u;
        const NSUInteger kQSkBytes   = (NSUInteger)sk_q * M_pad * MG_Q_DIM * sizeof(float);
        const NSUInteger kKvSkBytes  = 4ULL * (NSUInteger)M_pad * MG_KV_DIM * sizeof(float);
        const NSUInteger kMlpSkBytes = (NSUInteger)sk_mlp * M_pad * MG_INTERMEDIATE * sizeof(float);

        auto td0 = std::chrono::steady_clock::now();
        double tot_step_ms = 0.0;
        int dec_steps = 0;
        std::vector<uint32_t> preds(M_pad, 0u);
        std::vector<uint32_t> pos0_arr(C, 0u);
        std::vector<MgAttnArgs> aa_slots(C);
        std::vector<uint8_t> slot_fused(C, 0);

        while (true) {
            bool any_active = false;
            for (int s = 0; s < C; ++s) {
                if (!slots[s].done && (int)outs[s].size() < max_new_tokens) {
                    if (!ignore_eos && (slots[s].anchor == 200001u || slots[s].anchor == 200008u)) slots[s].done = true;
                    else any_active = true;
                } else {
                    slots[s].done = true;
                }
            }
            if (!any_active) break;

            for (int s = 0; s < C; ++s) pos0_arr[s] = slots[s].cur_pos;

            @autoreleasepool {
                auto tva = std::chrono::steady_clock::now();
                uint32_t* id_ptr = (uint32_t*)impl_->buf_ids.contents;
                for (int s = 0; s < C; ++s) id_ptr[s] = slots[s].anchor;
                for (uint32_t p = M_tot; p < M_pad; ++p) id_ptr[p] = 0u;

                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

                // Embed + L0 norm on M_pad rows
                {
                    MgNormArgs na{MG_HIDDEN, M_pad, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_embed_norm];
                    [enc setBuffer:impl_->buf_ids offset:0 atIndex:0];
                    [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();

                    [enc setComputePipelineState:impl_->pso_rms_norm_i8_h512];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:&na length:sizeof(na) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    barrier();
                }

                const NSUInteger po_slot_bytes = 1ULL * MG_HEADS * impl_->max_splits * MG_HEAD_DIM * sizeof(float);
                const NSUInteger pm_slot_bytes = 1ULL * MG_HEADS * impl_->max_splits * sizeof(float);

                for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                    const auto& lw = impl_->layers[l];

                    // Q, AttnGate, K, V concurrently
                    if (use_direct_pf) {
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.q_proj,    impl_->buf_q,     0, M_pad, MG_Q_DIM,  MG_HIDDEN);
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.attn_gate, impl_->buf_agate, 0, M_pad, MG_Q_DIM,  MG_HIDDEN);
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.k_proj,    impl_->buf_k,     0, M_pad, MG_KV_DIM, MG_HIDDEN);
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.v_proj,    impl_->buf_v,     0, M_pad, MG_KV_DIM, MG_HIDDEN);
                        barrier();
                    } else {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.q_proj,    0,                          M_pad, MG_Q_DIM,  MG_HIDDEN, sk_q);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.attn_gate, kQSkBytes,                  M_pad, MG_Q_DIM,  MG_HIDDEN, sk_q);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.k_proj,    2 * kQSkBytes,              M_pad, MG_KV_DIM, MG_HIDDEN, 4u);
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.v_proj,    2 * kQSkBytes + kKvSkBytes, M_pad, MG_KV_DIM, MG_HIDDEN, 4u);
                        barrier();
                        impl_->encode_sk_reduce_bf16(enc, 0,                          impl_->buf_q,     0, MG_Q_DIM,  MG_HIDDEN, sk_q, false, M_pad);
                        impl_->encode_sk_reduce_bf16(enc, kQSkBytes,                  impl_->buf_agate, 0, MG_Q_DIM,  MG_HIDDEN, sk_q, false, M_pad);
                        impl_->encode_sk_reduce_bf16(enc, 2 * kQSkBytes,              impl_->buf_k,     0, MG_KV_DIM, MG_HIDDEN, 4u,   false, M_pad);
                        impl_->encode_sk_reduce_bf16(enc, 2 * kQSkBytes + kKvSkBytes, impl_->buf_v,     0, MG_KV_DIM, MG_HIDDEN, 4u,   false, M_pad);
                        barrier();
                    }

                    // QK-norm + RoPE + KV write for all C active slots (1 row/slot)
                    for (int s = 0; s < C; ++s) {
                        if (slots[s].done) continue;
                        const auto& lk = slots[s].kv[l];
                        MgQkRopeArgs qa{};
                        qa.rows = 1u; qa.start_pos = pos0_arr[s]; qa.kv_stride = lk.stride;
                        qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f;
                        qa.is_tree = 0u;
                        impl_->encode_qk_rope_kv(enc,
                                                 (NSUInteger)s * MG_Q_DIM * 2ULL,
                                                 (NSUInteger)s * MG_KV_DIM * 2ULL,
                                                 (NSUInteger)s * MG_KV_DIM * 2ULL,
                                                 lk, qa);
                    }
                    barrier();

                    // Attention (1 row/slot -> bf16 in buf_attn[s])
                    bool any_split = false;
                    for (int s = 0; s < C; ++s) {
                        if (slots[s].done) { slot_fused[s] = 1; continue; }
                        const auto& lk = slots[s].kv[l];
                        uint32_t seq_end = pos0_arr[s] + 1u;
                        uint32_t eff_len = lk.is_sliding ? std::min(seq_end, MG_SLIDING_WINDOW) : seq_end;
                        bool use_fused_s = (eff_len < 512u);
                        uint32_t splits = use_fused_s ? 0u : (eff_len >= 4096u ? 16u : 8u);
                        MgAttnArgs aa{};
                        aa.rows = 1u; aa.start_pos = pos0_arr[s]; aa.kv_stride = lk.stride;
                        aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                        aa.splits = splits; aa.sm_scale = sm_scale; aa.is_tree = 0u;
                        aa_slots[s] = aa;
                        slot_fused[s] = use_fused_s ? 1 : 0;
                        if (use_fused_s) {
                            if (lk.is_i8) {
                                [enc setComputePipelineState:impl_->pso_attn_fused_i8_kv8];
                                [enc setBuffer:impl_->buf_q offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:0];
                                [enc setBuffer:lk.k offset:0 atIndex:1];
                                [enc setBuffer:lk.v offset:0 atIndex:2];
                                [enc setBuffer:lk.ks offset:0 atIndex:3];
                                [enc setBuffer:lk.vs offset:0 atIndex:4];
                                [enc setBuffer:impl_->buf_agate offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:5];
                                [enc setBuffer:impl_->buf_attn offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:6];
                                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:7];
                                [enc setBytes:&aa length:sizeof(aa) atIndex:8];
                                [enc setBuffer:impl_->buf_ids offset:0 atIndex:9];
                            } else {
                                [enc setComputePipelineState:impl_->pso_attn_fused_i8];
                                [enc setBuffer:impl_->buf_q offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:0];
                                [enc setBuffer:lk.k offset:0 atIndex:1];
                                [enc setBuffer:lk.v offset:0 atIndex:2];
                                [enc setBuffer:impl_->buf_agate offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:3];
                                [enc setBuffer:impl_->buf_attn offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:4];
                                [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                                [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                                [enc setBuffer:impl_->buf_ids offset:0 atIndex:7];
                            }
                            [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS >> 1, 1u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            any_split = true;
                            impl_->encode_attn_split(enc,
                                                     (NSUInteger)s * MG_Q_DIM * 2ULL,
                                                     (NSUInteger)s * po_slot_bytes,
                                                     (NSUInteger)s * pm_slot_bytes,
                                                     (NSUInteger)s * pm_slot_bytes,
                                                     lk, aa, /*use_nax=*/false);
                        }
                    }
                    barrier();
                    if (any_split) {
                        for (int s = 0; s < C; ++s) {
                            if (slot_fused[s]) continue;
                            [enc setComputePipelineState:impl_->pso_attn_reduce_gated];
                            [enc setBuffer:impl_->buf_part_o offset:(NSUInteger)s * po_slot_bytes atIndex:0];
                            [enc setBuffer:impl_->buf_part_m offset:(NSUInteger)s * pm_slot_bytes atIndex:1];
                            [enc setBuffer:impl_->buf_part_l offset:(NSUInteger)s * pm_slot_bytes atIndex:2];
                            [enc setBuffer:impl_->buf_agate  offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:3];
                            [enc setBuffer:impl_->buf_attn   offset:(NSUInteger)s * MG_Q_DIM * 2ULL atIndex:4];
                            [enc setBytes:&aa_slots[s] length:sizeof(MgAttnArgs) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS, 1u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                        barrier();
                    }
                    // Quantize buf_attn -> buf_xnorm (H512)
                    {
                        uint32_t dr[2] = {MG_Q_DIM, M_pad};
                        [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                        [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                        [enc setBytes:dr length:sizeof(dr) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        barrier();
                    }

                    // O_proj + PostAttnNorm + Add + PreFFNNorm
                    if (use_direct_pf) {
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.o_proj, impl_->buf_upd, 0, M_pad, MG_HIDDEN, MG_Q_DIM);
                        barrier();
                        MgNormArgs na{MG_HIDDEN, M_pad, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                        [enc setComputePipelineState:impl_->pso_post_add_pre_i8_h512];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                        [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    } else {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.o_proj, 0, M_pad, MG_HIDDEN, MG_Q_DIM, sk_o);
                        barrier();
                        MgNormArgs na{MG_HIDDEN, M_pad, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                        [enc setComputePipelineState:impl_->pso_sk_post_add_pre_i8_h512];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                        [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                        [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc setBytes:&sk_o length:sizeof(sk_o) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    }
                    barrier();

                    // MLP Gate + Up -> SwiGLU -> MLP Down + PostFFNNorm + Add + NextPreNorm
                    if (use_direct_pf) {
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, impl_->buf_mgate, 0, M_pad, MG_INTERMEDIATE, MG_HIDDEN);
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   impl_->buf_mup,   0, M_pad, MG_INTERMEDIATE, MG_HIDDEN);
                        barrier();
                        uint32_t dr[2] = {MG_INTERMEDIATE, M_pad};
                        [enc setComputePipelineState:impl_->pso_swiglu_bf16_i8_h512];
                        [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                        [enc setBytes:dr length:sizeof(dr) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                        barrier();
                        impl_->encode_h512_pf(enc, impl_->buf_mact, 0, impl_->buf_act_sc, 0, lw.mlp_down, impl_->buf_upd, 0, M_pad, MG_HIDDEN, MG_INTERMEDIATE);
                        barrier();
                        bool last_l = (l == MG_LAYERS - 1);
                        const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                        MgNormArgs na{MG_HIDDEN, M_pad, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                        [enc setComputePipelineState:impl_->pso_post_add_pre_i8_h512];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    } else {
                        if (sk_mlp == 1u) {
                            impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, 0, M_pad, MG_INTERMEDIATE, MG_HIDDEN, 1u, impl_->buf_mgate, true);
                            impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   0, M_pad, MG_INTERMEDIATE, MG_HIDDEN, 1u, impl_->buf_mup,   true);
                            barrier();
                            uint32_t dr[2] = {MG_INTERMEDIATE, M_pad};
                            [enc setComputePipelineState:impl_->pso_swiglu_bf16_i8_h512];
                            [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                            [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                            [enc setBytes:dr length:sizeof(dr) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                            barrier();
                        } else {
                            impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, 0,           M_pad, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp);
                            impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   kMlpSkBytes, M_pad, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp);
                            barrier();
                            MgGemmArgs ma{M_pad, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp};
                            [enc setComputePipelineState:impl_->pso_sk_reduce_swiglu_i8_h512];
                            [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                            [enc setBuffer:impl_->buf_sk_part offset:kMlpSkBytes atIndex:1];
                            [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                            [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                            barrier();
                        }
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_mact, 0, impl_->buf_act_sc, 0, lw.mlp_down, 0, M_pad, MG_HIDDEN, MG_INTERMEDIATE, sk_down);
                        barrier();
                        bool last_l = (l == MG_LAYERS - 1);
                        const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                        MgNormArgs na{MG_HIDDEN, M_pad, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                        [enc setComputePipelineState:impl_->pso_sk_post_add_pre_i8_h512];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc setBytes:&sk_down length:sizeof(sk_down) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(M_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    }
                    barrier();
                }

                // LM Head + Argmax on M_tot rows (Wave 22A Fused Tile-Argmax!)
                static const bool fuse_lm_pb = !getenv("MG_FUSE_LM_ARGMAX") || atoi(getenv("MG_FUSE_LM_ARGMAX")) != 0;
                if (fuse_lm_pb && impl_->lm_head.dtype == MGQ_I8_H512) {
                    impl_->encode_h512_lm_argmax(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0,
                                                 impl_->buf_logits, impl_->buf_out_tok,
                                                 M_tot, MG_VOCAB, MG_HIDDEN);
                } else {
                    if (use_direct_pf) {
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, impl_->lm_head, impl_->buf_logits, 0, M_pad, MG_VOCAB, MG_HIDDEN, /*out_f32=*/true);
                    } else {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, impl_->lm_head, 0, M_pad, MG_VOCAB, MG_HIDDEN, 1u, impl_->buf_logits);
                    }
                    barrier();

                    MgSoftcapArgs sa{MG_VOCAB, M_tot, MG_OUT_MULT, MG_SOFTCAP};
                    [enc setComputePipelineState:impl_->pso_softcap_argmax];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:1];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (cb.error) throw std::runtime_error(std::string("Plain batch CB error: ") + cb.error.localizedDescription.UTF8String);
                std::memcpy(preds.data(), impl_->buf_out_tok.contents, M_tot * sizeof(uint32_t));
                tot_step_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tva).count() * 1000.0;
            }

            for (int s = 0; s < C; ++s) {
                if (slots[s].done) continue;
                uint32_t em = preds[s];
                outs[s].push_back(em);
                slots[s].cur_pos = pos0_arr[s] + 1u;
                slots[s].anchor = em;
                if ((!ignore_eos && (em == 200001u || em == 200008u)) || (int)outs[s].size() >= max_new_tokens) {
                    slots[s].done = true;
                }
            }
            ++dec_steps;
        }

        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        int total_gen = 0;
        for (int s = 0; s < C; ++s) total_gen += (int)outs[s].size();
        int total_dec = std::max(0, total_gen - C);
        if (dec_steps > 0) {
            printf("[plain batch C=%d profile] Avg Step CB (M=%u, pad=%u): %.2f ms\n",
                   C, M_tot, M_pad, tot_step_ms / dec_steps);
        }
        if (stats) {
            stats->concurrency = C;
            stats->total_prompt_tokens = total_prompt_toks;
            stats->total_gen_tokens = total_gen;
            stats->prefill_ms = prefill_s * 1000.0;
            stats->prefill_tps = (prefill_s > 0.0) ? (total_prompt_toks / prefill_s) : 0.0;
            stats->decode_ms = dec_s * 1000.0;
            stats->agg_decode_tps = (dec_s > 0.0) ? (total_dec / dec_s) : 0.0;
            stats->per_slot_tps = stats->agg_decode_tps / C;
            stats->spec_steps = dec_steps;
            stats->mean_accept_per_slot = 1.0;
        }
        return outs;
    }

    const uint32_t M_tot = (uint32_t)(C * 16);
    const uint32_t M_pad = ((M_tot + 31u) / 32u) * 32u;
    impl_->ensure_batch_buffers(M_tot, C);

    auto is_h512_dt = [](uint32_t dt) { return dt == MGQ_I4_H512 || dt == MGQ_I8_H512; };
    const bool batch_h512 = (M_tot >= 32u && (M_tot % 32u == 0u) &&
                             is_h512_dt(impl_->layers[0].q_proj.dtype) &&
                             is_h512_dt(impl_->layers[0].o_proj.dtype) &&
                             is_h512_dt(impl_->layers[0].mlp_gate.dtype) &&
                             is_h512_dt(impl_->layers[0].mlp_down.dtype) &&
                             is_h512_dt(impl_->layers[0].k_proj.dtype) &&
                             is_h512_dt(impl_->lm_head.dtype));
    const bool batch_w4a8 = batch_h512 || (M_tot >= 64u && (M_tot % 64u == 0u) &&
                             impl_->layers[0].q_proj.dtype == MGQ_I4_G256 &&
                             impl_->layers[0].o_proj.dtype == MGQ_I4_G256 &&
                             impl_->layers[0].mlp_gate.dtype == MGQ_I4_G256 &&
                             impl_->layers[0].mlp_down.dtype == MGQ_I4_G256 &&
                             impl_->layers[0].k_proj.dtype == MGQ_I8_G256 &&
                             impl_->lm_head.dtype == MGQ_I8_G256);
    // Wave 23C: Zero-Bubble Swarm MTLEvent GPU Pipelining (hides 100% of Verify CB CPU encoding behind Draft+Ctx GPU!)
    const bool sw_gpu_pipe = (batch_h512 && !(getenv("MG_SWARM_PIPE") && atoi(getenv("MG_SWARM_PIPE")) == 0));
    id<MTLCommandBuffer> pending_draft_cb = nil;

    // 2. Initial draft for all C slots in ONE TRUE BATCHED CB (1 weight read for all C slots!)
    auto td0 = std::chrono::steady_clock::now();
    double tot_verify_ms = 0.0, tot_draft_ms = 0.0;
    double tot_verify_gpu_ms = 0.0, tot_draft_gpu_ms = 0.0;
    int spec_steps = 0;
    @autoreleasepool {
        auto tda = std::chrono::steady_clock::now();
        std::vector<int> df_slots(C);
        std::vector<uint32_t> df_anch(C), df_pos(C);
        std::vector<id<MTLBuffer> __strong *> df_kc_p(C), df_vc_p(C);
        std::vector<id<MTLBuffer>> df_to(C);
        int n_df = 0;
        for (int s = 0; s < C; ++s) {
            if (try_copy_slot(slots[s], slots[s].tree)) {
                if (sw_gpu_pipe) std::memcpy(slots[s].tree_buf.contents, &slots[s].tree, sizeof(MgTreeOut));
                slots[s].last_was_copy = true;
            } else {
                df_slots[n_df] = s;
                df_anch[n_df]  = slots[s].anchor;
                df_pos[n_df]   = slots[s].cur_pos;
                df_kc_p[n_df]  = slots[s].df_kc;
                df_vc_p[n_df]  = slots[s].df_vc;
                df_to[n_df]    = slots[s].tree_buf;
                ++n_df;
                slots[s].last_was_copy = false;
            }
        }
        if (n_df > 0) {
            id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            impl_->encode_df_draft_batch(enc, n_df, df_anch.data(), df_pos.data(), df_kc_p.data(), df_vc_p.data(), df_to.data());
            [enc endEncoding];
            if (sw_gpu_pipe) {
                [cb encodeSignalEvent:impl_->pipe_event value:++impl_->pipe_val];
                [cb commit];
                pending_draft_cb = cb;
            } else {
                [cb commit]; [cb waitUntilCompleted];
                tot_draft_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                for (int k = 0; k < n_df; ++k) {
                    std::memcpy(&slots[df_slots[k]].tree, slots[df_slots[k]].tree_buf.contents, sizeof(MgTreeOut));
                }
            }
        }
        tot_draft_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tda).count() * 1000.0;
    }

    const float sm_scale = 1.0f / std::sqrt((float)MG_HEAD_DIM);
    std::vector<uint32_t> preds(M_tot, 0u);
    std::vector<uint32_t> pos0_arr(C, 0u);
    std::vector<MgAttnArgs> aa_slots(C);
    std::vector<uint8_t> slot_fused(C, 0);
    std::vector<std::array<uint32_t, 16>> win_rows(C);
    std::vector<uint32_t> n_commit(C, 0u);
    std::vector<uint8_t> needs_compact(C, 0);
    std::vector<uint8_t> use_copy(C, 0);
    std::vector<MgTreeOut> next_trees(C);

    // 3. True Batched Multi-Slot Speculative Loop (ONE 16.20 GiB weight sweep verifies ALL C*16 tokens!)
    while (true) {
        bool any_active = false;
        for (int s = 0; s < C; ++s) {
            if (!slots[s].done && (int)outs[s].size() < max_new_tokens) {
                if (!ignore_eos && (slots[s].anchor == 200001u || slots[s].anchor == 200008u)) slots[s].done = true;
                else any_active = true;
            } else {
                slots[s].done = true;
            }
        }
        if (!any_active) {
            if (pending_draft_cb != nil) { [pending_draft_cb waitUntilCompleted]; pending_draft_cb = nil; }
            break;
        }

        for (int s = 0; s < C; ++s) pos0_arr[s] = slots[s].cur_pos;

        // 3a. SHARED BATCHED VERIFY CB (M = C * 16 rows in ONE weight pass!)
        @autoreleasepool {
            auto tva = std::chrono::steady_clock::now();
            if (!sw_gpu_pipe) {
                uint32_t* id_ptr = (uint32_t*)impl_->buf_ids.contents;
                for (int s = 0; s < C; ++s) std::memcpy(id_ptr + s * 16, slots[s].tree.tokens, 16 * sizeof(uint32_t));
            }

            id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
            if (sw_gpu_pipe && pending_draft_cb != nil) {
                [cb encodeWaitForEvent:impl_->pipe_event value:impl_->pipe_val];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };

            // Embed + L0 norm on all M_tot rows
            {
                MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                if (sw_gpu_pipe) {
                    MgNormArgs na16{MG_HIDDEN, 16u, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_embed_norm];
                    [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
                    [enc setBytes:&na16 length:sizeof(na16) atIndex:3];
                    for (int s = 0; s < C; ++s) {
                        [enc setBuffer:slots[s].tree_buf offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_h offset:(NSUInteger)s * 16ULL * MG_HIDDEN * 2 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    [enc setComputePipelineState:impl_->pso_embed_norm];
                    [enc setBuffer:impl_->buf_ids offset:0 atIndex:0];
                    [enc setBuffer:impl_->embed_tokens.buf offset:impl_->embed_tokens.offset atIndex:1];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();

                if (batch_w4a8) {
                    [enc setComputePipelineState:(batch_h512 ? impl_->pso_rms_norm_i8_h512 : impl_->pso_rms_norm_i8_g256)];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:&na length:sizeof(na) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(batch_h512 ? 416 : 256, 1, 1)];
                } else {
                    [enc setComputePipelineState:impl_->pso_rms_norm];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->layers[0].input_ln.buf offset:impl_->layers[0].input_ln.offset atIndex:1];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:2];
                    [enc setBytes:&na length:sizeof(na) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                barrier();
            }

            // 52 layers: Wave 18 Direct dynamic_extent H512 (M>=128, ZERO partials!) or Split-K for M<128!
            static const bool env_batch_direct = !getenv("MG_BATCH_DIRECT") || atoi(getenv("MG_BATCH_DIRECT")) != 0;
            const bool batch_direct = (batch_h512 && (M_tot > 128u || (M_tot >= 128u && env_batch_direct)));
            const uint32_t sk_q    = batch_h512 ? 2u : ((M_pad <= 64u) ? 4u : 2u);
            const uint32_t sk_o    = batch_h512 ? 2u : ((M_pad <= 64u) ? 4u : 2u);
            const uint32_t sk_mlp  = batch_h512 ? ((M_pad <= 64u) ? 1u : 2u) : (batch_w4a8 ? 2u : ((M_pad <= 64u) ? 4u : 2u));
            const uint32_t sk_down = batch_h512 ? 4u : (batch_w4a8 ? ((M_pad <= 64u) ? 6u : 4u) : ((M_pad <= 64u) ? 8u : 4u));
            const NSUInteger kQSkBytes   = (NSUInteger)sk_q * M_pad * MG_Q_DIM * sizeof(float);
            const NSUInteger kKvSkBytes  = 4ULL * (NSUInteger)M_tot * MG_KV_DIM * sizeof(float);
            const NSUInteger kMlpSkBytes = (NSUInteger)sk_mlp * M_pad * MG_INTERMEDIATE * sizeof(float);
            for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                const auto& lw = impl_->layers[l];

                // Q & Gate + K & V ALL FOUR CONCURRENTLY!
                if (batch_direct) {
                    impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.q_proj,    impl_->buf_q,     0, M_tot, MG_Q_DIM,  MG_HIDDEN);
                    impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.attn_gate, impl_->buf_agate, 0, M_tot, MG_Q_DIM,  MG_HIDDEN);
                    impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.k_proj,    impl_->buf_k,     0, M_tot, MG_KV_DIM, MG_HIDDEN);
                    impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.v_proj,    impl_->buf_v,     0, M_tot, MG_KV_DIM, MG_HIDDEN);
                    barrier();
                } else if (batch_w4a8) {
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.q_proj,    0,                          M_tot, MG_Q_DIM,  MG_HIDDEN, sk_q);
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.attn_gate, kQSkBytes,                  M_tot, MG_Q_DIM,  MG_HIDDEN, sk_q);
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.k_proj,    2 * kQSkBytes,              M_tot, MG_KV_DIM, MG_HIDDEN, 4u);
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.v_proj,    2 * kQSkBytes + kKvSkBytes, M_tot, MG_KV_DIM, MG_HIDDEN, 4u);
                    barrier();
                    impl_->encode_sk_reduce_bf16(enc, 0,                          impl_->buf_q,     0, MG_Q_DIM,  MG_HIDDEN, sk_q, false, M_tot);
                    impl_->encode_sk_reduce_bf16(enc, kQSkBytes,                  impl_->buf_agate, 0, MG_Q_DIM,  MG_HIDDEN, sk_q, false, M_tot);
                    impl_->encode_sk_reduce_bf16(enc, 2 * kQSkBytes,              impl_->buf_k,     0, MG_KV_DIM, MG_HIDDEN, 4u,   false, M_tot);
                    impl_->encode_sk_reduce_bf16(enc, 2 * kQSkBytes + kKvSkBytes, impl_->buf_v,     0, MG_KV_DIM, MG_HIDDEN, 4u,   false, M_tot);
                    barrier();
                } else if ((lw.q_proj.dtype == MGQ_I4_G128 || lw.q_proj.dtype == MGQ_I4_G256) &&
                    (lw.k_proj.dtype == MGQ_I8_G128 || lw.k_proj.dtype == MGQ_I8_G256)) {
                    bool bg256 = (lw.q_proj.dtype == MGQ_I4_G256);
                    MgGemmArgs qa_g{M_pad, MG_Q_DIM, MG_HIDDEN, sk_q};
                    [enc setComputePipelineState:(bg256 ? impl_->pso_i4_g256_nax_32x32_sk : impl_->pso_i4_nax_32x32_sk)];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                    [enc setBuffer:lw.q_proj.buf offset:lw.q_proj.offset atIndex:1];
                    [enc setBuffer:lw.q_proj.buf offset:lw.q_proj.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                    [enc setBytes:&qa_g length:sizeof(qa_g) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_Q_DIM + 31) / 32, M_pad / 32, sk_q)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setBuffer:lw.attn_gate.buf offset:lw.attn_gate.offset atIndex:1];
                    [enc setBuffer:lw.attn_gate.buf offset:lw.attn_gate.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_sk_part offset:kQSkBytes atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_Q_DIM + 31) / 32, M_pad / 32, sk_q)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    MgGemmArgs kva{M_tot, MG_KV_DIM, MG_HIDDEN, 4u};
                    [enc setComputePipelineState:(lw.k_proj.dtype == MGQ_I8_G256 ? impl_->pso_i8_g256_nax_16x64_sk : impl_->pso_i8_nax_16x64_sk)];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                    [enc setBuffer:lw.k_proj.buf offset:lw.k_proj.offset atIndex:1];
                    [enc setBuffer:lw.k_proj.buf offset:lw.k_proj.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_sk_part offset:2 * kQSkBytes atIndex:3];
                    [enc setBytes:&kva length:sizeof(kva) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_KV_DIM + 63) / 64, M_tot / 16, 4u)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setBuffer:lw.v_proj.buf offset:lw.v_proj.offset atIndex:1];
                    [enc setBuffer:lw.v_proj.buf offset:lw.v_proj.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_sk_part offset:2 * kQSkBytes + kKvSkBytes atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_KV_DIM + 63) / 64, M_tot / 16, 4u)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    barrier();

                    uint32_t q4  = (M_pad * MG_Q_DIM) >> 2;
                    uint32_t kv4 = (M_tot * MG_KV_DIM) >> 2;
                    [enc setComputePipelineState:impl_->pso_sk_reduce_bf16];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_q offset:0 atIndex:1];
                    [enc setBytes:&qa_g length:sizeof(qa_g) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((q4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:impl_->buf_sk_part offset:kQSkBytes atIndex:0];
                    [enc setBuffer:impl_->buf_agate offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake((q4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:impl_->buf_sk_part offset:2 * kQSkBytes atIndex:0];
                    [enc setBuffer:impl_->buf_k offset:0 atIndex:1];
                    [enc setBytes:&kva length:sizeof(kva) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake((kv4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:impl_->buf_sk_part offset:2 * kQSkBytes + kKvSkBytes atIndex:0];
                    [enc setBuffer:impl_->buf_v offset:0 atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake((kv4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.q_proj,    impl_->buf_q,     0, M_tot, MG_Q_DIM,  MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.attn_gate, impl_->buf_agate, 0, M_tot, MG_Q_DIM,  MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.k_proj,    impl_->buf_k,     0, M_tot, MG_KV_DIM, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.v_proj,    impl_->buf_v,     0, M_tot, MG_KV_DIM, MG_HIDDEN, false);
                    barrier();
                }

                // QK-norm + RoPE (BF16 sliding) / NoPE (INT8 full KV!) for all C slots CONCURRENTLY!
                for (int s = 0; s < C; ++s) {
                    const auto& lk = slots[s].kv[l];
                    MgQkRopeArgs qa{};
                    qa.rows = 16u; qa.start_pos = pos0_arr[s]; qa.kv_stride = lk.stride;
                    qa.ring_mask = lk.ring_mask; qa.theta = lk.is_sliding ? MG_ROPE_THETA : 0.0f;
                    qa.is_tree = sw_gpu_pipe ? 3u : 1u;
                    if (!sw_gpu_pipe) for (int ti = 0; ti < 16; ++ti) qa.tree_depth[ti] = slots[s].tree.depth[ti];
                    impl_->encode_qk_rope_kv(enc,
                                             (NSUInteger)s * 16ULL * MG_Q_DIM * 2,
                                             (NSUInteger)s * 16ULL * MG_KV_DIM * 2,
                                             (NSUInteger)s * 16ULL * MG_KV_DIM * 2,
                                             lk, qa, slots[s].tree_buf);
                }
                barrier();

                // Attention Split for all C slots CONCURRENTLY (non-overlapping slices of buf_part_o/m/l!)
                const NSUInteger po_slot_bytes = 16ULL * MG_HEADS * impl_->max_splits * MG_HEAD_DIM * sizeof(float);
                const NSUInteger pm_slot_bytes = 16ULL * MG_HEADS * impl_->max_splits * sizeof(float);
                std::fill(slot_fused.begin(), slot_fused.end(), (uint8_t)0);
                bool any_non_fused = false;
                static const uint32_t env_sw_nax_min = getenv("MG_NAX_ATTN_MIN") ? (uint32_t)std::max(0, atoi(getenv("MG_NAX_ATTN_MIN"))) : 0u;
                const uint32_t sw_nax_thresh = batch_h512 ? env_sw_nax_min : 512u;
                bool batch_h512_all_short = (batch_h512 && sw_nax_thresh > 0u);
                if (batch_h512_all_short) {
                    for (int s = 0; s < C; ++s) {
                        const auto& lk = slots[s].kv[l];
                        uint32_t eff_s = lk.is_sliding ? std::min(pos0_arr[s] + 16u, MG_SLIDING_WINDOW) : (pos0_arr[s] + 16u);
                        if (eff_s >= sw_nax_thresh) { batch_h512_all_short = false; break; }
                    }
                }
                for (int s = 0; s < C; ++s) {
                    const auto& lk = slots[s].kv[l];
                    uint32_t seq_end = pos0_arr[s] + 16u;
                    uint32_t eff_len = lk.is_sliding ? std::min(seq_end, MG_SLIDING_WINDOW) : seq_end;
                    bool use_fused_s = batch_h512 ? batch_h512_all_short : (batch_w4a8 && eff_len < 512u);
                    bool use_nax_attn = (!use_fused_s && eff_len >= sw_nax_thresh);
                    uint32_t splits = use_fused_s ? (batch_h512 ? 0u : 256u) : (use_nax_attn ? (eff_len >= 4096u ? 16u : (eff_len >= 512u ? 8u : (eff_len >= 128u ? 4u : 2u))) : (eff_len >= 64u ? 4u : 1u));
                    MgAttnArgs aa{};
                    aa.rows = 16u; aa.start_pos = pos0_arr[s]; aa.kv_stride = lk.stride;
                    aa.ring_mask = lk.ring_mask; aa.window = lk.is_sliding ? MG_SLIDING_WINDOW : 0u;
                    aa.splits = splits; aa.sm_scale = sm_scale; aa.is_tree = sw_gpu_pipe ? 3u : 1u;
                    aa.sc_row_off = (uint32_t)(s * 16);
                    aa.sc_row_stride = M_tot;
                    if (!sw_gpu_pipe) {
                        for (int ti = 0; ti < 16; ++ti) { aa.tree_depth[ti] = slots[s].tree.depth[ti]; aa.tree_mask[ti] = slots[s].tree.anc_mask[ti]; }
                    }
                    aa_slots[s] = aa;
                    slot_fused[s] = use_fused_s;
                    if (use_fused_s) {
                        const NSUInteger attn_out_off = (NSUInteger)s * 16ULL * MG_Q_DIM * (batch_h512 ? 2ULL : 1ULL);
                        if (lk.is_i8) {
                            [enc setComputePipelineState:impl_->pso_attn_fused_i8_kv8];
                            [enc setBuffer:impl_->buf_q offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:0];
                            [enc setBuffer:lk.k offset:0 atIndex:1];
                            [enc setBuffer:lk.v offset:0 atIndex:2];
                            [enc setBuffer:lk.ks offset:0 atIndex:3];
                            [enc setBuffer:lk.vs offset:0 atIndex:4];
                            [enc setBuffer:impl_->buf_agate offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:5];
                            [enc setBuffer:impl_->buf_attn offset:attn_out_off atIndex:6];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:7];
                            [enc setBytes:&aa length:sizeof(aa) atIndex:8];
                            [enc setBuffer:slots[s].tree_buf offset:0 atIndex:9];
                        } else {
                            [enc setComputePipelineState:impl_->pso_attn_fused_i8];
                            [enc setBuffer:impl_->buf_q offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:0];
                            [enc setBuffer:lk.k offset:0 atIndex:1];
                            [enc setBuffer:lk.v offset:0 atIndex:2];
                            [enc setBuffer:impl_->buf_agate offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:3];
                            [enc setBuffer:impl_->buf_attn offset:attn_out_off atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                            [enc setBuffer:slots[s].tree_buf offset:0 atIndex:7];
                        }
                        [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS >> 1, 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        any_non_fused = true;
                        impl_->encode_attn_split(enc,
                                                 (NSUInteger)s * 16ULL * MG_Q_DIM * 2,
                                                 (NSUInteger)s * po_slot_bytes,
                                                 (NSUInteger)s * pm_slot_bytes,
                                                 (NSUInteger)s * pm_slot_bytes,
                                                 lk, aa, use_nax_attn, slots[s].tree_buf);
                    }
                }
                barrier();
                if (batch_h512_all_short) {
                    uint32_t dr[2] = {MG_Q_DIM, M_tot};
                    [enc setComputePipelineState:impl_->pso_quant_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:2];
                    [enc setBytes:dr length:sizeof(dr) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else if (any_non_fused) {
                    for (int s = 0; s < C; ++s) {
                        if (slot_fused[s]) continue;
                        if (batch_w4a8) {
                            [enc setComputePipelineState:(batch_h512 ? impl_->pso_attn_reduce_gated_i8_h512 : impl_->pso_attn_reduce_gated_i8_g256)];
                            [enc setBuffer:impl_->buf_part_o offset:(NSUInteger)s * po_slot_bytes atIndex:0];
                            [enc setBuffer:impl_->buf_part_m offset:(NSUInteger)s * pm_slot_bytes atIndex:1];
                            [enc setBuffer:impl_->buf_part_l offset:(NSUInteger)s * pm_slot_bytes atIndex:2];
                            [enc setBuffer:impl_->buf_agate  offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:3];
                            [enc setBuffer:impl_->buf_attn   offset:(NSUInteger)s * 16ULL * MG_Q_DIM atIndex:4];
                            [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                            [enc setBytes:&aa_slots[s] length:sizeof(MgAttnArgs) atIndex:6];
                            if (batch_h512) {
                                [enc dispatchThreadgroups:MTLSizeMake(16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            } else {
                                [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS >> 1, 16u, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            }
                        } else {
                            [enc setComputePipelineState:impl_->pso_attn_reduce_gated];
                            [enc setBuffer:impl_->buf_part_o offset:(NSUInteger)s * po_slot_bytes atIndex:0];
                            [enc setBuffer:impl_->buf_part_m offset:(NSUInteger)s * pm_slot_bytes atIndex:1];
                            [enc setBuffer:impl_->buf_part_l offset:(NSUInteger)s * pm_slot_bytes atIndex:2];
                            [enc setBuffer:impl_->buf_agate  offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:3];
                            [enc setBuffer:impl_->buf_attn   offset:(NSUInteger)s * 16ULL * MG_Q_DIM * 2 atIndex:4];
                            [enc setBytes:&aa_slots[s] length:sizeof(MgAttnArgs) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(MG_HEADS, 16u, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        }
                    }
                    barrier();
                }

                // O_proj -> upd -> Post+Pre Norm on all M_tot rows
                if (batch_direct) {
                    impl_->encode_h512_pf(enc, batch_h512_all_short ? impl_->buf_xnorm : impl_->buf_attn, 0, impl_->buf_act_sc, 0, lw.o_proj, impl_->buf_upd, 0, M_tot, MG_HIDDEN, MG_Q_DIM);
                    barrier();
                    MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_post_add_pre_i8_h512];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                    [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                    [enc setBytes:&na length:sizeof(na) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    barrier();
                } else if (batch_w4a8) {
                    impl_->encode_w4a8_sk_raw(enc, batch_h512_all_short ? impl_->buf_xnorm : impl_->buf_attn, 0, impl_->buf_act_sc, 0, lw.o_proj, 0, M_tot, MG_HIDDEN, MG_Q_DIM, sk_o);
                    barrier();
                    MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:(batch_h512 ? impl_->pso_sk_post_add_pre_i8_h512 : impl_->pso_sk_post_add_pre_i8_g256)];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                    [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                    [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                    [enc setBytes:&na length:sizeof(na) atIndex:6];
                    [enc setBytes:&sk_o length:sizeof(sk_o) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(batch_h512 ? 416 : 256, 1, 1)];
                    barrier();
                } else {
                    if (lw.o_proj.dtype == MGQ_I4_G128 || lw.o_proj.dtype == MGQ_I4_G256) {
                        MgGemmArgs oa{M_pad, MG_HIDDEN, MG_Q_DIM, sk_o};
                        [enc setComputePipelineState:(lw.o_proj.dtype == MGQ_I4_G256 ? impl_->pso_i4_g256_nax_32x32_sk : impl_->pso_i4_nax_32x32_sk)];
                        [enc setBuffer:impl_->buf_attn offset:0 atIndex:0];
                        [enc setBuffer:lw.o_proj.buf offset:lw.o_proj.offset atIndex:1];
                        [enc setBuffer:lw.o_proj.buf offset:lw.o_proj.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                        [enc setBytes:&oa length:sizeof(oa) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 31) / 32, M_pad / 32, sk_o)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();
                        uint32_t o4 = (M_pad * MG_HIDDEN) >> 2;
                        [enc setComputePipelineState:impl_->pso_sk_reduce_bf16];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBytes:&oa length:sizeof(oa) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((o4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        impl_->encode_linear(enc, impl_->buf_attn, 0, lw.o_proj, impl_->buf_upd, 0, M_tot, MG_HIDDEN, MG_Q_DIM, false);
                    }
                    barrier();
                    MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, 1};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_attn_ln.buf offset:lw.post_attn_ln.offset atIndex:2];
                    [enc setBuffer:lw.pre_ffn_ln.buf offset:lw.pre_ffn_ln.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }

                // MLP Gate + Up CONCURRENTLY -> FUSED SwiGLU (+ I8) -> MLP Down
                if (batch_direct) {
                    impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, impl_->buf_mgate, 0, M_tot, MG_INTERMEDIATE, MG_HIDDEN);
                    impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   impl_->buf_mup,   0, M_tot, MG_INTERMEDIATE, MG_HIDDEN);
                    barrier();
                    uint32_t dr[2] = {MG_INTERMEDIATE, M_tot};
                    [enc setComputePipelineState:impl_->pso_swiglu_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:dr length:sizeof(dr) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    barrier();
                } else if (batch_h512 && sk_mlp == 1u) {
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, 0, M_tot, MG_INTERMEDIATE, MG_HIDDEN, 1u, impl_->buf_mgate, true);
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   0, M_tot, MG_INTERMEDIATE, MG_HIDDEN, 1u, impl_->buf_mup,   true);
                    barrier();
                    uint32_t dr[2] = {MG_INTERMEDIATE, M_tot};
                    [enc setComputePipelineState:impl_->pso_swiglu_bf16_i8_h512];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:dr length:sizeof(dr) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    barrier();
                } else if (batch_w4a8) {
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_gate, 0,           M_tot, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp);
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, lw.mlp_up,   kMlpSkBytes, M_tot, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp);
                    barrier();
                    MgGemmArgs ma{M_tot, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp};
                    [enc setComputePipelineState:(batch_h512 ? impl_->pso_sk_reduce_swiglu_i8_h512 : impl_->pso_sk_reduce_swiglu_i8_g256)];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_sk_part offset:kMlpSkBytes atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    if (batch_h512) {
                        [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(((MG_INTERMEDIATE >> 8) + 7) / 8, M_tot, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    barrier();
                } else if (lw.mlp_gate.dtype == MGQ_I4_G128 || lw.mlp_gate.dtype == MGQ_I4_G256) {
                    MgGemmArgs ma{M_pad, MG_INTERMEDIATE, MG_HIDDEN, sk_mlp};
                    [enc setComputePipelineState:(lw.mlp_gate.dtype == MGQ_I4_G256 ? impl_->pso_i4_g256_nax_32x32_sk : impl_->pso_i4_nax_32x32_sk)];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                    [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.offset atIndex:1];
                    [enc setBuffer:lw.mlp_gate.buf offset:lw.mlp_gate.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 31) / 32, M_pad / 32, sk_mlp)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.offset atIndex:1];
                    [enc setBuffer:lw.mlp_up.buf offset:lw.mlp_up.sb_offset atIndex:2];
                    [enc setBuffer:impl_->buf_sk_part offset:kMlpSkBytes atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((MG_INTERMEDIATE + 31) / 32, M_pad / 32, sk_mlp)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    barrier();

                    uint32_t m4 = (M_pad * MG_INTERMEDIATE) >> 2;
                    [enc setComputePipelineState:impl_->pso_sk_reduce_swiglu];
                    [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_sk_part offset:kMlpSkBytes atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((m4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                } else {
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_gate, impl_->buf_mgate, 0, M_tot, MG_INTERMEDIATE, MG_HIDDEN, false);
                    impl_->encode_linear(enc, impl_->buf_xnorm, 0, lw.mlp_up,   impl_->buf_mup,   0, M_tot, MG_INTERMEDIATE, MG_HIDDEN, false);
                    barrier();
                    uint32_t count4 = (M_tot * MG_INTERMEDIATE) >> 2;
                    [enc setComputePipelineState:impl_->pso_swiglu];
                    [enc setBuffer:impl_->buf_mgate offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_mup offset:0 atIndex:1];
                    [enc setBuffer:impl_->buf_mact offset:0 atIndex:2];
                    [enc setBytes:&count4 length:sizeof(count4) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((count4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                int sw_tidx = Impl::tap_index_for_layer(l);
                bool sw_fused_tap = false;
                if (batch_direct) {
                    impl_->encode_h512_pf(enc, impl_->buf_mact, 0, impl_->buf_act_sc, 0, lw.mlp_down, impl_->buf_upd, 0, M_tot, MG_HIDDEN, MG_INTERMEDIATE);
                    barrier();
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    if (sw_tidx >= 0) {
                        uint32_t ti = (uint32_t)sw_tidx;
                        [enc setComputePipelineState:impl_->pso_post_add_pre_i8_h512_tap];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc setBuffer:impl_->df_taps offset:0 atIndex:7];
                        [enc setBytes:&ti length:sizeof(ti) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                        sw_fused_tap = true;
                    } else {
                        [enc setComputePipelineState:impl_->pso_post_add_pre_i8_h512];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                    }
                    barrier();
                } else if (batch_w4a8) {
                    impl_->encode_w4a8_sk_raw(enc, impl_->buf_mact, 0, impl_->buf_act_sc, 0, lw.mlp_down, 0, M_tot, MG_HIDDEN, MG_INTERMEDIATE, sk_down);
                    barrier();
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    if (batch_h512 && sw_tidx >= 0) {
                        uint32_t ti = (uint32_t)sw_tidx;
                        [enc setComputePipelineState:impl_->pso_sk_post_add_pre_i8_h512_tap];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc setBytes:&sk_down length:sizeof(sk_down) atIndex:7];
                        [enc setBuffer:impl_->df_taps offset:0 atIndex:8];
                        [enc setBytes:&ti length:sizeof(ti) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(416, 1, 1)];
                        sw_fused_tap = true;
                    } else {
                        [enc setComputePipelineState:(batch_h512 ? impl_->pso_sk_post_add_pre_i8_h512 : impl_->pso_sk_post_add_pre_i8_g256)];
                        [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:1];
                        [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                        [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                        [enc setBuffer:impl_->buf_act_sc offset:0 atIndex:5];
                        [enc setBytes:&na length:sizeof(na) atIndex:6];
                        [enc setBytes:&sk_down length:sizeof(sk_down) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(batch_h512 ? 416 : 256, 1, 1)];
                    }
                    barrier();
                } else {
                    if (lw.mlp_down.dtype == MGQ_I4_G128 || lw.mlp_down.dtype == MGQ_I4_G256) {
                        MgGemmArgs da{M_pad, MG_HIDDEN, MG_INTERMEDIATE, sk_down};
                        [enc setComputePipelineState:(lw.mlp_down.dtype == MGQ_I4_G256 ? impl_->pso_i4_g256_nax_32x32_sk : impl_->pso_i4_nax_32x32_sk)];
                        [enc setBuffer:impl_->buf_mact offset:0 atIndex:0];
                        [enc setBuffer:lw.mlp_down.buf offset:lw.mlp_down.offset atIndex:1];
                        [enc setBuffer:lw.mlp_down.buf offset:lw.mlp_down.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:3];
                        [enc setBytes:&da length:sizeof(da) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_HIDDEN + 31) / 32, M_pad / 32, sk_down)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        barrier();

                        uint32_t d4 = (M_pad * MG_HIDDEN) >> 2;
                        [enc setComputePipelineState:impl_->pso_sk_reduce_bf16];
                        [enc setBuffer:impl_->buf_sk_part offset:0 atIndex:0];
                        [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                        [enc setBytes:&da length:sizeof(da) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((d4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        impl_->encode_linear(enc, impl_->buf_mact, 0, lw.mlp_down, impl_->buf_upd, 0, M_tot, MG_HIDDEN, MG_INTERMEDIATE, false);
                    }
                    barrier();
                    bool last_l = (l == MG_LAYERS - 1);
                    const WeightView& next_pre = last_l ? impl_->final_norm : impl_->layers[l + 1].input_ln;
                    MgNormArgs na{MG_HIDDEN, M_tot, MG_RMS_EPS, MG_POST_NORM_EPS, last_l ? 0u : 1u};
                    [enc setComputePipelineState:impl_->pso_post_add_pre];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_upd offset:0 atIndex:1];
                    [enc setBuffer:lw.post_ffn_ln.buf offset:lw.post_ffn_ln.offset atIndex:2];
                    [enc setBuffer:next_pre.buf offset:next_pre.offset atIndex:3];
                    [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:4];
                    [enc setBytes:&na length:sizeof(na) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    barrier();
                }
                if (sw_tidx >= 0 && !sw_fused_tap) {
                    DfTapArgsHost ta{M_tot, (uint32_t)sw_tidx};
                    [enc setComputePipelineState:impl_->pso_df_tap];
                    [enc setBuffer:impl_->buf_h offset:0 atIndex:0];
                    [enc setBuffer:impl_->df_taps offset:0 atIndex:1];
                    [enc setBytes:&ta length:sizeof(ta) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(((MG_HIDDEN >> 2) + 63) / 64, (M_tot + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    barrier();
                }
            }

            // Batched LM_head + Argmax on ALL M_tot rows (Wave 22A Fused Tile-Argmax!)
            {
                static const bool fuse_lm_sw = !getenv("MG_FUSE_LM_ARGMAX") || atoi(getenv("MG_FUSE_LM_ARGMAX")) != 0;
                if (batch_h512 && fuse_lm_sw && impl_->lm_head.dtype == MGQ_I8_H512) {
                    impl_->encode_h512_lm_argmax(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0,
                                                 impl_->buf_logits, impl_->buf_out_tok,
                                                 M_tot, MG_VOCAB, MG_HIDDEN);
                } else {
                    if (batch_direct) {
                        impl_->encode_h512_pf(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, impl_->lm_head, impl_->buf_logits, 0, M_tot, MG_VOCAB, MG_HIDDEN, /*out_f32=*/true);
                    } else if (batch_w4a8) {
                        impl_->encode_w4a8_sk_raw(enc, impl_->buf_xnorm, 0, impl_->buf_act_sc, 0, impl_->lm_head, 0, M_tot, MG_VOCAB, MG_HIDDEN, 1u, impl_->buf_logits);
                    } else {
                        MgGemmArgs la{M_pad, MG_VOCAB, MG_HIDDEN, 1u};
                        [enc setComputePipelineState:(impl_->lm_head.dtype == MGQ_I8_G256 ? impl_->pso_i8_g256_nax_32x32_f32 : impl_->pso_i8_nax_32x32_f32)];
                        [enc setBuffer:impl_->buf_xnorm offset:0 atIndex:0];
                        [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.offset atIndex:1];
                        [enc setBuffer:impl_->lm_head.buf offset:impl_->lm_head.sb_offset atIndex:2];
                        [enc setBuffer:impl_->buf_logits offset:0 atIndex:3];
                        [enc setBytes:&la length:sizeof(la) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((MG_VOCAB + 31) / 32, M_pad / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    barrier();

                    MgSoftcapArgs sa{MG_VOCAB, M_tot, MG_OUT_MULT, MG_SOFTCAP};
                    [enc setComputePipelineState:impl_->pso_softcap_argmax];
                    [enc setBuffer:impl_->buf_logits offset:0 atIndex:0];
                    [enc setBuffer:impl_->buf_out_tok offset:0 atIndex:1];
                    [enc setBytes:&sa length:sizeof(sa) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(M_tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            tot_verify_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (pending_draft_cb != nil) {
                tot_draft_gpu_ms += (pending_draft_cb.GPUEndTime - pending_draft_cb.GPUStartTime) * 1000.0;
                pending_draft_cb = nil;
            }
            if (sw_gpu_pipe) {
                for (int s = 0; s < C; ++s) {
                    if (!slots[s].done) std::memcpy(&slots[s].tree, slots[s].tree_buf.contents, sizeof(MgTreeOut));
                }
            }
            std::memcpy(preds.data(), impl_->buf_out_tok.contents, M_tot * sizeof(uint32_t));
            tot_verify_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tva).count() * 1000.0;
        }

        // 3b. Per-slot exact tree walk + Prompt-Copy decision
        std::fill(n_commit.begin(), n_commit.end(), 0u);
        std::fill(needs_compact.begin(), needs_compact.end(), (uint8_t)0);
        std::fill(use_copy.begin(), use_copy.end(), (uint8_t)0);

        bool any_left = false;
        for (int s = 0; s < C; ++s) {
            if (slots[s].done) continue;
            const uint32_t* spreds = preds.data() + s * 16;
            uint32_t cur = 0;
            uint32_t nc = 0;
            win_rows[s][nc++] = 0;
            while (nc < 16) {
                uint32_t ttok = spreds[cur];
                int found = -1;
                for (uint32_t c = cur + 1; c < 16; ++c) {
                    if (slots[s].tree.parent[c] == cur && slots[s].tree.tokens[c] == ttok) { found = (int)c; break; }
                }
                if (found < 0) break;
                cur = (uint32_t)found;
                if (cur != nc) needs_compact[s] = true;
                win_rows[s][nc++] = cur;
            }
            n_commit[s] = nc;
            for (uint32_t i = 0; i < nc && (int)outs[s].size() < max_new_tokens; ++i) {
                uint32_t em = spreds[win_rows[s][i]];
                outs[s].push_back(em);
                slots[s].history.push_back(em);
                if (!ignore_eos && (em == 200001u || em == 200008u)) { slots[s].done = true; break; }
            }
            slots[s].cur_pos = pos0_arr[s] + nc;
            slots[s].anchor = spreds[cur];
            if (slots[s].last_was_copy) {
                if (nc >= 8) ++slots[s].copy_streak;
                else { slots[s].copy_streak = 0; if (nc <= 2) slots[s].copy_cooldown = 3; }
            } else {
                slots[s].copy_streak = 0;
                if (slots[s].copy_cooldown > 0) --slots[s].copy_cooldown;
            }
            if ((int)outs[s].size() >= max_new_tokens) slots[s].done = true;
            if (!slots[s].done) {
                any_left = true;
                use_copy[s] = try_copy_slot(slots[s], next_trees[s]);
            }
        }
        ++spec_steps;
        if (!any_left) break;

        // 3c. ONE Merged Batched Ctx-Update + TRUE BATCHED DFlash-2 Draft CB (1 weight sweep for ALL slots!)
        @autoreleasepool {
            auto tda = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [impl_->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            std::vector<uint32_t> ctx_slot_ids(C), ctx_n_commits(C), ctx_pos0s(C);
            std::vector<id<MTLBuffer> __strong *> ctx_kc_p(C), ctx_vc_p(C);
            int n_ctx = 0;

            std::vector<int> df_slots(C);
            std::vector<uint32_t> df_anch(C), df_pos(C);
            std::vector<id<MTLBuffer> __strong *> df_kc_p(C), df_vc_p(C);
            std::vector<id<MTLBuffer>> df_to(C);
            int n_df = 0;

            for (int s = 0; s < C; ++s) {
                if (slots[s].done) continue;
                if (needs_compact[s]) {
                    MgCompactArgs ca{};
                    ca.n_commit = n_commit[s]; ca.pos0 = pos0_arr[s];
                    for (uint32_t i = 0; i < 16; ++i) ca.win_rows[i] = (i < n_commit[s]) ? win_rows[s][i] : i;
                    for (uint32_t l = 0; l < MG_LAYERS; ++l) {
                        impl_->encode_compact_kv(enc, slots[s].kv[l], ca);
                    }
                }
                ctx_slot_ids[n_ctx]  = (uint32_t)s;
                ctx_n_commits[n_ctx] = n_commit[s];
                ctx_pos0s[n_ctx]     = pos0_arr[s];
                ctx_kc_p[n_ctx]      = slots[s].df_kc;
                ctx_vc_p[n_ctx]      = slots[s].df_vc;
                ++n_ctx;

                if (!use_copy[s]) {
                    df_slots[n_df] = s;
                    df_anch[n_df]  = slots[s].anchor;
                    df_pos[n_df]   = slots[s].cur_pos;
                    df_kc_p[n_df]  = slots[s].df_kc;
                    df_vc_p[n_df]  = slots[s].df_vc;
                    df_to[n_df]    = slots[s].tree_buf;
                    ++n_df;
                }
            }
            if (n_ctx > 0) {
                impl_->encode_df_context_update_batch(enc, n_ctx, ctx_slot_ids.data(), ctx_n_commits.data(), ctx_pos0s.data(), win_rows, ctx_kc_p.data(), ctx_vc_p.data());
            }
            if (n_df > 0) {
                impl_->encode_df_draft_batch(enc, n_df, df_anch.data(), df_pos.data(), df_kc_p.data(), df_vc_p.data(), df_to.data());
            }
            for (int s = 0; s < C; ++s) {
                if (slots[s].done) continue;
                if (use_copy[s]) {
                    slots[s].tree = next_trees[s];
                    if (sw_gpu_pipe) std::memcpy(slots[s].tree_buf.contents, &next_trees[s], sizeof(MgTreeOut));
                }
                slots[s].last_was_copy = use_copy[s];
            }
            [enc endEncoding];
            if (sw_gpu_pipe) {
                [cb encodeSignalEvent:impl_->pipe_event value:++impl_->pipe_val];
                [cb commit];
                pending_draft_cb = cb;
            } else {
                [cb commit]; [cb waitUntilCompleted];
                tot_draft_gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                for (int s = 0; s < C; ++s) {
                    if (slots[s].done) continue;
                    if (!use_copy[s]) std::memcpy(&slots[s].tree, slots[s].tree_buf.contents, sizeof(MgTreeOut));
                }
            }
            tot_draft_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - tda).count() * 1000.0;
        }
    }

    double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    int total_gen = 0;
    for (int s = 0; s < C; ++s) total_gen += (int)outs[s].size();
    int total_dec = std::max(0, total_gen - C);
    if (spec_steps > 0) {
        printf("[batch C=%d profile] Avg Verify CB (M=%u): %.2f ms (GPU %.2f ms) | Avg Draft+Ctx CB: %.2f ms (GPU %.2f ms) | Total/step: %.2f ms (pipe=%d)\n",
               C, M_tot, tot_verify_ms / spec_steps, tot_verify_gpu_ms / spec_steps,
               tot_draft_ms / spec_steps, tot_draft_gpu_ms / spec_steps,
               (tot_verify_ms + tot_draft_ms) / spec_steps, (int)sw_gpu_pipe);
    }
    if (stats) {
        stats->concurrency = C;
        stats->total_prompt_tokens = total_prompt_toks;
        stats->total_gen_tokens = total_gen;
        stats->prefill_ms = prefill_s * 1000.0;
        stats->prefill_tps = (prefill_s > 0.0) ? (total_prompt_toks / prefill_s) : 0.0;
        stats->decode_ms = dec_s * 1000.0;
        stats->agg_decode_tps = (dec_s > 0.0) ? (total_dec / dec_s) : 0.0;
        stats->per_slot_tps = stats->agg_decode_tps / C;
        stats->spec_steps = spec_steps;
        stats->mean_accept_per_slot = (spec_steps > 0) ? ((double)total_dec / (spec_steps * C)) : 1.0;
    }
    return outs;
}

} // namespace mg
