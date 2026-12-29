// Muse Glimmer 1.5 compile-time architecture constants & Metal shader shared structs
#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

inline float mg_sigmoid(float x) {
    return 1.0f / (1.0f + precise::exp(-x));
}

inline float mg_silu(float x) {
    return x * mg_sigmoid(x);
}

inline float4 mg_load_bf16x4(device const bfloat* p) {
    const uint2 u = *reinterpret_cast<device const uint2*>(p);
    return float4(float2(as_type<bfloat2>(u.x)), float2(as_type<bfloat2>(u.y)));
}

inline uint2 mg_pack_bf16x4(float4 v) {
    return uint2(
        as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
        as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}
#else
#include <cstdint>
using uint = uint32_t;
#endif

// Exact Muse-Glimmer-1.5-30B constants (hardcoded for zero-branch register optimization)
#define MG_LAYERS            52u
#define MG_HIDDEN            6656u
#define MG_INTERMEDIATE      19968u
#define MG_HEADS             32u
#define MG_KV_HEADS          2u
#define MG_GQA_RATIO         16u
#define MG_HEAD_DIM          128u
#define MG_Q_DIM             4096u   // 32 * 128
#define MG_KV_DIM            256u    // 2 * 128
#define MG_VOCAB             202048u
#define MG_SLIDING_WINDOW    2048u
#define MG_ROPE_THETA        500000.0f
#define MG_RMS_EPS           1e-5f
#define MG_POST_NORM_EPS     1e-8f
#define MG_QK_SCALE          3.87f
#define MG_OUT_MULT          0.19611613513818404f
#define MG_SOFTCAP           20.0f

struct MgGemmArgs {
    uint M;
    uint N;
    uint K;
    uint split_k;
};

struct MgNormArgs {
    uint D;
    uint rows;
    float eps;
    float post_eps;
    uint pre_is_gemma; // 1 = (1+w), 0 = plain w
};

struct MgQkRopeArgs {
    uint rows;
    uint start_pos;
    uint kv_stride;      // max_ctx (full) or ring_size (sliding)
    uint ring_mask;      // 0 (full) or ring_size - 1 (sliding)
    float theta;         // 0.0f for NoPE (every 4th layer: 3,7,11,...,51), 500000.0f for RoPE
    uint is_tree;        // 0 = linear sequential, 1 = up to 32-node tree (RoPE uses start_pos + tree_depth[r], KV stored at start_pos + r)
    uint tree_depth[32];
};

struct MgAttnArgs {
    uint rows;
    uint start_pos;
    uint kv_stride;
    uint ring_mask;
    uint window;         // 2048 for sliding, 0 for full
    uint splits;         // Split-K count across KV sequence
    float sm_scale;      // 1.0f / sqrt(128.0f) = 0.0883883476f (qk_scale already baked into Q)
    uint is_tree;        // 0 = causal linear, 1 = tree ancestor mask over rows 0..31
    uint tree_depth[32];
    uint tree_mask[32];  // bit t set iff tree node t is an ancestor of tree node r (including r)
    uint sc_row_off;     // batched I8_G128 scale row offset (0 for single slot)
    uint sc_row_stride;  // batched I8_G128 scale row stride (0 -> a.rows)
};

struct MgTreeOut {
    uint tokens[32];     // tokens[0] = anchor, tokens[1..n_nodes-1] = adaptive tree drafts
    uint parent[32];     // parent[0] = 0xffffffff, parent[k] < k
    uint depth[32];      // depth[0] = 0, depth[k] in 1..15
    uint anc_mask[32];   // bitmask of ancestors including self (32 bits -> up to 32 nodes!)
    uint n_nodes;        // 16 (high-confidence code / Prompt-Copy) or 32 (branching prose/chat tree!)
    uint pad[3];
};

struct MgCompactArgs {
    uint n_commit;
    uint pos0;
    uint ring_mask;
    uint pad;
    uint win_rows[16];   // strictly increasing: win_rows[i] >= i
};

struct MgSoftcapArgs {
    uint vocab;
    uint rows;
    float out_mult;
    float softcap;
};
