// Muse Glimmer 1.5 GQA=16 Split-K FlashAttention (Decode + Causal Prefill)
// Supports both sliding_attention (W=2048 ring buffer) and full_attention (linear KV).
#include "mg_common.h"

// -----------------------------------------------------------------------------
// 1. GQA=16 Split-K FlashAttention (reads each K/V vector ONCE and shares across
//    4 simdgroups x 4 heads = 16 Q heads simultaneously in registers!)
//    Grid: (MG_KV_HEADS = 2, rows, splits), TG: (128, 1, 1) -> 4 simdgroups of 32 lanes
//    Each lane holds 4 elements of head_dim=128 (32 * 4 = 128).
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_gqa16_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* part_o [[buffer(3)]],     // [rows, 32, splits, 128]
    device float* part_m [[buffer(4)]],     // [rows, 32, splits]
    device float* part_l [[buffer(5)]],     // [rows, 32, splits]
    constant MgAttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint kvh = tg.x;
    const uint r   = tg.y;
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || r >= a.rows || sp >= a.splits) return;

    const uint q_pos = a.start_pos + r;
    const bool is_sliding = (a.ring_mask != 0u);
    const uint k_min = (is_sliding && (q_pos + 1u) > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint k_end = q_pos + 1u;
    const uint total_k = k_end - k_min;

    const uint chunk = (total_k + a.splits - 1u) / a.splits;
    const uint sp_start = k_min + sp * chunk;
    const uint sp_end   = min(sp_start + chunk, k_end);

    // Each simdgroup owns 4 Q heads out of the 16 heads belonging to kvh
    const uint h0 = kvh * MG_GQA_RATIO + sg * 4u;

    if (sp_start >= sp_end) {
        if (lane == 0u) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const ulong idx = (ulong(r) * MG_HEADS + (h0 + i)) * a.splits + sp;
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    // Load 4 Q heads into registers (each lane holds 4 floats -> 128 dims across 32 lanes)
    float4 qv[4];
    float4 ov[4];
    float mv[4];
    float lv[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        device const bfloat* qh = q + (ulong(r) * MG_HEADS + (h0 + i)) * MG_HEAD_DIM + (lane << 2);
        qv[i] = mg_load_bf16x4(qh) * a.sm_scale;
        ov[i] = float4(0.0f);
        mv[i] = -INFINITY;
        lv[i] = 0.0f;
    }

    // Stream K and V ONCE for all 4 Q heads in this simdgroup (and L1-shared across all 4 simdgroups = 16 Q heads!)
    for (uint kp = sp_start; kp < sp_end; ++kp) {
        const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
        const ulong kv_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (lane << 2);
        const float4 kv = mg_load_bf16x4(k_cache + kv_off);
        const float4 vv = mg_load_bf16x4(v_cache + kv_off);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const float score = simd_sum(dot(qv[i], kv));
            const float m_new = max(mv[i], score);
            const float alpha = precise::exp(mv[i] - m_new);
            const float p     = precise::exp(score - m_new);
            ov[i] = ov[i] * alpha + vv * p;
            lv[i] = lv[i] * alpha + p;
            mv[i] = m_new;
        }
    }

    // Write partial (o, m, l)
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const ulong idx = (ulong(r) * MG_HEADS + (h0 + i)) * a.splits + sp;
        if (lane == 0u) {
            part_m[idx] = mv[i];
            part_l[idx] = lv[i];
        }
        device float* po = part_o + idx * MG_HEAD_DIM + (lane << 2);
        po[0] = ov[i].x;
        po[1] = ov[i].y;
        po[2] = ov[i].z;
        po[3] = ov[i].w;
    }
}

// -----------------------------------------------------------------------------
// 2. Split-K Attention Reduction -> bfloat attn_out[rows, 32, 128]
//    Grid: (MG_HEADS = 32, rows, 1), TG: (32, 1, 1) (each lane handles 4 dims)
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(32)]]
void mg_attn_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant MgAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= MG_HEADS || r >= a.rows) return;

    const ulong base_idx = (ulong(r) * MG_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) {
        m_max = max(m_max, part_m[base_idx + sp]);
    }

    float l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    for (uint sp = 0u; sp < a.splits; ++sp) {
        const float pm = part_m[base_idx + sp];
        if (pm == -INFINITY) continue;
        const float w = precise::exp(pm - m_max);
        l_tot += part_l[base_idx + sp] * w;
        device const float* po = part_o + (base_idx + sp) * MG_HEAD_DIM + (lane << 2);
        o_tot += float4(po[0], po[1], po[2], po[3]) * w;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    device uint2* dst = reinterpret_cast<device uint2*>(out + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM);
    dst[lane] = mg_pack_bf16x4(o_tot * inv_l);
}

// -----------------------------------------------------------------------------
// 3. FUSED Split-K Attention Reduction + Sigmoid Gate -> bfloat attn_out[rows, 32, 128]
//    Eliminates 52 separate mg_sigmoid_mul dispatches + 52 barriers per step!
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(32)]]
void mg_attn_reduce_gated(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const bfloat* gate  [[buffer(3)]],
    device bfloat* out         [[buffer(4)]],
    constant MgAttnArgs& a     [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= MG_HEADS || r >= a.rows) return;

    const ulong base_idx = (ulong(r) * MG_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) {
        m_max = max(m_max, part_m[base_idx + sp]);
    }

    float l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    for (uint sp = 0u; sp < a.splits; ++sp) {
        const float pm = part_m[base_idx + sp];
        if (pm == -INFINITY) continue;
        const float w = precise::exp(pm - m_max);
        l_tot += part_l[base_idx + sp] * w;
        device const float* po = part_o + (base_idx + sp) * MG_HEAD_DIM + (lane << 2);
        o_tot += float4(po[0], po[1], po[2], po[3]) * w;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const ulong off = (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
    const float4 g = mg_load_bf16x4(gate + off + (lane << 2));
    const float4 sg = 1.0f / (1.0f + precise::exp(-g));
    device uint2* dst = reinterpret_cast<device uint2*>(out + off);
    dst[lane] = mg_pack_bf16x4((o_tot * inv_l) * sg);
}
