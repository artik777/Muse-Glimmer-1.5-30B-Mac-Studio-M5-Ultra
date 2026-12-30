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
    device const MgTreeOut* tree_buf [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint kvh = tg.x;
    const uint r   = tg.y;
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || r >= a.rows || sp >= a.splits) return;

    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint t_dep = tree_gpu ? tree_buf->depth[r] : a.tree_depth[r];
    const uint q_pos = a.is_tree ? (a.start_pos + t_dep) : (a.start_pos + r);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint k_min = (is_sliding && (q_pos + 1u) > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint k_end = a.is_tree ? (a.start_pos + a.rows) : (q_pos + 1u);
    const uint total_k = k_end - k_min;
    const uint r_mask = a.is_tree ? (tree_gpu ? tree_buf->anc_mask[r] : a.tree_mask[r]) : 0xffffffffu;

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
    constexpr float LOG2E = 1.4426950408889634f;
    const uint past_end = a.is_tree ? min(sp_end, a.start_pos) : sp_end;
    for (uint kp = sp_start; kp < past_end; ++kp) {
        const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
        const ulong kv_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (lane << 2);
        const float4 kv = mg_load_bf16x4(k_cache + kv_off);
        const float4 vv = mg_load_bf16x4(v_cache + kv_off);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const float score = simd_sum(dot(qv[i], kv));
            const float m_new = max(mv[i], score);
            const float alpha = fast::exp2((mv[i] - m_new) * LOG2E);
            const float p     = fast::exp2((score - m_new) * LOG2E);
            ov[i] = ov[i] * alpha + vv * p;
            lv[i] = lv[i] * alpha + p;
            mv[i] = m_new;
        }
    }
    if (a.is_tree && sp_end > a.start_pos) {
        const uint t_start = max(sp_start, a.start_pos);
        for (uint kp = t_start; kp < sp_end; ++kp) {
            const uint tr = kp - a.start_pos;
            if (((r_mask >> tr) & 1u) == 0u) continue;
            const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
            const ulong kv_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (lane << 2);
            const float4 kv = mg_load_bf16x4(k_cache + kv_off);
            const float4 vv = mg_load_bf16x4(v_cache + kv_off);

            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float score = simd_sum(dot(qv[i], kv));
                const float m_new = max(mv[i], score);
                const float alpha = fast::exp2((mv[i] - m_new) * LOG2E);
                const float p     = fast::exp2((score - m_new) * LOG2E);
                ov[i] = ov[i] * alpha + vv * p;
                lv[i] = lv[i] * alpha + p;
                mv[i] = m_new;
            }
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

// 3b. Fused Attention Reduce + Sigmoid Gate + Zero-Barrier Per-Head (G=128) I8 Quantization!
//     Each head (128 elements) is literally 1 simdgroup (32 lanes x 4) -> 1 exact I8_G128 group!
[[kernel, max_total_threads_per_threadgroup(32)]]
void mg_attn_reduce_gated_i8(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const bfloat* gate  [[buffer(3)]],
    device char4* out_i8       [[buffer(4)]],
    device float* out_sc       [[buffer(5)]], // [MG_HEADS=32, rows]
    constant MgAttnArgs& a     [[buffer(6)]],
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
    const float4 yv = (o_tot * inv_l) * sg;
    const float am = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    out_i8[(off >> 2) + lane] = char4(
        int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) {
        const uint stride = (a.sc_row_stride != 0u) ? a.sc_row_stride : a.rows;
        out_sc[ulong(h) * stride + a.sc_row_off + r] = gsc;
    }
}

// 3c. Fused Attention Reduce + Sigmoid Gate + Paired-Head (G=256) I8 Quantization!
//     Grid: (MG_HEADS/2 = 16, rows, 1), TG: (64, 1, 1) -> 2 simdgroups = 2 heads = 256 elements = 1 G256 group!
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_attn_reduce_gated_i8_g256(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const bfloat* gate  [[buffer(3)]],
    device char4* out_i8       [[buffer(4)]],
    device float* out_sc       [[buffer(5)]], // [16, rows]
    constant MgAttnArgs& a     [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[2];
    const uint p = tg.x;
    const uint r = tg.y;
    if (p >= (MG_HEADS >> 1) || r >= a.rows) return;
    const uint h = (p << 1) + sg;

    const ulong base_idx = (ulong(r) * MG_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base_idx + sp]);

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
    const float4 s_g = 1.0f / (1.0f + precise::exp(-g));
    const float4 yv = (o_tot * inv_l) * s_g;
    const float am_sg = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
    if (lane == 0u) sm_am[sg] = am_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float am = max(sm_am[0], sm_am[1]);
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    out_i8[(off >> 2) + lane] = char4(
        int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
    if (sg == 0u && lane == 0u) {
        const uint stride = (a.sc_row_stride != 0u) ? a.sc_row_stride : a.rows;
        out_sc[ulong(p) * stride + a.sc_row_off + r] = gsc;
    }
}

// 3d. Wave 15 (MGQ4v4): Fused Attention Reduce + Sigmoid Gate + Block-512 RHT + Per-Row I8 Quantization!
//     Grid: (rows, 1, 1), TG: (256, 1, 1) -> 8 simdgroups x 512 elems (4 heads/sg) = 4096 = Q_DIM!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_attn_reduce_gated_i8_h512(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const bfloat* gate  [[buffer(3)]],
    device char4* out_i8       [[buffer(4)]],
    device float* out_sc       [[buffer(5)]], // [rows]
    constant MgAttnArgs& a     [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[8];
    if (r >= a.rows) return;
    const uint h = (sg << 2) + (lane >> 3);      // 4 heads per simdgroup, 8 lanes per head
    const uint d0 = (lane & 7u) << 4;            // 16 contiguous elements within head h

    const ulong base_idx = (ulong(r) * MG_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base_idx + sp]);

    float l_tot = 0.0f;
    float v[16];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) v[j] = 0.0f;

    for (uint sp = 0u; sp < a.splits; ++sp) {
        const float pm = part_m[base_idx + sp];
        if (pm == -INFINITY) continue;
        const float w = precise::exp(pm - m_max);
        l_tot += part_l[base_idx + sp] * w;
        device const float* po = part_o + (base_idx + sp) * MG_HEAD_DIM + d0;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) v[j] += po[j] * w;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const ulong off = (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM + d0;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 g4 = mg_load_bf16x4(gate + off + (k << 2));
        const float4 sg4 = 1.0f / (1.0f + precise::exp(-g4));
        v[k*4u+0u] = (v[k*4u+0u] * inv_l) * sg4.x;
        v[k*4u+1u] = (v[k*4u+1u] * inv_l) * sg4.y;
        v[k*4u+2u] = (v[k*4u+2u] * inv_l) * sg4.z;
        v[k*4u+3u] = (v[k*4u+3u] * inv_l) * sg4.w;
    }

    mg_rht512_reg(v, lane);
    float am = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    am = simd_max(am);
    if (lane == 0u) sm_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = (lane < 8u) ? sm_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    mg_store_i8x16(out_i8 + (off >> 2), v, inv);
    if (sg == 0u && lane == 0u) out_sc[a.sc_row_off + r] = gsc;
}

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// -----------------------------------------------------------------------------
// 4. Metal 4 NAX Split-K FlashAttention for GQA=16 (M<=16 Tree Verify & Long Context!)
//    Grid: (MG_KV_HEADS=2, 8 /* 2 Q-heads/TG */, splits), TG: (128, 1, 1)
//    Shares every 32-token K/V tile across 32 queries (32x less DRAM KV reads!)
//    128-thread parallel softmax (4 threads/row via simd_shuffle_xor, 100% ALU util!)
// -----------------------------------------------------------------------------
// Wave 19: 0 B Threadgroup SRAM Metal 4 NAX GQA=16 Multi-Row Split-K Attention (BF16 Sliding + Tree/Linear)!
// Packs ALL 16 GQA Q-heads of 1 row into 1 simdgroup (execution_simdgroup 16x32x128), R=2 rows/TG (TG=64).
// 8x fewer KV reads than 2-head/TG smKV Split-K, ZERO smKV copies, ZERO SRAM, ZERO inner barriers!
template <typename TQ, typename TK, typename TV, typename TO>
inline void mg_ft_bf16_tile(
    thread TQ& tQ, thread TK& tK, thread TV& tV, thread TO& O,
    float sm_scale, uint fn, uint valid_lo, uint valid_hi, uint bit_mask,
    bool is_interior, bool use_bitmask,
    thread float& m0, thread float& m1, thread float& l0, thread float& l1)
{
    using namespace mpp::tensor_ops;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr auto dS = matmul2d_descriptor(16, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto S = opS.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, float>();
    opS.run(tQ, tK, S);

    float x0 = -INFINITY, x1 = -INFINITY;
    uint ok_bits = 0xFFFFu;
    if (is_interior) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const float v = S[i] * sm_scale;
            S[i] = v;
            if (i & 4u) x1 = max(x1, v); else x0 = max(x0, v);
        }
    } else {
        ok_bits = 0u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const uint ck = ((i >> 3) << 4) + fn + (i & 3u);
            const bool ok = use_bitmask
                ? ((ck < valid_hi) && (((bit_mask >> (valid_lo + ck)) & 1u) != 0u))
                : (ck >= valid_lo && ck < valid_hi);
            const float v = ok ? (S[i] * sm_scale) : -INFINITY;
            S[i] = v;
            if (ok) {
                ok_bits |= (1u << i);
                if (i & 4u) x1 = max(x1, v); else x0 = max(x0, v);
            }
        }
    }
    x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
    x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
    x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
    x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

    const float nm0 = max(m0, x0);
    const float nm1 = max(m1, x1);
    const float f0 = (m0 == -INFINITY) ? 1.0f : ((x0 == -INFINITY) ? 1.0f : fast::exp2((m0 - nm0) * LOG2E));
    const float f1 = (m1 == -INFINITY) ? 1.0f : ((x1 == -INFINITY) ? 1.0f : fast::exp2((m1 - nm1) * LOG2E));

    float y0 = 0.0f, y1 = 0.0f;
    auto P = opS.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
        const float pv = (((ok_bits >> i) & 1u) != 0u)
            ? fast::exp2((S[i] - ((i & 4u) ? nm1 : nm0)) * LOG2E) : 0.0f;
        P[i] = bfloat(pv);
        if (i & 4u) y1 += pv; else y0 += pv;
    }
    if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 64u; ++i) O[i] *= (i & 4u) ? f1 : f0;
    }
    auto Pin = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P);
    opO.run(Pin, tV, O);

    y0 += simd_shuffle_xor(y0, ushort(1));
    y0 += simd_shuffle_xor(y0, ushort(8));
    y1 += simd_shuffle_xor(y1, ushort(1));
    y1 += simd_shuffle_xor(y1, ushort(8));
    if (x0 > -INFINITY) { l0 = fma(l0, f0, y0); m0 = nm0; }
    if (x1 > -INFINITY) { l1 = fma(l1, f1, y1); m1 = nm1; }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_gqa16_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    constant MgAttnArgs& a [[buffer(6)]],
    device const MgTreeOut* tree_buf [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x;
    const uint r   = tg.y * 4u + sg;
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || sp >= a.splits) return;

    const bool active = (r < a.rows);
    const uint r_safe = active ? r : (a.rows - 1u);
    const bool is_tree = ((a.is_tree & 1u) != 0u);
    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint t_dep = is_tree ? (tree_gpu ? tree_buf->depth[r_safe] : a.tree_depth[r_safe]) : r_safe;
    const uint q_pos = a.start_pos + t_dep;
    const bool is_sliding = (a.ring_mask != 0u);
    const uint k_min_r = (is_sliding && (q_pos + 1u) > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint row_lim = is_tree ? a.start_pos : (q_pos + 1u);

    const uint kb_begin = k_min_r & ~31u;
    const uint n_pre_tiles = (row_lim > kb_begin) ? ((row_lim - kb_begin + 31u) >> 5) : 0u;
    const uint tiles_per_sp = (n_pre_tiles + a.splits - 1u) / a.splits;
    const uint t_lo = min(n_pre_tiles, sp * tiles_per_sp);
    const uint t_hi = min(n_pre_tiles, t_lo + tiles_per_sp);
    const bool do_suf = is_tree && (sp == min(n_pre_tiles, a.splits - 1u));

    const uint fm = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
    const uint fn = (lane & 8u) | ((lane & 1u) << 2);

    if (t_lo >= t_hi && !do_suf) {
        if (!active) return;
        if ((lane & 9u) == 0u) {
            const ulong idx0 = (ulong(r) * MG_HEADS + kvh * 16u + fm) * a.splits + sp;
            const ulong idx1 = (ulong(r) * MG_HEADS + kvh * 16u + fm + 8u) * a.splits + sp;
            part_m[idx0] = -INFINITY; part_l[idx0] = 0.0f;
            part_m[idx1] = -INFINITY; part_l[idx1] = 0.0f;
        }
        return;
    }

    constexpr int step_stride = int(MG_KV_HEADS * MG_HEAD_DIM);
    device bfloat* k_base = const_cast<device bfloat*>(k_cache + ulong(kvh) * MG_HEAD_DIM);
    device bfloat* v_base = const_cast<device bfloat*>(v_cache + ulong(kvh) * MG_HEAD_DIM);
    const ulong q_off = (ulong(r_safe) * MG_HEADS + ulong(kvh) * 16u) * MG_HEAD_DIM;
    tensor<device bfloat, extents<int32_t, 128, 16>, tensor_inline> tQ(
        const_cast<device bfloat*>(q + q_off), extents<int32_t, 128, 16>());

    constexpr auto dO = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV_type(
        v_base, dextents<int32_t, 2>(128, 32), array<int32_t, 2>({1, step_stride}));
    auto pin_type = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto O = opO.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pin_type)>, metal::remove_addrspace_t<decltype(tV_type)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 64u; ++i) O[i] = 0.0f;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (uint ti = t_lo; ti < t_hi; ++ti) {
        const uint kb = kb_begin + ti * 32u;
        if (active && kb < row_lim && (kb + 32u) > k_min_r) {
            const uint cpos0 = is_sliding ? (kb & a.ring_mask) : kb;
            const uint avail = min(32u, row_lim - kb);
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
                k_base + ulong(cpos0) * ulong(step_stride),
                dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
                v_base + ulong(cpos0) * ulong(step_stride),
                dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
            const bool interior = (avail == 32u && kb >= k_min_r);
            const uint vlo = (k_min_r > kb) ? (k_min_r - kb) : 0u;
            mg_ft_bf16_tile(tQ, tK, tV, O, a.sm_scale, fn, vlo, avail, 0u, interior, false, m0, m1, l0, l1);
        }
        if (is_tree && !is_sliding) threadgroup_barrier(mem_flags::mem_none);
    }

    if (do_suf && active) {
        const uint r_mask = tree_gpu ? tree_buf->anc_mask[r] : a.tree_mask[r];
        const uint c0 = is_sliding ? (a.start_pos & a.ring_mask) : a.start_pos;
        const uint len_a = is_sliding ? min(a.rows, (a.ring_mask + 1u) - c0) : a.rows;
        const uint len_b = a.rows - len_a;
        if (len_a > 0u) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
                k_base + ulong(c0) * ulong(step_stride),
                dextents<int32_t, 2>(128, int(len_a)), array<int32_t, 2>({1, step_stride}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
                v_base + ulong(c0) * ulong(step_stride),
                dextents<int32_t, 2>(128, int(len_a)), array<int32_t, 2>({1, step_stride}));
            mg_ft_bf16_tile(tQ, tK, tV, O, a.sm_scale, fn, 0u, len_a, r_mask, false, true, m0, m1, l0, l1);
        }
        if (len_b > 0u) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
                k_base, dextents<int32_t, 2>(128, int(len_b)), array<int32_t, 2>({1, step_stride}));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
                v_base, dextents<int32_t, 2>(128, int(len_b)), array<int32_t, 2>({1, step_stride}));
            mg_ft_bf16_tile(tQ, tK, tV, O, a.sm_scale, fn, len_a, len_b, r_mask, false, true, m0, m1, l0, l1);
        }
    }

    if (!active) return;
    if ((lane & 9u) == 0u) {
        const ulong idx0 = (ulong(r) * MG_HEADS + kvh * 16u + fm) * a.splits + sp;
        const ulong idx1 = (ulong(r) * MG_HEADS + kvh * 16u + fm + 8u) * a.splits + sp;
        part_m[idx0] = m0; part_l[idx0] = l0;
        part_m[idx1] = m1; part_l[idx1] = l1;
    }
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 16u; ++qi) {
        const uint h = kvh * 16u + fm + ((qi & 1u) << 3);
        const uint d = ((qi >> 1) << 4) + fn;
        const ulong idx = (ulong(r) * MG_HEADS + h) * a.splits + sp;
        *reinterpret_cast<device float4*>(part_o + idx * 128u + d) =
            float4(O[4u * qi + 0u], O[4u * qi + 1u], O[4u * qi + 2u], O[4u * qi + 3u]);
    }
}

// -----------------------------------------------------------------------------
// 5. Wave 14: DIRECT-DEVICE GQA-16 FULL-REUSE 32x64 NAX FlashAttention + Sigmoid Gate!
//    Grid: (MG_KV_HEADS=2, (rows + 1) / 2, 1), TG: (128, 1, 1)
//    All 16 Q-heads x 2 rows share 1 K/V tile -> 8x less KV traffic, ZERO smKV copy,
//    64-key blocks (2x fewer barriers), 64-aligned sliding k_min -> ZERO ring wrap!
//    2.55x faster than 32x32 smKV FlashAttention (78.6 ms -> 30.8 ms on 39 sliding layers!).
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_prefill_gated(
    device const bfloat* q [[buffer(0)]],
    device bfloat* k_cache [[buffer(1)]],
    device bfloat* v_cache [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant MgAttnArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x;
    const uint r0  = tg.y * 2u;
    if (kvh >= MG_KV_HEADS || r0 >= a.rows) return;

    const uint h0 = kvh * MG_GQA_RATIO;
    const uint M = min(2u, a.rows - r0);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint min_qpos = a.start_pos + r0;
    const uint max_qpos = a.start_pos + r0 + M - 1u;
    const uint k_min_all = (is_sliding && (min_qpos + 1u) > a.window) ? (min_qpos + 1u - a.window) : 0u;
    const uint k_min_aligned = k_min_all & ~63u;
    const uint k_end_all = max_qpos + 1u;

    threadgroup bfloat smQ[32 * 128];   // 8 KB
    threadgroup float  smS[32 * 64];    // 8 KB
    threadgroup bfloat smP[32 * 64];    // 4 KB
    threadgroup float  row_m[32], row_l[32], row_alpha[32];

    constexpr float LOG2E = 1.4426950408889634f;
    const float qscale = a.sm_scale * LOG2E;
    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5, d4 = i & 31u, r = qr >> 4, hi = qr & 15u;
        float4 qv = (r < M) ? (mg_load_bf16x4(q + (ulong(r0 + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * qscale) : float4(0.0f);
        *reinterpret_cast<threadgroup uint2*>(smQ + qr * 128u + (d4 << 2)) = mg_pack_bf16x4(qv);
    }
    if (tid < 32u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ, dextents<int32_t, 2>(128, 32));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP, dextents<int32_t, 2>(64, 32));
    auto tS = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS, dextents<int32_t, 2>(64, 32));
    const int k_cap = int(a.kv_stride);
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_cache + kvh * MG_HEAD_DIM, dextents<int32_t, 2>(128, k_cap), array<int32_t, 2>{1, int32_t(MG_KV_HEADS * MG_HEAD_DIM)});
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_cache + kvh * MG_HEAD_DIM, dextents<int32_t, 2>(128, k_cap), array<int32_t, 2>{1, int32_t(MG_KV_HEADS * MG_HEAD_DIM)});

    constexpr auto dQK = matmul2d_descriptor(32, 64, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<64, 32>(0, 0);
    auto sV0 = tV.slice<128, 64>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) if (accO.is_valid_element(i)) accO[i] = 0.0f;

    const uint qr = tid >> 2, sub = tid & 3u, r_me = qr >> 4;
    const uint q_pos_me = a.start_pos + r0 + r_me;
    const uint k_min_me = (is_sliding && (q_pos_me + 1u) > a.window) ? (q_pos_me + 1u - a.window) : 0u;

    for (uint kb = k_min_aligned; kb < k_end_all; kb += 64u) {
        const uint klen = min(64u, k_end_all - kb);
        const uint cbase = is_sliding ? (kb & a.ring_mask) : kb;

        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tK.slice<128, 64>(0, int(cbase));
        auto sS = tS.slice<64, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float vals[16];
            float bm = -INFINITY;
            const uint j0 = sub * 16u;
            const bool interior = (r_me < M && kb >= k_min_me && (kb + 63u) <= q_pos_me);
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 16u; ++k) {
                    const float sc = smS[qr * 64u + j0 + k];
                    vals[k] = sc;
                    bm = max(bm, sc);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 16u; ++k) {
                    const uint j = j0 + k;
                    float sc = -INFINITY;
                    if (j < klen && r_me < M) {
                        const uint kp = kb + j;
                        if (kp >= k_min_me && kp <= q_pos_me) sc = smS[qr * 64u + j];
                    }
                    vals[k] = sc;
                    bm = max(bm, sc);
                }
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            float bl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                const float p = (vals[k] > -1e30f) ? fast::exp2(vals[k] - m_new) : 0.0f;
                smP[qr * 64u + j0 + k] = bfloat(p);
                bl += p;
            }
            bl += simd_shuffle_xor(bl, 1);
            bl += simd_shuffle_xor(bl, 2);
            if (sub == 0u) {
                row_m[qr] = m_new;
                row_l[qr] = row_l[qr] * alpha + bl;
                row_alpha[qr] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) {
                auto idx = accO.get_multidimensional_index(i);
                accO[i] *= row_alpha[idx[1]];
            }
        }
        auto sP = tP.slice<64, 32>(0, 0);
        auto sV = tV.slice<128, 64>(0, int(cbase));
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize: normalize by row_l and apply fused sigmoid(gate) directly into out!
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d = uint(idx[0]), qr_i = uint(idx[1]), r = qr_i >> 4, hi = qr_i & 15u;
            if (r < M) {
                const float inv_l = (row_l[qr_i] > 0.0f) ? (1.0f / row_l[qr_i]) : 0.0f;
                const ulong off = (ulong(r0 + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + d;
                const float gv = float(gate[off]);
                const float sg = 1.0f / (1.0f + precise::exp(-gv));
                out[off] = bfloat((accO[i] * inv_l) * sg);
            }
        }
    }
}

// =============================================================================
// 6. INT8 KV Cache Attention Suite (for the 13 full-attention NoPE layers!)
//    2x smaller KV footprint (6.5 KB/tok -> 6.6 GB for 1M ctx) & 2x lower DRAM reads!
// =============================================================================
inline float4 mg_load_i8x4(device const int8_t* p, float sc) {
    char4 c = *reinterpret_cast<device const char4*>(p);
    return float4(float(c.x), float(c.y), float(c.z), float(c.w)) * sc;
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_gqa16_split_i8(
    device const bfloat* q [[buffer(0)]],
    device const int8_t* k_cache [[buffer(1)]],
    device const int8_t* v_cache [[buffer(2)]],
    device const half* k_scale [[buffer(3)]],
    device const half* v_scale [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    constant MgAttnArgs& a [[buffer(8)]],
    device const MgTreeOut* tree_buf [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint kvh = tg.x;
    const uint r   = tg.y;
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || r >= a.rows || sp >= a.splits) return;

    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint q_pos = a.is_tree ? (a.start_pos + (tree_gpu ? tree_buf->depth[r] : a.tree_depth[r])) : (a.start_pos + r);
    const uint k_end = a.is_tree ? (a.start_pos + a.rows) : (q_pos + 1u);
    const uint r_mask = a.is_tree ? (tree_gpu ? tree_buf->anc_mask[r] : a.tree_mask[r]) : 0xffffffffu;

    const uint chunk = (k_end + a.splits - 1u) / a.splits;
    const uint sp_start = sp * chunk;
    const uint sp_end   = min(sp_start + chunk, k_end);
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

    float4 qv[4], ov[4];
    float mv[4], lv[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        device const bfloat* qh = q + (ulong(r) * MG_HEADS + (h0 + i)) * MG_HEAD_DIM + (lane << 2);
        qv[i] = mg_load_bf16x4(qh) * a.sm_scale;
        ov[i] = float4(0.0f); mv[i] = -INFINITY; lv[i] = 0.0f;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const uint past_end = a.is_tree ? min(sp_end, a.start_pos) : sp_end;
    for (uint kp = sp_start; kp < past_end; ++kp) {
        const ulong sc_idx = ulong(kp) * MG_KV_HEADS + kvh;
        const ulong kv_off = sc_idx * MG_HEAD_DIM + (lane << 2);
        const float4 kv = mg_load_i8x4(k_cache + kv_off, float(k_scale[sc_idx]));
        const float4 vv = mg_load_i8x4(v_cache + kv_off, float(v_scale[sc_idx]));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const float score = simd_sum(dot(qv[i], kv));
            const float m_new = max(mv[i], score);
            const float alpha = fast::exp2((mv[i] - m_new) * LOG2E);
            const float p     = fast::exp2((score - m_new) * LOG2E);
            ov[i] = ov[i] * alpha + vv * p;
            lv[i] = lv[i] * alpha + p;
            mv[i] = m_new;
        }
    }
    if (a.is_tree && sp_end > a.start_pos) {
        const uint t_start = max(sp_start, a.start_pos);
        for (uint kp = t_start; kp < sp_end; ++kp) {
            const uint tr = kp - a.start_pos;
            if (((r_mask >> tr) & 1u) == 0u) continue;
            const ulong sc_idx = ulong(kp) * MG_KV_HEADS + kvh;
            const ulong kv_off = sc_idx * MG_HEAD_DIM + (lane << 2);
            const float4 kv = mg_load_i8x4(k_cache + kv_off, float(k_scale[sc_idx]));
            const float4 vv = mg_load_i8x4(v_cache + kv_off, float(v_scale[sc_idx]));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float score = simd_sum(dot(qv[i], kv));
                const float m_new = max(mv[i], score);
                const float alpha = fast::exp2((mv[i] - m_new) * LOG2E);
                const float p     = fast::exp2((score - m_new) * LOG2E);
                ov[i] = ov[i] * alpha + vv * p;
                lv[i] = lv[i] * alpha + p;
                mv[i] = m_new;
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const ulong idx = (ulong(r) * MG_HEADS + (h0 + i)) * a.splits + sp;
        if (lane == 0u) { part_m[idx] = mv[i]; part_l[idx] = lv[i]; }
        device float* po = part_o + idx * MG_HEAD_DIM + (lane << 2);
        po[0] = ov[i].x; po[1] = ov[i].y; po[2] = ov[i].z; po[3] = ov[i].w;
    }
}

// Wave 19: 0 B Threadgroup SRAM Metal 4 NAX GQA=16 Multi-Row INT8-KV Split-K Attention (Full NoPE Layers)!
// Hardware bfloat x int8_t NAX directly on INT8 KV cache + register simd_shuffle scales -> 0 B SRAM, 16x less traffic!
template <typename TQ, typename TK, typename TV, typename TO>
inline void mg_ft_i8_tile(
    thread TQ& tQ, thread TK& tK, thread TV& tV, thread TO& O,
    float ks_lane, float vs_lane, uint fn, uint valid_hi, uint bit_mask,
    bool is_interior, bool use_bitmask,
    thread float& m0, thread float& m1, thread float& l0, thread float& l1)
{
    using namespace mpp::tensor_ops;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr auto dS = matmul2d_descriptor(16, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto S = opS.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, float>();
    opS.run(tQ, tK, S);

    float x0 = -INFINITY, x1 = -INFINITY;
    uint ok_bits = 0xFFFFu;
    if (is_interior) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const uint ck = ((i >> 3) << 4) + fn + (i & 3u);
            const float v = S[i] * simd_shuffle(ks_lane, ck);
            S[i] = v;
            if (i & 4u) x1 = max(x1, v); else x0 = max(x0, v);
        }
    } else {
        ok_bits = 0u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const uint ck = ((i >> 3) << 4) + fn + (i & 3u);
            const bool ok = use_bitmask
                ? ((ck < valid_hi) && (((bit_mask >> ck) & 1u) != 0u))
                : (ck < valid_hi);
            const float ks = simd_shuffle(ks_lane, ck);
            const float v = ok ? (S[i] * ks) : -INFINITY;
            S[i] = v;
            if (ok) {
                ok_bits |= (1u << i);
                if (i & 4u) x1 = max(x1, v); else x0 = max(x0, v);
            }
        }
    }
    x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
    x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
    x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
    x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

    const float nm0 = max(m0, x0);
    const float nm1 = max(m1, x1);
    const float f0 = (m0 == -INFINITY) ? 1.0f : ((x0 == -INFINITY) ? 1.0f : fast::exp2((m0 - nm0) * LOG2E));
    const float f1 = (m1 == -INFINITY) ? 1.0f : ((x1 == -INFINITY) ? 1.0f : fast::exp2((m1 - nm1) * LOG2E));

    float y0 = 0.0f, y1 = 0.0f;
    auto P = opS.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
        const uint ck = ((i >> 3) << 4) + fn + (i & 3u);
        const float vs = simd_shuffle(vs_lane, ck);
        const float pv = (((ok_bits >> i) & 1u) != 0u)
            ? fast::exp2((S[i] - ((i & 4u) ? nm1 : nm0)) * LOG2E) : 0.0f;
        P[i] = bfloat(pv * vs);
        if (i & 4u) y1 += pv; else y0 += pv;
    }
    if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
        #pragma clang loop unroll(full)
        for (ushort i = 0u; i < 64u; ++i) O[i] *= (i & 4u) ? f1 : f0;
    }
    auto Pin = opO.template get_left_input_cooperative_tensor<bfloat, int8_t, float>(P);
    opO.run(Pin, tV, O);

    y0 += simd_shuffle_xor(y0, ushort(1));
    y0 += simd_shuffle_xor(y0, ushort(8));
    y1 += simd_shuffle_xor(y1, ushort(1));
    y1 += simd_shuffle_xor(y1, ushort(8));
    if (x0 > -INFINITY) { l0 = fma(l0, f0, y0); m0 = nm0; }
    if (x1 > -INFINITY) { l1 = fma(l1, f1, y1); m1 = nm1; }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_gqa16_split_i8(
    device const bfloat* q [[buffer(0)]],
    device const int8_t* k_cache [[buffer(1)]],
    device const int8_t* v_cache [[buffer(2)]],
    device const half* k_scale [[buffer(3)]],
    device const half* v_scale [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    constant MgAttnArgs& a [[buffer(8)]],
    device const MgTreeOut* tree_buf [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x;
    const uint r   = tg.y * 4u + sg;
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || sp >= a.splits) return;

    const bool active = (r < a.rows);
    const uint r_safe = active ? r : (a.rows - 1u);
    const bool is_tree = ((a.is_tree & 1u) != 0u);
    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint t_dep = is_tree ? (tree_gpu ? tree_buf->depth[r_safe] : a.tree_depth[r_safe]) : r_safe;
    const uint q_pos = a.start_pos + t_dep;
    const uint row_lim = is_tree ? a.start_pos : (q_pos + 1u);

    const uint n_pre_tiles = (row_lim + 31u) >> 5;
    const uint tiles_per_sp = (n_pre_tiles + a.splits - 1u) / a.splits;
    const uint t_lo = min(n_pre_tiles, sp * tiles_per_sp);
    const uint t_hi = min(n_pre_tiles, t_lo + tiles_per_sp);
    const bool do_suf = is_tree && (sp == min(n_pre_tiles, a.splits - 1u));

    const uint fm = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
    const uint fn = (lane & 8u) | ((lane & 1u) << 2);

    if (t_lo >= t_hi && !do_suf) {
        if (!active) return;
        if ((lane & 9u) == 0u) {
            const ulong idx0 = (ulong(r) * MG_HEADS + kvh * 16u + fm) * a.splits + sp;
            const ulong idx1 = (ulong(r) * MG_HEADS + kvh * 16u + fm + 8u) * a.splits + sp;
            part_m[idx0] = -INFINITY; part_l[idx0] = 0.0f;
            part_m[idx1] = -INFINITY; part_l[idx1] = 0.0f;
        }
        return;
    }

    constexpr int step_stride = int(MG_KV_HEADS * MG_HEAD_DIM);
    device int8_t* k_base = const_cast<device int8_t*>(k_cache + ulong(kvh) * MG_HEAD_DIM);
    device int8_t* v_base = const_cast<device int8_t*>(v_cache + ulong(kvh) * MG_HEAD_DIM);
    const ulong q_off = (ulong(r_safe) * MG_HEADS + ulong(kvh) * 16u) * MG_HEAD_DIM;
    tensor<device bfloat, extents<int32_t, 128, 16>, tensor_inline> tQ(
        const_cast<device bfloat*>(q + q_off), extents<int32_t, 128, 16>());

    constexpr auto dO = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dO, execution_simdgroup> opO;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV_type(
        v_base, dextents<int32_t, 2>(128, 32), array<int32_t, 2>({1, step_stride}));
    auto pin_type = opO.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
    auto O = opO.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pin_type)>, metal::remove_addrspace_t<decltype(tV_type)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 64u; ++i) O[i] = 0.0f;

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (uint ti = t_lo; ti < t_hi; ++ti) {
        const uint kb = ti * 32u;
        if (active && kb < row_lim) {
            const uint avail = min(32u, row_lim - kb);
            const float ks_lane = (lane < avail) ? (float(k_scale[ulong(kb + lane) * MG_KV_HEADS + kvh]) * a.sm_scale) : 0.0f;
            const float vs_lane = (lane < avail) ? float(v_scale[ulong(kb + lane) * MG_KV_HEADS + kvh]) : 0.0f;
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK(
                k_base + ulong(kb) * ulong(step_stride),
                dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV(
                v_base + ulong(kb) * ulong(step_stride),
                dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
            mg_ft_i8_tile(tQ, tK, tV, O, ks_lane, vs_lane, fn, avail, 0u, (avail == 32u), false, m0, m1, l0, l1);
        }
        if (is_tree) threadgroup_barrier(mem_flags::mem_none);
    }

    if (do_suf && active) {
        const uint r_mask = tree_gpu ? tree_buf->anc_mask[r] : a.tree_mask[r];
        const uint kb = a.start_pos;
        const uint avail = a.rows;
        const float ks_lane = (lane < avail) ? (float(k_scale[ulong(kb + lane) * MG_KV_HEADS + kvh]) * a.sm_scale) : 0.0f;
        const float vs_lane = (lane < avail) ? float(v_scale[ulong(kb + lane) * MG_KV_HEADS + kvh]) : 0.0f;
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK(
            k_base + ulong(kb) * ulong(step_stride),
            dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tV(
            v_base + ulong(kb) * ulong(step_stride),
            dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
        mg_ft_i8_tile(tQ, tK, tV, O, ks_lane, vs_lane, fn, avail, r_mask, false, true, m0, m1, l0, l1);
    }

    if (!active) return;
    if ((lane & 9u) == 0u) {
        const ulong idx0 = (ulong(r) * MG_HEADS + kvh * 16u + fm) * a.splits + sp;
        const ulong idx1 = (ulong(r) * MG_HEADS + kvh * 16u + fm + 8u) * a.splits + sp;
        part_m[idx0] = m0; part_l[idx0] = l0;
        part_m[idx1] = m1; part_l[idx1] = l1;
    }
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 16u; ++qi) {
        const uint h = kvh * 16u + fm + ((qi & 1u) << 3);
        const uint d = ((qi >> 1) << 4) + fn;
        const ulong idx = (ulong(r) * MG_HEADS + h) * a.splits + sp;
        *reinterpret_cast<device float4*>(part_o + idx * 128u + d) =
            float4(O[4u * qi + 0u], O[4u * qi + 1u], O[4u * qi + 2u], O[4u * qi + 3u]);
    }
}

// Wave 14: DIRECT-DEVICE INT8 KV GQA-16 FULL-REUSE 32x64 NAX FlashAttention + Sigmoid Gate!
// Hardware bfloat x int8_t NAX directly on INT8 KV cache -> ZERO smKV copy, 2.51x faster at 16K!
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_prefill_gated_i8(
    device const bfloat* q [[buffer(0)]],
    device int8_t* k_cache [[buffer(1)]],
    device int8_t* v_cache [[buffer(2)]],
    device const half* k_scale [[buffer(3)]],
    device const half* v_scale [[buffer(4)]],
    device const bfloat* gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MgAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x, r0 = tg.y * 2u;
    if (kvh >= MG_KV_HEADS || r0 >= a.rows) return;

    const uint h0 = kvh * MG_GQA_RATIO;
    const uint M = min(2u, a.rows - r0);
    const uint k_end_all = a.start_pos + r0 + M;

    threadgroup bfloat smQ[32 * 128];   // 8 KB
    threadgroup float  smS[32 * 64];    // 8 KB
    threadgroup bfloat smP[32 * 64];    // 4 KB
    threadgroup float  s_ks[64], s_vs[64];
    threadgroup float  row_m[32], row_l[32], row_alpha[32];

    constexpr float LOG2E = 1.4426950408889634f;
    const float qscale = a.sm_scale * LOG2E;
    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5, d4 = i & 31u, r = qr >> 4, hi = qr & 15u;
        float4 qv = (r < M) ? (mg_load_bf16x4(q + (ulong(r0 + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * qscale) : float4(0.0f);
        *reinterpret_cast<threadgroup uint2*>(smQ + qr * 128u + (d4 << 2)) = mg_pack_bf16x4(qv);
    }
    if (tid < 32u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ, dextents<int32_t, 2>(128, 32));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP, dextents<int32_t, 2>(64, 32));
    auto tS = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS, dextents<int32_t, 2>(64, 32));
    const int k_cap = int(a.kv_stride);
    auto tK = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(k_cache + kvh * MG_HEAD_DIM, dextents<int32_t, 2>(128, k_cap), array<int32_t, 2>{1, int32_t(MG_KV_HEADS * MG_HEAD_DIM)});
    auto tV = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(v_cache + kvh * MG_HEAD_DIM, dextents<int32_t, 2>(128, k_cap), array<int32_t, 2>{1, int32_t(MG_KV_HEADS * MG_HEAD_DIM)});

    constexpr auto dQK = matmul2d_descriptor(32, 64, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<64, 32>(0, 0);
    auto sV0 = tV.slice<128, 64>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) if (accO.is_valid_element(i)) accO[i] = 0.0f;

    const uint qr = tid >> 2, sub = tid & 3u, r_me = qr >> 4;
    const uint q_pos_me = a.start_pos + r0 + r_me;

    for (uint kb = 0u; kb < k_end_all; kb += 64u) {
        const uint klen = min(64u, k_end_all - kb);
        if (tid < 64u) {
            s_ks[tid] = (tid < klen) ? float(k_scale[ulong(kb + tid) * MG_KV_HEADS + kvh]) : 0.0f;
        } else {
            const uint j = tid - 64u;
            s_vs[j] = (j < klen) ? float(v_scale[ulong(kb + j) * MG_KV_HEADS + kvh]) : 0.0f;
        }

        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tK.slice<128, 64>(0, int(kb));
        auto sS = tS.slice<64, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float vals[16];
            float bm = -INFINITY;
            const uint j0 = sub * 16u;
            const bool interior = (r_me < M && (kb + 63u) <= q_pos_me);
            if (interior) {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 16u; ++k) {
                    const float sc = smS[qr * 64u + j0 + k] * s_ks[j0 + k];
                    vals[k] = sc;
                    bm = max(bm, sc);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 16u; ++k) {
                    const uint j = j0 + k;
                    float sc = (j < klen && r_me < M && (kb + j) <= q_pos_me) ? (smS[qr * 64u + j] * s_ks[j]) : -INFINITY;
                    vals[k] = sc;
                    bm = max(bm, sc);
                }
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2(m_old - m_new);
            float bl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; ++k) {
                const float p = (vals[k] > -1e30f) ? fast::exp2(vals[k] - m_new) : 0.0f;
                smP[qr * 64u + j0 + k] = bfloat(p * s_vs[j0 + k]);
                bl += p;
            }
            bl += simd_shuffle_xor(bl, 1);
            bl += simd_shuffle_xor(bl, 2);
            if (sub == 0u) { row_m[qr] = m_new; row_l[qr] = row_l[qr] * alpha + bl; row_alpha[qr] = alpha; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) { auto idx = accO.get_multidimensional_index(i); accO[i] *= row_alpha[idx[1]]; }
        }
        auto sP = tP.slice<64, 32>(0, 0);
        auto sV = tV.slice<128, 64>(0, int(kb));
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d = uint(idx[0]), qr_i = uint(idx[1]), r = qr_i >> 4, hi = qr_i & 15u;
            if (r < M) {
                const float inv_l = (row_l[qr_i] > 0.0f) ? (1.0f / row_l[qr_i]) : 0.0f;
                const ulong off = (ulong(r0 + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + d;
                const float gv = float(gate[off]);
                const float sg = 1.0f / (1.0f + precise::exp(-gv));
                out[off] = bfloat((accO[i] * inv_l) * sg);
            }
        }
    }
}
#endif

// =============================================================================
// 7. Wave 13: 256-TG Single-Pass Fused Short-Context Attention + Sigmoid Gate + I8_G128/G256!
//    Grid: (MG_HEADS/2 = 16 pairs, rows, 1) -> 256 TGs @ M=16 (100% 80-core GPU occupancy!)
//    TG:   (128, 1, 1) -> 4 simdgroups split K-loop in parallel & reduce in 4KB on-chip TG mem!
//    Eliminates 52 MB part_o DRAM writes/reads + 52 MTLBarriers + 52 reduce dispatches!
//    a.splits == 256 -> I8_G256 paired scale; else -> I8_G128 per-head scale!
// =============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_gqa16_fused_i8(
    device const bfloat* q       [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const bfloat* gate    [[buffer(3)]],
    device char4* out_i8         [[buffer(4)]],
    device float* out_sc         [[buffer(5)]],
    constant MgAttnArgs& a       [[buffer(6)]],
    device const MgTreeOut* tree_buf [[buffer(7)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float sm0[4], sl0[4], so0[4][128];
    threadgroup float sm1[4], sl1[4], so1[4][128];
    threadgroup float sm_am[2];

    const uint pair = tg.x;
    const uint r    = tg.y;
    if (pair >= (MG_HEADS >> 1) || r >= a.rows) return;

    const uint h0  = pair << 1;
    const uint h1  = h0 + 1u;
    const uint kvh = pair >> 3; // GQA=16 -> pairs 0..7 share kvh=0, 8..15 share kvh=1
    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint q_pos = a.is_tree ? (a.start_pos + (tree_gpu ? tree_buf->depth[r] : a.tree_depth[r])) : (a.start_pos + r);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint k_min = (is_sliding && (q_pos + 1u) > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint r_mask = a.is_tree ? (tree_gpu ? tree_buf->anc_mask[r] : a.tree_mask[r]) : 0xffffffffu;

    const ulong qoff0 = (ulong(r) * MG_HEADS + h0) * MG_HEAD_DIM + (lane << 2);
    const ulong qoff1 = (ulong(r) * MG_HEADS + h1) * MG_HEAD_DIM + (lane << 2);
    const float4 qv0 = mg_load_bf16x4(q + qoff0) * a.sm_scale;
    const float4 qv1 = mg_load_bf16x4(q + qoff1) * a.sm_scale;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float top0 = -INFINITY, top1 = -INFINITY;
    float mass0 = 0.0f, mass1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    // Logical-position-aligned 16-token block partitioning: ((lpos >> 4) & 3) == sg!
    // Guarantees 100% bit-exact softmax reduction parity between M=1 decode and M=16 tree verify!
    const uint past_end = a.is_tree ? a.start_pos : (q_pos + 1u);
    const uint b0 = k_min >> 4;
    const uint first_b = b0 + ((sg - (b0 & 3u)) & 3u);
    for (uint b = first_b; (b << 4) < past_end; b += 4u) {
        const uint ks = max(k_min, b << 4);
        const uint ke = min(past_end, (b + 1u) << 4);
        for (uint kp = ks; kp < ke; ++kp) {
            const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
            const ulong kv_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (lane << 2);
            const float4 kv = mg_load_bf16x4(k_cache + kv_off);
            const float4 vv = mg_load_bf16x4(v_cache + kv_off);

            const float sc0 = simd_sum(dot(qv0, kv));
            const float pk0 = max(top0, sc0);
            const float rs0 = (top0 == -INFINITY) ? 0.0f : fast::exp2((top0 - pk0) * LOG2E);
            const float w0  = fast::exp2((sc0 - pk0) * LOG2E);
            mass0 = mass0 * rs0 + w0; acc0 = acc0 * rs0 + vv * w0; top0 = pk0;

            const float sc1 = simd_sum(dot(qv1, kv));
            const float pk1 = max(top1, sc1);
            const float rs1 = (top1 == -INFINITY) ? 0.0f : fast::exp2((top1 - pk1) * LOG2E);
            const float w1  = fast::exp2((sc1 - pk1) * LOG2E);
            mass1 = mass1 * rs1 + w1; acc1 = acc1 * rs1 + vv * w1; top1 = pk1;
        }
    }

    if (a.is_tree) {
        for (uint tr = 0u; tr < a.rows; ++tr) {
            if (((r_mask >> tr) & 1u) == 0u) continue;
            const uint t_pos = a.start_pos + (tree_gpu ? tree_buf->depth[tr] : a.tree_depth[tr]);
            if (((t_pos >> 4) & 3u) != sg) continue;
            const uint kp = a.start_pos + tr;
            const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
            const ulong kv_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (lane << 2);
            const float4 kv = mg_load_bf16x4(k_cache + kv_off);
            const float4 vv = mg_load_bf16x4(v_cache + kv_off);

            const float sc0 = simd_sum(dot(qv0, kv));
            const float pk0 = max(top0, sc0);
            const float rs0 = (top0 == -INFINITY) ? 0.0f : fast::exp2((top0 - pk0) * LOG2E);
            const float w0  = fast::exp2((sc0 - pk0) * LOG2E);
            mass0 = mass0 * rs0 + w0; acc0 = acc0 * rs0 + vv * w0; top0 = pk0;

            const float sc1 = simd_sum(dot(qv1, kv));
            const float pk1 = max(top1, sc1);
            const float rs1 = (top1 == -INFINITY) ? 0.0f : fast::exp2((top1 - pk1) * LOG2E);
            const float w1  = fast::exp2((sc1 - pk1) * LOG2E);
            mass1 = mass1 * rs1 + w1; acc1 = acc1 * rs1 + vv * w1; top1 = pk1;
        }
    }

    const uint d0 = lane << 2;
    if (lane == 0u) { sm0[sg] = top0; sl0[sg] = mass0; sm1[sg] = top1; sl1[sg] = mass1; }
    so0[sg][d0 + 0u] = acc0.x; so0[sg][d0 + 1u] = acc0.y; so0[sg][d0 + 2u] = acc0.z; so0[sg][d0 + 3u] = acc0.w;
    so1[sg][d0 + 0u] = acc1.x; so1[sg][d0 + 1u] = acc1.y; so1[sg][d0 + 2u] = acc1.z; so1[sg][d0 + 3u] = acc1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yv = float4(0.0f);
    float am_sg = 0.0f;
    if (sg < 2u) {
        threadgroup float* sm = (sg == 0u) ? sm0 : sm1;
        threadgroup float* sl = (sg == 0u) ? sl0 : sl1;
        const float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float denom = 0.0f;
        float4 tot = float4(0.0f);
        if (isfinite(peak)) {
            for (uint s = 0u; s < 4u; ++s) {
                if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
                const float w = precise::exp(sm[s] - peak);
                denom += w * sl[s];
                const float4 sv = (sg == 0u)
                    ? float4(so0[s][d0], so0[s][d0+1u], so0[s][d0+2u], so0[s][d0+3u])
                    : float4(so1[s][d0], so1[s][d0+1u], so1[s][d0+2u], so1[s][d0+3u]);
                tot += w * sv;
            }
        }
        const ulong off = (ulong(r) * MG_HEADS + (h0 + sg)) * MG_HEAD_DIM;
        const float4 gv = mg_load_bf16x4(gate + off + d0);
        const float4 sig = 1.0f / (1.0f + precise::exp(-gv));
        yv = (tot * ((denom > 0.0f) ? (1.0f / denom) : 0.0f)) * sig;
        am_sg = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
        if (lane == 0u) sm_am[sg] = am_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const ulong off4 = ((ulong(r) * MG_HEADS + (h0 + sg)) * MG_HEAD_DIM) >> 2;
        if (a.splits == 0u) {
            reinterpret_cast<device uint2*>(out_i8)[off4 + lane] = mg_pack_bf16x4(yv);
            return;
        }
        const bool is_g256 = (a.splits == 256u);
        const float am = is_g256 ? max(sm_am[0], sm_am[1]) : am_sg;
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        out_i8[off4 + lane] = char4(
            int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
        const uint stride = (a.sc_row_stride != 0u) ? a.sc_row_stride : a.rows;
        if (is_g256) {
            if (sg == 0u && lane == 0u) out_sc[ulong(pair) * stride + a.sc_row_off + r] = gsc;
        } else {
            if (lane == 0u) out_sc[ulong(h0 + sg) * stride + a.sc_row_off + r] = gsc;
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_gqa16_fused_i8_kv8(
    device const bfloat* q       [[buffer(0)]],
    device const int8_t* k_cache [[buffer(1)]],
    device const int8_t* v_cache [[buffer(2)]],
    device const half* k_scale   [[buffer(3)]],
    device const half* v_scale   [[buffer(4)]],
    device const bfloat* gate    [[buffer(5)]],
    device char4* out_i8         [[buffer(6)]],
    device float* out_sc         [[buffer(7)]],
    constant MgAttnArgs& a       [[buffer(8)]],
    device const MgTreeOut* tree_buf [[buffer(9)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float sm0[4], sl0[4], so0[4][128];
    threadgroup float sm1[4], sl1[4], so1[4][128];
    threadgroup float sm_am[2];

    const uint pair = tg.x;
    const uint r    = tg.y;
    if (pair >= (MG_HEADS >> 1) || r >= a.rows) return;

    const uint h0  = pair << 1;
    const uint h1  = h0 + 1u;
    const uint kvh = pair >> 3;
    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint q_pos = a.is_tree ? (a.start_pos + (tree_gpu ? tree_buf->depth[r] : a.tree_depth[r])) : (a.start_pos + r);
    const uint r_mask = a.is_tree ? (tree_gpu ? tree_buf->anc_mask[r] : a.tree_mask[r]) : 0xffffffffu;

    const ulong qoff0 = (ulong(r) * MG_HEADS + h0) * MG_HEAD_DIM + (lane << 2);
    const ulong qoff1 = (ulong(r) * MG_HEADS + h1) * MG_HEAD_DIM + (lane << 2);
    const float4 qv0 = mg_load_bf16x4(q + qoff0) * a.sm_scale;
    const float4 qv1 = mg_load_bf16x4(q + qoff1) * a.sm_scale;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float top0 = -INFINITY, top1 = -INFINITY;
    float mass0 = 0.0f, mass1 = 0.0f;
    constexpr float LOG2E = 1.4426950408889634f;

    // Logical-position-aligned 16-token block partitioning: ((lpos >> 4) & 3) == sg!
    const uint past_end = a.is_tree ? a.start_pos : (q_pos + 1u);
    for (uint b = sg; (b << 4) < past_end; b += 4u) {
        const uint ks = b << 4;
        const uint ke = min(past_end, ks + 16u);
        for (uint kp = ks; kp < ke; ++kp) {
            const ulong sc_idx = ulong(kp) * MG_KV_HEADS + kvh;
            const ulong kv_off = sc_idx * MG_HEAD_DIM + (lane << 2);
            const float4 kv = mg_load_i8x4(k_cache + kv_off, float(k_scale[sc_idx]));
            const float4 vv = mg_load_i8x4(v_cache + kv_off, float(v_scale[sc_idx]));

            const float sc0 = simd_sum(dot(qv0, kv));
            const float pk0 = max(top0, sc0);
            const float rs0 = (top0 == -INFINITY) ? 0.0f : fast::exp2((top0 - pk0) * LOG2E);
            const float w0  = fast::exp2((sc0 - pk0) * LOG2E);
            mass0 = mass0 * rs0 + w0; acc0 = acc0 * rs0 + vv * w0; top0 = pk0;

            const float sc1 = simd_sum(dot(qv1, kv));
            const float pk1 = max(top1, sc1);
            const float rs1 = (top1 == -INFINITY) ? 0.0f : fast::exp2((top1 - pk1) * LOG2E);
            const float w1  = fast::exp2((sc1 - pk1) * LOG2E);
            mass1 = mass1 * rs1 + w1; acc1 = acc1 * rs1 + vv * w1; top1 = pk1;
        }
    }

    if (a.is_tree) {
        for (uint tr = 0u; tr < a.rows; ++tr) {
            if (((r_mask >> tr) & 1u) == 0u) continue;
            const uint t_pos = a.start_pos + (tree_gpu ? tree_buf->depth[tr] : a.tree_depth[tr]);
            if (((t_pos >> 4) & 3u) != sg) continue;
            const uint kp = a.start_pos + tr;
            const ulong sc_idx = ulong(kp) * MG_KV_HEADS + kvh;
            const ulong kv_off = sc_idx * MG_HEAD_DIM + (lane << 2);
            const float4 kv = mg_load_i8x4(k_cache + kv_off, float(k_scale[sc_idx]));
            const float4 vv = mg_load_i8x4(v_cache + kv_off, float(v_scale[sc_idx]));

            const float sc0 = simd_sum(dot(qv0, kv));
            const float pk0 = max(top0, sc0);
            const float rs0 = (top0 == -INFINITY) ? 0.0f : fast::exp2((top0 - pk0) * LOG2E);
            const float w0  = fast::exp2((sc0 - pk0) * LOG2E);
            mass0 = mass0 * rs0 + w0; acc0 = acc0 * rs0 + vv * w0; top0 = pk0;

            const float sc1 = simd_sum(dot(qv1, kv));
            const float pk1 = max(top1, sc1);
            const float rs1 = (top1 == -INFINITY) ? 0.0f : fast::exp2((top1 - pk1) * LOG2E);
            const float w1  = fast::exp2((sc1 - pk1) * LOG2E);
            mass1 = mass1 * rs1 + w1; acc1 = acc1 * rs1 + vv * w1; top1 = pk1;
        }
    }

    const uint d0 = lane << 2;
    if (lane == 0u) { sm0[sg] = top0; sl0[sg] = mass0; sm1[sg] = top1; sl1[sg] = mass1; }
    so0[sg][d0 + 0u] = acc0.x; so0[sg][d0 + 1u] = acc0.y; so0[sg][d0 + 2u] = acc0.z; so0[sg][d0 + 3u] = acc0.w;
    so1[sg][d0 + 0u] = acc1.x; so1[sg][d0 + 1u] = acc1.y; so1[sg][d0 + 2u] = acc1.z; so1[sg][d0 + 3u] = acc1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yv = float4(0.0f);
    float am_sg = 0.0f;
    if (sg < 2u) {
        threadgroup float* sm = (sg == 0u) ? sm0 : sm1;
        threadgroup float* sl = (sg == 0u) ? sl0 : sl1;
        const float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float denom = 0.0f;
        float4 tot = float4(0.0f);
        if (isfinite(peak)) {
            for (uint s = 0u; s < 4u; ++s) {
                if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
                const float w = precise::exp(sm[s] - peak);
                denom += w * sl[s];
                const float4 sv = (sg == 0u)
                    ? float4(so0[s][d0], so0[s][d0+1u], so0[s][d0+2u], so0[s][d0+3u])
                    : float4(so1[s][d0], so1[s][d0+1u], so1[s][d0+2u], so1[s][d0+3u]);
                tot += w * sv;
            }
        }
        const ulong off = (ulong(r) * MG_HEADS + (h0 + sg)) * MG_HEAD_DIM;
        const float4 gv = mg_load_bf16x4(gate + off + d0);
        const float4 sig = 1.0f / (1.0f + precise::exp(-gv));
        yv = (tot * ((denom > 0.0f) ? (1.0f / denom) : 0.0f)) * sig;
        am_sg = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
        if (lane == 0u) sm_am[sg] = am_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const ulong off4 = ((ulong(r) * MG_HEADS + (h0 + sg)) * MG_HEAD_DIM) >> 2;
        if (a.splits == 0u) {
            reinterpret_cast<device uint2*>(out_i8)[off4 + lane] = mg_pack_bf16x4(yv);
            return;
        }
        const bool is_g256 = (a.splits == 256u);
        const float am = is_g256 ? max(sm_am[0], sm_am[1]) : am_sg;
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        out_i8[off4 + lane] = char4(
            int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
        const uint stride = (a.sc_row_stride != 0u) ? a.sc_row_stride : a.rows;
        if (is_g256) {
            if (sg == 0u && lane == 0u) out_sc[ulong(pair) * stride + a.sc_row_off + r] = gsc;
        } else {
            if (lane == 0u) out_sc[ulong(h0 + sg) * stride + a.sc_row_off + r] = gsc;
        }
    }
}
