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

    const uint q_pos = a.is_tree ? (a.start_pos + a.tree_depth[r]) : (a.start_pos + r);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint k_min = (is_sliding && (q_pos + 1u) > a.window) ? (q_pos + 1u - a.window) : 0u;
    const uint k_end = a.is_tree ? (a.start_pos + a.rows) : (q_pos + 1u);
    const uint total_k = k_end - k_min;
    const uint r_mask = a.is_tree ? a.tree_mask[r] : 0xffffffffu;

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

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// -----------------------------------------------------------------------------
// 4. Metal 4 NAX Split-K FlashAttention for GQA=16 (M<=16 Tree Verify & Long Context!)
//    Grid: (MG_KV_HEADS=2, 8 /* 2 Q-heads/TG */, splits), TG: (128, 1, 1)
//    Shares every 32-token K/V tile across 32 queries (32x less DRAM KV reads!)
//    128-thread parallel softmax (4 threads/row via simd_shuffle_xor, 100% ALU util!)
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_gqa16_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_m [[buffer(4)]],
    device float* part_l [[buffer(5)]],
    constant MgAttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh    = tg.x;
    const uint r_base = (tg.y >> 3) * 16u;
    const uint qg     = tg.y & 7u;
    const uint sp     = tg.z;
    if (kvh >= MG_KV_HEADS || r_base >= a.rows || sp >= a.splits) return;

    const uint h0 = kvh * MG_GQA_RATIO + qg * 2u;
    const uint M = min(a.rows - r_base, 16u);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint max_qpos = a.is_tree ? (a.start_pos + 15u) : (a.start_pos + r_base + M - 1u);
    const uint k_min_all = (is_sliding && (a.start_pos + 1u) > a.window) ? (a.start_pos + 1u - a.window) : 0u;
    const uint k_end_all = a.is_tree ? (a.start_pos + a.rows) : (max_qpos + 1u);
    const uint total_k = (k_end_all > k_min_all) ? (k_end_all - k_min_all) : 0u;

    const uint chunk = (total_k + a.splits - 1u) / a.splits;
    const uint sp_start = k_min_all + sp * chunk;
    const uint sp_end   = min(sp_start + chunk, k_end_all);

    if (sp_start >= sp_end) {
        if (tid < 32u) {
            const uint r = tid & 15u;
            const uint hi = tid >> 4;
            if (r < M) {
                const ulong idx = (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    threadgroup bfloat smQ[32 * 128];
    threadgroup bfloat smKV[32 * 128];
    threadgroup float  smS[32 * 32];
    threadgroup bfloat smP[32 * 32];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];

    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5;
        const uint d4 = i & 31u;
        const uint r  = qr & 15u;
        const uint hi = qr >> 4;
        float4 qv = float4(0.0f);
        if (r < M) {
            qv = mg_load_bf16x4(q + (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * a.sm_scale;
        }
        smQ[qr * 128u + (d4 << 2) + 0u] = bfloat(qv.x);
        smQ[qr * 128u + (d4 << 2) + 1u] = bfloat(qv.y);
        smQ[qr * 128u + (d4 << 2) + 2u] = bfloat(qv.z);
        smQ[qr * 128u + (d4 << 2) + 3u] = bfloat(qv.w);
    }
    if (tid < 32u) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ,  dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smKV, dextents<int32_t, 2>(128, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP,  dextents<int32_t, 2>(32,  32));
    auto tS  = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS,  dextents<int32_t, 2>(32,  32));

    constexpr auto dQK = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<32, 32>(0, 0);
    auto sV0 = tKV.slice<128, 32>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i)
        if (accO.is_valid_element(i)) accO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint qr  = tid >> 2;  // 0..31
    const uint sub = tid & 3u;  // 0..3 (each thread handles 8 cols of the 32-col score row)
    const uint r_me = qr & 15u;
    const uint r_abs = r_base + r_me;
    const uint q_pos_me = (r_me < M) ? (a.is_tree ? (a.start_pos + a.tree_depth[r_abs]) : (a.start_pos + r_abs)) : 0u;
    const uint k_min_me = (is_sliding && (q_pos_me + 1u) > a.window) ? (q_pos_me + 1u - a.window) : 0u;
    const uint r_mask_me = (r_me < M && a.is_tree) ? a.tree_mask[r_abs] : 0xffffffffu;

    for (uint kb = sp_start; kb < sp_end; kb += 32u) {
        const uint klen = min(32u, sp_end - kb);

        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j  = i >> 5;
            const uint d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const uint kp = kb + j;
                const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
                const ulong koff = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (d4 << 2);
                v = *reinterpret_cast<device const uint2*>(k_cache + koff);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tKV.slice<128, 32>(0, 0);
        auto sS = tS.slice<32, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 128-thread parallel softmax (4 threads per row via 2 simd_shuffle_xor!)
        {
            float vals[8];
            float bm = -INFINITY;
            const uint j0 = sub * 8u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint j = j0 + k;
                float sc = -INFINITY;
                if (j < klen && r_me < M) {
                    const uint kp = kb + j;
                    bool ok = (kp >= k_min_me);
                    if (ok) {
                        if (a.is_tree) {
                            if (kp >= a.start_pos) ok = (((r_mask_me >> (kp - a.start_pos)) & 1u) != 0u);
                        } else {
                            ok = (kp <= q_pos_me);
                        }
                    }
                    if (ok) sc = smS[qr * 32u + j];
                }
                vals[k] = sc;
                bm = max(bm, sc);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2((m_old - m_new) * LOG2E);
            float bl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const float p = (vals[k] > -1e30f) ? fast::exp2((vals[k] - m_new) * LOG2E) : 0.0f;
                smP[qr * 32u + j0 + k] = bfloat(p);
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

        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j  = i >> 5;
            const uint d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const uint kp = kb + j;
                const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
                const ulong voff = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (d4 << 2);
                v = *reinterpret_cast<device const uint2*>(v_cache + voff);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) {
                auto idx = accO.get_multidimensional_index(i);
                accO[i] *= row_alpha[idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sP = tP.slice<32, 32>(0, 0);
        auto sV = tKV.slice<128, 32>(0, 0);
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        const uint r  = tid & 15u;
        const uint hi = tid >> 4;
        if (r < M) {
            const ulong idx = (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
            part_m[idx] = row_m[tid];
            part_l[idx] = row_l[tid];
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d  = uint(idx[0]);
            const uint qr_i = uint(idx[1]);
            const uint r  = qr_i & 15u;
            const uint hi = qr_i >> 4;
            if (r < M) {
                const ulong oidx = (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
                part_o[oidx * MG_HEAD_DIM + d] = accO[i];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. FUSED Metal 4 NAX FlashAttention + Sigmoid Gate for Causal Prefill (M >= 16)!
//    Grid: (MG_KV_HEADS=2, 8 /* 2 Q-heads/TG */, (rows + 15) / 16), TG: (128, 1, 1)
//    Zero Split-K partial buffers, zero reduce pass, 32x less KV reads, causal early-exit!
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_prefill_gated(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant MgAttnArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x;
    const uint qg  = tg.y;
    const uint r0  = tg.z * 16u;
    if (kvh >= MG_KV_HEADS || qg >= 8u || r0 >= a.rows) return;

    const uint h0 = kvh * MG_GQA_RATIO + qg * 2u;
    const uint M = min(16u, a.rows - r0);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint min_qpos = a.start_pos + r0;
    const uint max_qpos = a.start_pos + r0 + M - 1u;
    const uint k_min_all = (is_sliding && (min_qpos + 1u) > a.window) ? (min_qpos + 1u - a.window) : 0u;
    const uint k_end_all = max_qpos + 1u;

    threadgroup bfloat smQ[32 * 128];
    threadgroup bfloat smKV[32 * 128];
    threadgroup float  smS[32 * 32];
    threadgroup bfloat smP[32 * 32];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];

    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5;
        const uint d4 = i & 31u;
        const uint r  = qr & 15u;
        const uint hi = qr >> 4;
        float4 qv = float4(0.0f);
        if (r < M) {
            qv = mg_load_bf16x4(q + (ulong(r0 + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * a.sm_scale;
        }
        smQ[qr * 128u + (d4 << 2) + 0u] = bfloat(qv.x);
        smQ[qr * 128u + (d4 << 2) + 1u] = bfloat(qv.y);
        smQ[qr * 128u + (d4 << 2) + 2u] = bfloat(qv.z);
        smQ[qr * 128u + (d4 << 2) + 3u] = bfloat(qv.w);
    }
    if (tid < 32u) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ,  dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smKV, dextents<int32_t, 2>(128, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP,  dextents<int32_t, 2>(32,  32));
    auto tS  = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS,  dextents<int32_t, 2>(32,  32));

    constexpr auto dQK = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<32, 32>(0, 0);
    auto sV0 = tKV.slice<128, 32>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i)
        if (accO.is_valid_element(i)) accO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint qr  = tid >> 2;
    const uint sub = tid & 3u;
    const uint r_me = qr & 15u;
    const uint q_pos_me = a.start_pos + r0 + r_me;
    const uint k_min_me = (is_sliding && (q_pos_me + 1u) > a.window) ? (q_pos_me + 1u - a.window) : 0u;

    for (uint kb = k_min_all; kb < k_end_all; kb += 32u) {
        const uint klen = min(32u, k_end_all - kb);

        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j  = i >> 5;
            const uint d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const uint kp = kb + j;
                const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
                const ulong koff = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (d4 << 2);
                v = *reinterpret_cast<device const uint2*>(k_cache + koff);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tKV.slice<128, 32>(0, 0);
        auto sS = tS.slice<32, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float vals[8];
            float bm = -INFINITY;
            const uint j0 = sub * 8u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint j = j0 + k;
                float sc = -INFINITY;
                if (j < klen && r_me < M) {
                    const uint kp = kb + j;
                    if (kp >= k_min_me && kp <= q_pos_me) sc = smS[qr * 32u + j];
                }
                vals[k] = sc;
                bm = max(bm, sc);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2((m_old - m_new) * LOG2E);
            float bl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const float p = (vals[k] > -1e30f) ? fast::exp2((vals[k] - m_new) * LOG2E) : 0.0f;
                smP[qr * 32u + j0 + k] = bfloat(p);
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

        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j  = i >> 5;
            const uint d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const uint kp = kb + j;
                const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
                const ulong voff = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (d4 << 2);
                v = *reinterpret_cast<device const uint2*>(v_cache + voff);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) {
                auto idx = accO.get_multidimensional_index(i);
                accO[i] *= row_alpha[idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sP = tP.slice<32, 32>(0, 0);
        auto sV = tKV.slice<128, 32>(0, 0);
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Finalize: normalize by row_l and apply fused sigmoid(gate) directly into out!
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d  = uint(idx[0]);
            const uint qr_i = uint(idx[1]);
            const uint r  = qr_i & 15u;
            const uint hi = qr_i >> 4;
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
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint kvh = tg.x;
    const uint r   = tg.y;
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || r >= a.rows || sp >= a.splits) return;

    const uint q_pos = a.is_tree ? (a.start_pos + a.tree_depth[r]) : (a.start_pos + r);
    const uint k_end = a.is_tree ? (a.start_pos + a.rows) : (q_pos + 1u);
    const uint r_mask = a.is_tree ? a.tree_mask[r] : 0xffffffffu;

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
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh    = tg.x;
    const uint r_base = (tg.y >> 3) * 16u;
    const uint qg     = tg.y & 7u;
    const uint sp     = tg.z;
    if (kvh >= MG_KV_HEADS || r_base >= a.rows || sp >= a.splits) return;

    const uint h0 = kvh * MG_GQA_RATIO + qg * 2u;
    const uint M = min(a.rows - r_base, 16u);
    const uint k_end_all = a.start_pos + a.rows;
    const uint chunk = (k_end_all + a.splits - 1u) / a.splits;
    const uint sp_start = sp * chunk;
    const uint sp_end   = min(sp_start + chunk, k_end_all);

    if (sp_start >= sp_end) {
        if (tid < 32u) {
            const uint r = tid & 15u, hi = tid >> 4;
            if (r < M) {
                const ulong idx = (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
                part_m[idx] = -INFINITY; part_l[idx] = 0.0f;
            }
        }
        return;
    }

    threadgroup bfloat smQ[32 * 128];
    threadgroup bfloat smKV[32 * 128];
    threadgroup float  smS[32 * 32];
    threadgroup bfloat smP[32 * 32];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];

    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5, d4 = i & 31u, r = qr & 15u, hi = qr >> 4;
        float4 qv = (r < M) ? (mg_load_bf16x4(q + (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * a.sm_scale) : float4(0.0f);
        *reinterpret_cast<threadgroup uint2*>(smQ + qr * 128u + (d4 << 2)) = mg_pack_bf16x4(qv);
    }
    if (tid < 32u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ,  dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smKV, dextents<int32_t, 2>(128, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP,  dextents<int32_t, 2>(32,  32));
    auto tS  = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS,  dextents<int32_t, 2>(32,  32));

    constexpr auto dQK = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<32, 32>(0, 0);
    auto sV0 = tKV.slice<128, 32>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) if (accO.is_valid_element(i)) accO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint qr  = tid >> 2, sub = tid & 3u, r_me = qr & 15u, r_abs = r_base + r_me;
    const uint q_pos_me = (r_me < M) ? (a.is_tree ? (a.start_pos + a.tree_depth[r_abs]) : (a.start_pos + r_abs)) : 0u;
    const uint r_mask_me = (r_me < M && a.is_tree) ? a.tree_mask[r_abs] : 0xffffffffu;

    for (uint kb = sp_start; kb < sp_end; kb += 32u) {
        const uint klen = min(32u, sp_end - kb);

        // Load INT8 K -> dequant into smKV (2x less DRAM read!)
        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j = i >> 5, d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const ulong sc_idx = ulong(kb + j) * MG_KV_HEADS + kvh;
                const float4 kf = mg_load_i8x4(k_cache + sc_idx * MG_HEAD_DIM + (d4 << 2), float(k_scale[sc_idx]));
                v = mg_pack_bf16x4(kf);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tKV.slice<128, 32>(0, 0);
        auto sS = tS.slice<32, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float vals[8];
            float bm = -INFINITY;
            const uint j0 = sub * 8u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint j = j0 + k;
                float sc = -INFINITY;
                if (j < klen && r_me < M) {
                    const uint kp = kb + j;
                    bool ok = true;
                    if (a.is_tree) { if (kp >= a.start_pos) ok = (((r_mask_me >> (kp - a.start_pos)) & 1u) != 0u); }
                    else           { ok = (kp <= q_pos_me); }
                    if (ok) sc = smS[qr * 32u + j];
                }
                vals[k] = sc;
                bm = max(bm, sc);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2((m_old - m_new) * LOG2E);
            float bl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const float p = (vals[k] > -1e30f) ? fast::exp2((vals[k] - m_new) * LOG2E) : 0.0f;
                smP[qr * 32u + j0 + k] = bfloat(p);
                bl += p;
            }
            bl += simd_shuffle_xor(bl, 1);
            bl += simd_shuffle_xor(bl, 2);
            if (sub == 0u) { row_m[qr] = m_new; row_l[qr] = row_l[qr] * alpha + bl; row_alpha[qr] = alpha; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load INT8 V -> dequant into smKV (2x less DRAM read!)
        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j = i >> 5, d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const ulong sc_idx = ulong(kb + j) * MG_KV_HEADS + kvh;
                const float4 vf = mg_load_i8x4(v_cache + sc_idx * MG_HEAD_DIM + (d4 << 2), float(v_scale[sc_idx]));
                v = mg_pack_bf16x4(vf);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) { auto idx = accO.get_multidimensional_index(i); accO[i] *= row_alpha[idx[1]]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sP = tP.slice<32, 32>(0, 0);
        auto sV = tKV.slice<128, 32>(0, 0);
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32u) {
        const uint r = tid & 15u, hi = tid >> 4;
        if (r < M) {
            const ulong idx = (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
            part_m[idx] = row_m[tid]; part_l[idx] = row_l[tid];
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d = uint(idx[0]), qr_i = uint(idx[1]), r = qr_i & 15u, hi = qr_i >> 4;
            if (r < M) {
                const ulong oidx = (ulong(r_base + r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
                part_o[oidx * MG_HEAD_DIM + d] = accO[i];
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_prefill_gated_i8(
    device const bfloat* q [[buffer(0)]],
    device const int8_t* k_cache [[buffer(1)]],
    device const int8_t* v_cache [[buffer(2)]],
    device const half* k_scale [[buffer(3)]],
    device const half* v_scale [[buffer(4)]],
    device const bfloat* gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant MgAttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x, qg = tg.y, r0 = tg.z * 16u;
    if (kvh >= MG_KV_HEADS || qg >= 8u || r0 >= a.rows) return;

    const uint h0 = kvh * MG_GQA_RATIO + qg * 2u;
    const uint M = min(16u, a.rows - r0);
    const uint k_end_all = a.start_pos + r0 + M;

    threadgroup bfloat smQ[32 * 128];
    threadgroup bfloat smKV[32 * 128];
    threadgroup float  smS[32 * 32];
    threadgroup bfloat smP[32 * 32];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];

    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5, d4 = i & 31u, r = qr & 15u, hi = qr >> 4;
        float4 qv = (r < M) ? (mg_load_bf16x4(q + (ulong(r0 + r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * a.sm_scale) : float4(0.0f);
        *reinterpret_cast<threadgroup uint2*>(smQ + qr * 128u + (d4 << 2)) = mg_pack_bf16x4(qv);
    }
    if (tid < 32u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; row_alpha[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ,  dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smKV, dextents<int32_t, 2>(128, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP,  dextents<int32_t, 2>(32,  32));
    auto tS  = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS,  dextents<int32_t, 2>(32,  32));

    constexpr auto dQK = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<32, 32>(0, 0);
    auto sV0 = tKV.slice<128, 32>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) if (accO.is_valid_element(i)) accO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint qr = tid >> 2, sub = tid & 3u, r_me = qr & 15u;
    const uint q_pos_me = a.start_pos + r0 + r_me;

    for (uint kb = 0u; kb < k_end_all; kb += 32u) {
        const uint klen = min(32u, k_end_all - kb);

        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j = i >> 5, d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const ulong sc_idx = ulong(kb + j) * MG_KV_HEADS + kvh;
                v = mg_pack_bf16x4(mg_load_i8x4(k_cache + sc_idx * MG_HEAD_DIM + (d4 << 2), float(k_scale[sc_idx])));
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tKV.slice<128, 32>(0, 0);
        auto sS = tS.slice<32, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            float vals[8];
            float bm = -INFINITY;
            const uint j0 = sub * 8u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const uint j = j0 + k;
                float sc = (j < klen && r_me < M && (kb + j) <= q_pos_me) ? smS[qr * 32u + j] : -INFINITY;
                vals[k] = sc;
                bm = max(bm, sc);
            }
            bm = max(bm, simd_shuffle_xor(bm, 1));
            bm = max(bm, simd_shuffle_xor(bm, 2));

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2((m_old - m_new) * LOG2E);
            float bl = 0.0f;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 8u; ++k) {
                const float p = (vals[k] > -1e30f) ? fast::exp2((vals[k] - m_new) * LOG2E) : 0.0f;
                smP[qr * 32u + j0 + k] = bfloat(p);
                bl += p;
            }
            bl += simd_shuffle_xor(bl, 1);
            bl += simd_shuffle_xor(bl, 2);
            if (sub == 0u) { row_m[qr] = m_new; row_l[qr] = row_l[qr] * alpha + bl; row_alpha[qr] = alpha; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j = i >> 5, d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const ulong sc_idx = ulong(kb + j) * MG_KV_HEADS + kvh;
                v = mg_pack_bf16x4(mg_load_i8x4(v_cache + sc_idx * MG_HEAD_DIM + (d4 << 2), float(v_scale[sc_idx])));
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) { auto idx = accO.get_multidimensional_index(i); accO[i] *= row_alpha[idx[1]]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sP = tP.slice<32, 32>(0, 0);
        auto sV = tKV.slice<128, 32>(0, 0);
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d = uint(idx[0]), qr_i = uint(idx[1]), r = qr_i & 15u, hi = qr_i >> 4;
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
