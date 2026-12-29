// Muse Glimmer 1.5 fused elementwise, sandwich RMSNorm, QK-norm+RoPE+KV-write, and softcap+argmax kernels
#include "mg_common.h"

// 1. Token embedding gather + weightless RMSNorm (register-cached, 1 DRAM pass for D=6656)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_embed_rms_norm(
    device const uint* ids [[buffer(0)]],
    device const bfloat* embed [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant MgNormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    if (r >= a.rows) return;
    const uint tok = ids[r];
    const uint D4 = a.D >> 2; // 1664 for D=6656
    device const bfloat* src = embed + ulong(tok) * a.D;
    device uint2* dst = reinterpret_cast<device uint2*>(out + ulong(r) * a.D);

    float4 xv[7];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 v = mg_load_bf16x4(src + (d4 << 2));
        xv[cnt++] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        dst[d4] = mg_pack_bf16x4(xv[idx++] * rstd);
    }
}

// 2. Gemma RMSNorm: y = bf16(rms_norm(x, eps) * (1.0 + w))
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_rms_norm_gemma(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant MgNormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    if (r >= a.rows) return;
    const uint D4 = a.D >> 2;
    device const bfloat* xr = x + ulong(r) * a.D;
    device uint2* yr = reinterpret_cast<device uint2*>(y + ulong(r) * a.D);

    float4 xv[7];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 v = mg_load_bf16x4(xr + (d4 << 2));
        xv[cnt++] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 wv = mg_load_bf16x4(w + (d4 << 2));
        const float4 sc = a.pre_is_gemma ? (1.0f + wv) : wv;
        yr[d4] = mg_pack_bf16x4(xv[idx++] * rstd * sc);
    }
}

// 3. Fused sandwich post-norm + residual add + next pre-norm (saves 2 full DRAM passes per sublayer)
//    res = bf16(res + bf16(rms_norm(upd, post_eps) * (1 + w_post)))
//    x_out = bf16(rms_norm(res, eps) * (pre_is_gemma ? (1 + w_pre) : w_pre))
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_post_norm_add_pre_norm(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* w_post [[buffer(2)]],
    device const bfloat* w_pre [[buffer(3)]],
    device bfloat* x_out [[buffer(4)]],
    constant MgNormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[8];
    threadgroup float part_h[8];
    if (r >= a.rows) return;
    const uint D4 = a.D >> 2;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device const bfloat* ur = upd + ulong(r) * a.D;
    device uint2* xo = reinterpret_cast<device uint2*>(x_out + ulong(r) * a.D);

    float4 uv[7];
    float ss_u = 0.0f;
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 u = mg_load_bf16x4(ur + (d4 << 2));
        uv[cnt++] = u;
        ss_u += dot(u, u);
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_u = (part_u[0] + part_u[1] + part_u[2] + part_u[3]) + (part_u[4] + part_u[5] + part_u[6] + part_u[7]);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float4 hv[7];
    float ss_h = 0.0f;
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 u = uv[idx];
        const float4 wv = mg_load_bf16x4(w_post + (d4 << 2));
        const float4 normed = float4(
            float(bfloat(u.x * rstd_u * (1.0f + wv.x))),
            float(bfloat(u.y * rstd_u * (1.0f + wv.y))),
            float(bfloat(u.z * rstd_u * (1.0f + wv.z))),
            float(bfloat(u.w * rstd_u * (1.0f + wv.w))));
        const float4 rv = float4(float2(as_type<bfloat2>(rr[d4].x)), float2(as_type<bfloat2>(rr[d4].y)));
        const uint2 h_packed = mg_pack_bf16x4(rv + normed);
        rr[d4] = h_packed;
        const float4 h_bf = float4(float2(as_type<bfloat2>(h_packed.x)), float2(as_type<bfloat2>(h_packed.y)));
        hv[idx++] = h_bf;
        ss_h += dot(h_bf, h_bf);
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_h = (part_h[0] + part_h[1] + part_h[2] + part_h[3]) + (part_h[4] + part_h[5] + part_h[6] + part_h[7]);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 wv = mg_load_bf16x4(w_pre + (d4 << 2));
        const float4 sc = a.pre_is_gemma ? (1.0f + wv) : wv;
        xo[d4] = mg_pack_bf16x4(hv[idx++] * rstd_h * sc);
    }
}

// 2b. Gemma RMSNorm + Zero-Barrier Simdgroup-Local I8_G128 Quantization (for W4A8/W8A8 NAX!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_rms_norm_gemma_i8(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device char4* y_i8     [[buffer(2)]],
    device float* y_sc     [[buffer(3)]], // [D/128, rows]
    constant MgNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    if (r >= a.rows) return;
    const uint D4 = a.D >> 2;
    device const bfloat* xr = x + ulong(r) * a.D;
    device char4* yr = y_i8 + ulong(r) * D4;

    float4 xv[7];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 v = mg_load_bf16x4(xr + (d4 << 2));
        xv[cnt++] = v;
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 wv = mg_load_bf16x4(w + (d4 << 2));
        const float4 sc = a.pre_is_gemma ? (1.0f + wv) : wv;
        const float4 yv = xv[idx++] * rstd * sc;
        const float am = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        yr[d4] = char4(
            int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) y_sc[ulong(d4 >> 5) * a.rows + r] = gsc;
    }
}

// 3b. Fused sandwich post-norm + residual add + next pre-norm + Zero-Barrier I8_G128 Quantization!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_post_norm_add_pre_norm_i8(
    device bfloat* res         [[buffer(0)]],
    device const bfloat* upd   [[buffer(1)]],
    device const bfloat* w_post [[buffer(2)]],
    device const bfloat* w_pre [[buffer(3)]],
    device char4* x_i8         [[buffer(4)]],
    device float* x_sc         [[buffer(5)]], // [D/128, rows]
    constant MgNormArgs& a     [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[8];
    threadgroup float part_h[8];
    if (r >= a.rows) return;
    const uint D4 = a.D >> 2;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device const bfloat* ur = upd + ulong(r) * a.D;
    device char4* xo = x_i8 + ulong(r) * D4;

    float4 uv[7];
    float ss_u = 0.0f;
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 u = mg_load_bf16x4(ur + (d4 << 2));
        uv[cnt++] = u;
        ss_u += dot(u, u);
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_u = (part_u[0] + part_u[1] + part_u[2] + part_u[3]) + (part_u[4] + part_u[5] + part_u[6] + part_u[7]);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float4 hv[7];
    float ss_h = 0.0f;
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 u = uv[idx];
        const float4 wv = mg_load_bf16x4(w_post + (d4 << 2));
        const float4 normed = float4(
            float(bfloat(u.x * rstd_u * (1.0f + wv.x))),
            float(bfloat(u.y * rstd_u * (1.0f + wv.y))),
            float(bfloat(u.z * rstd_u * (1.0f + wv.z))),
            float(bfloat(u.w * rstd_u * (1.0f + wv.w))));
        const float4 rv = float4(float2(as_type<bfloat2>(rr[d4].x)), float2(as_type<bfloat2>(rr[d4].y)));
        const uint2 h_packed = mg_pack_bf16x4(rv + normed);
        rr[d4] = h_packed;
        const float4 h_bf = float4(float2(as_type<bfloat2>(h_packed.x)), float2(as_type<bfloat2>(h_packed.y)));
        hv[idx++] = h_bf;
        ss_h += dot(h_bf, h_bf);
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_h = (part_h[0] + part_h[1] + part_h[2] + part_h[3]) + (part_h[4] + part_h[5] + part_h[6] + part_h[7]);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
        const float4 wv = mg_load_bf16x4(w_pre + (d4 << 2));
        const float4 sc = a.pre_is_gemma ? (1.0f + wv) : wv;
        const float4 yv = hv[idx++] * rstd_h * sc;
        const float am = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        xo[d4] = char4(
            int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) x_sc[ulong(d4 >> 5) * a.rows + r] = gsc;
    }
}

// 4. Fused Q/K RMSNorm + qk_scale (3.87 on Q) + RoPE (half-split) + KV cache write
//    Grid: (MG_HEADS + MG_KV_HEADS = 34, rows, 1), TG: (64, 1, 1)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_qk_norm_rope_kv(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]],
    device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]],
    constant MgQkRopeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    const uint h = tg.x;
    const uint r = tg.y;
    if (r >= a.rows || h >= (MG_HEADS + MG_KV_HEADS)) return;

    const uint half_d = MG_HEAD_DIM >> 1; // 64
    const uint kv_pos   = a.start_pos + r;
    const uint rope_pos = a.is_tree ? (a.start_pos + a.tree_depth[r]) : kv_pos;
    const bool is_q = (h < MG_HEADS);

    float x0, x1;
    if (is_q) {
        device bfloat* qh = q + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        x0 = float(qh[tid]);
        x1 = float(qh[tid + half_d]);
    } else {
        const uint kvh = h - MG_HEADS;
        device const bfloat* kh = k_in + (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        x0 = float(kh[tid]);
        x1 = float(kh[tid + half_d]);
    }

    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt((part[0] + part[1]) / float(MG_HEAD_DIM) + MG_RMS_EPS);

    const float scale = is_q ? (rstd * MG_QK_SCALE) : rstd;
    float y0 = float(bfloat(x0 * scale));
    float y1 = float(bfloat(x1 * scale));

    if (a.theta > 0.0f) {
        const float inv_freq = exp2((-float(2u * tid) / float(MG_HEAD_DIM)) * log2(a.theta));
        const float ang = float(rope_pos) * inv_freq;
        const float c = precise::cos(ang);
        const float s = precise::sin(ang);
        const float ry0 = y0 * c - y1 * s;
        const float ry1 = y1 * c + y0 * s;
        y0 = ry0;
        y1 = ry1;
    }

    if (is_q) {
        device bfloat* qh = q + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        qh[tid] = bfloat(y0);
        qh[tid + half_d] = bfloat(y1);
    } else {
        const uint kvh = h - MG_HEADS;
        const uint cpos = (a.ring_mask != 0u) ? (kv_pos & a.ring_mask) : kv_pos;
        const ulong dst_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        k_cache[dst_off + tid] = bfloat(y0);
        k_cache[dst_off + tid + half_d] = bfloat(y1);
        device const bfloat* vh = v_in + (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        v_cache[dst_off + tid] = vh[tid];
        v_cache[dst_off + tid + half_d] = vh[tid + half_d];
    }
}

// 4b. Compact winning tree path in a single layer's KV cache (win_rows[i] >= i, safe in-place left-to-right!)
//     Grid: (1, 1, 1), TG: (256, 1, 1) -> each thread copies 1 element of MG_KV_DIM=256 for K and V
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_compact_kv_layer(
    device bfloat* k_cache [[buffer(0)]],
    device bfloat* v_cache [[buffer(1)]],
    constant MgCompactArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= MG_KV_DIM) return;
    for (uint i = 0u; i < a.n_commit; ++i) {
        const uint src_r = a.win_rows[i];
        if (src_r != i) {
            const uint dp = a.pos0 + i;
            const uint sp = a.pos0 + src_r;
            const uint dcp = (a.ring_mask != 0u) ? (dp & a.ring_mask) : dp;
            const uint scp = (a.ring_mask != 0u) ? (sp & a.ring_mask) : sp;
            k_cache[ulong(dcp) * MG_KV_DIM + tid] = k_cache[ulong(scp) * MG_KV_DIM + tid];
            v_cache[ulong(dcp) * MG_KV_DIM + tid] = v_cache[ulong(scp) * MG_KV_DIM + tid];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// 4c. QK-norm + RoPE/NoPE + INT8 KV Cache Write (2x smaller memory & DRAM traffic for 13 full layers!)
//     Stores int8_t[max_ctx, 2, 128] + half[max_ctx, 2] per-token per-head scales.
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_qk_norm_rope_kv_i8(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]],
    device int8_t* k_cache [[buffer(3)]],
    device int8_t* v_cache [[buffer(4)]],
    device half* k_scale [[buffer(5)]],
    device half* v_scale [[buffer(6)]],
    constant MgQkRopeArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    threadgroup float part_v[2];
    const uint h = tg.x;
    const uint r = tg.y;
    if (r >= a.rows || h >= (MG_HEADS + MG_KV_HEADS)) return;

    const uint half_d = MG_HEAD_DIM >> 1; // 64
    const uint kv_pos   = a.start_pos + r;
    const uint rope_pos = a.is_tree ? (a.start_pos + a.tree_depth[r]) : kv_pos;
    const bool is_q = (h < MG_HEADS);

    float x0, x1;
    if (is_q) {
        device bfloat* qh = q + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        x0 = float(qh[tid]);
        x1 = float(qh[tid + half_d]);
    } else {
        const uint kvh = h - MG_HEADS;
        device const bfloat* kh = k_in + (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        x0 = float(kh[tid]);
        x1 = float(kh[tid + half_d]);
    }

    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt((part[0] + part[1]) / float(MG_HEAD_DIM) + MG_RMS_EPS);

    const float scale = is_q ? (rstd * MG_QK_SCALE) : rstd;
    float y0 = float(bfloat(x0 * scale));
    float y1 = float(bfloat(x1 * scale));

    if (a.theta > 0.0f) {
        const float inv_freq = exp2((-float(2u * tid) / float(MG_HEAD_DIM)) * log2(a.theta));
        const float ang = float(rope_pos) * inv_freq;
        const float c = precise::cos(ang);
        const float s = precise::sin(ang);
        const float ry0 = y0 * c - y1 * s;
        const float ry1 = y1 * c + y0 * s;
        y0 = ry0;
        y1 = ry1;
    }

    if (is_q) {
        device bfloat* qh = q + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        qh[tid] = bfloat(y0);
        qh[tid + half_d] = bfloat(y1);
    } else {
        const uint kvh = h - MG_HEADS;
        device const bfloat* vh = v_in + (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        const float v0 = float(vh[tid]);
        const float v1 = float(vh[tid + half_d]);

        const float km = simd_max(max(fabs(y0), fabs(y1)));
        const float vm = simd_max(max(fabs(v0), fabs(v1)));
        if (lane == 0u) { part[sg] = km; part_v[sg] = vm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float k_amax = max(part[0], part[1]);
        const float v_amax = max(part_v[0], part_v[1]);
        const float ks = (k_amax > 1e-12f) ? (k_amax / 127.0f) : 0.0f;
        const float vs = (v_amax > 1e-12f) ? (v_amax / 127.0f) : 0.0f;
        const float iks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        const float ivs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;

        const uint cpos = (a.ring_mask != 0u) ? (kv_pos & a.ring_mask) : kv_pos;
        const ulong sc_idx = ulong(cpos) * MG_KV_HEADS + kvh;
        if (tid == 0u) {
            k_scale[sc_idx] = half(ks);
            v_scale[sc_idx] = half(vs);
        }
        const ulong dst_off = sc_idx * MG_HEAD_DIM;
        k_cache[dst_off + tid]          = int8_t(clamp(rint(y0 * iks), -127.0f, 127.0f));
        k_cache[dst_off + tid + half_d] = int8_t(clamp(rint(y1 * iks), -127.0f, 127.0f));
        v_cache[dst_off + tid]          = int8_t(clamp(rint(v0 * ivs), -127.0f, 127.0f));
        v_cache[dst_off + tid + half_d] = int8_t(clamp(rint(v1 * ivs), -127.0f, 127.0f));
    }
}

// 4d. Compact winning tree path in an INT8 KV cache layer
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_compact_kv_layer_i8(
    device int8_t* k_cache [[buffer(0)]],
    device int8_t* v_cache [[buffer(1)]],
    device half* k_scale [[buffer(2)]],
    device half* v_scale [[buffer(3)]],
    constant MgCompactArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid >= MG_KV_DIM) return;
    for (uint i = 0u; i < a.n_commit; ++i) {
        const uint src_r = a.win_rows[i];
        if (src_r != i) {
            const uint dp = a.pos0 + i;
            const uint sp = a.pos0 + src_r;
            const uint dcp = (a.ring_mask != 0u) ? (dp & a.ring_mask) : dp;
            const uint scp = (a.ring_mask != 0u) ? (sp & a.ring_mask) : sp;
            k_cache[ulong(dcp) * MG_KV_DIM + tid] = k_cache[ulong(scp) * MG_KV_DIM + tid];
            v_cache[ulong(dcp) * MG_KV_DIM + tid] = v_cache[ulong(scp) * MG_KV_DIM + tid];
            if (tid < MG_KV_HEADS) {
                k_scale[ulong(dcp) * MG_KV_HEADS + tid] = k_scale[ulong(scp) * MG_KV_HEADS + tid];
                v_scale[ulong(dcp) * MG_KV_HEADS + tid] = v_scale[ulong(scp) * MG_KV_HEADS + tid];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// 5. In-place attention output gating: attn = bf16(sigmoid(gate) * attn)
[[kernel]]
void mg_sigmoid_mul(
    device const bfloat* gate [[buffer(0)]],
    device bfloat* attn [[buffer(1)]],
    constant uint& count4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count4) return;
    const float4 gv = mg_load_bf16x4(gate + (gid << 2));
    device uint2* a4 = reinterpret_cast<device uint2*>(attn);
    const float4 av = float4(float2(as_type<bfloat2>(a4[gid].x)), float2(as_type<bfloat2>(a4[gid].y)));
    a4[gid] = mg_pack_bf16x4(float4(
        mg_sigmoid(gv.x) * av.x,
        mg_sigmoid(gv.y) * av.y,
        mg_sigmoid(gv.z) * av.z,
        mg_sigmoid(gv.w) * av.w));
}

// 6. SwiGLU: act = bf16(silu(gate) * up)
[[kernel]]
void mg_swiglu(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* act [[buffer(2)]],
    constant uint& count4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count4) return;
    const float4 gv = mg_load_bf16x4(gate + (gid << 2));
    const float4 uv = mg_load_bf16x4(up + (gid << 2));
    reinterpret_cast<device uint2*>(act)[gid] = mg_pack_bf16x4(float4(
        mg_silu(gv.x) * uv.x,
        mg_silu(gv.y) * uv.y,
        mg_silu(gv.z) * uv.z,
        mg_silu(gv.w) * uv.w));
}

// 7. Logits output_multiplier + tanh softcap + deterministic argmax
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_softcap_argmax(
    device float* logits [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    constant MgSoftcapArgs& a [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_val[8];
    threadgroup uint sg_idx[8];
    if (r >= a.rows) return;

    device float4* row4 = reinterpret_cast<device float4*>(logits + ulong(r) * a.vocab);
    const uint vocab4 = a.vocab >> 2;
    const float inv_cap = (a.softcap > 0.0f) ? (1.0f / a.softcap) : 0.0f;

    float bv = -INFINITY;
    uint bi = 0u;
    for (uint v4 = tid; v4 < vocab4; v4 += 256u) {
        float4 val = row4[v4] * a.out_mult;
        if (a.softcap > 0.0f) {
            val = float4(
                a.softcap * precise::tanh(clamp(val.x * inv_cap, -15.0f, 15.0f)),
                a.softcap * precise::tanh(clamp(val.y * inv_cap, -15.0f, 15.0f)),
                a.softcap * precise::tanh(clamp(val.z * inv_cap, -15.0f, 15.0f)),
                a.softcap * precise::tanh(clamp(val.w * inv_cap, -15.0f, 15.0f)));
        }
        row4[v4] = val;
        const uint b = v4 << 2;
        if (val.x > bv || (val.x == bv && b < bi))        { bv = val.x; bi = b; }
        if (val.y > bv || (val.y == bv && (b + 1u) < bi)) { bv = val.y; bi = b + 1u; }
        if (val.z > bv || (val.z == bv && (b + 2u) < bi)) { bv = val.z; bi = b + 2u; }
        if (val.w > bv || (val.w == bv && (b + 3u) < bi)) { bv = val.w; bi = b + 3u; }
    }
    #pragma clang loop unroll(full)
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sg_val[sg] = bv; sg_idx[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_val[0];
        uint fi = sg_idx[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_val[s] > fv || (sg_val[s] == fv && sg_idx[s] < fi)) { fv = sg_val[s]; fi = sg_idx[s]; }
        }
        out_tokens[r] = fi;
    }
}
