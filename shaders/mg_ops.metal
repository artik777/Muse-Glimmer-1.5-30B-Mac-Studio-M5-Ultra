// Muse Glimmer 1.5 fused elementwise, sandwich RMSNorm, QK-norm+RoPE+KV-write, and softcap+argmax kernels
#include "mg_common.h"

// Wave 23A: GPU 16 KiB UltraFusion page-striping kernel (faults pages across all 80 GPU cores / both dies before pread!)
[[kernel]]
void mg_touch_slab(
    device uint* buf       [[buffer(0)]],
    constant uint& n_pages [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n_pages) buf[ulong(gid) * 4096u] = 0u;
}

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

// 2c. Gemma RMSNorm + Zero-Barrier Simdgroup-Local I8_G256 Quantization (for W4A8_G256 / W8A8_G256 NAX!)
//     Each simdgroup (32 lanes x 8 = 256 elements) quantizes 1 exact G256 group with ZERO barriers!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_rms_norm_gemma_i8_g256(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device char4* y_i8     [[buffer(2)]],
    device float* y_sc     [[buffer(3)]], // [D/256, rows]
    constant MgNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    if (r >= a.rows) return;
    const uint G = a.D >> 8;
    const uint D4 = a.D >> 2;
    device const bfloat* xr = x + ulong(r) * a.D;
    device char4* yr = y_i8 + ulong(r) * D4;

    float4 xv0[4], xv1[4];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 v0 = mg_load_bf16x4(xr + (d4_0 << 2));
        const float4 v1 = mg_load_bf16x4(xr + (d4_1 << 2));
        xv0[cnt] = v0; xv1[cnt] = v1; ++cnt;
        ss += dot(v0, v0) + dot(v1, v1);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    uint idx = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 w0 = mg_load_bf16x4(w + (d4_0 << 2));
        const float4 w1 = mg_load_bf16x4(w + (d4_1 << 2));
        const float4 y0 = xv0[idx] * rstd * (a.pre_is_gemma ? (1.0f + w0) : w0);
        const float4 y1 = xv1[idx] * rstd * (a.pre_is_gemma ? (1.0f + w1) : w1);
        ++idx;
        const float m0 = max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w)));
        const float m1 = max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)));
        const float am = simd_max(max(m0, m1));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        yr[d4_0] = char4(
            int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
        yr[d4_1] = char4(
            int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) y_sc[ulong(g) * a.rows + r] = gsc;
    }
}

// 2c2. Dual-output RMSNorm: writes BOTH bfloat y_bf16 AND char4 y_i8 + y_sc (for DFlash-2 conv_proj W4A8!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_rms_norm_bf16_i8(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device uint2* y_bf16   [[buffer(2)]],
    device char4* y_i8     [[buffer(3)]],
    device float* y_sc     [[buffer(4)]], // [D/128, rows]
    constant MgNormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    if (r >= a.rows) return;
    const uint G = a.D >> 7;
    const uint D4 = a.D >> 2;
    device const bfloat* xr = x + ulong(r) * a.D;
    device uint2* yb = y_bf16 + ulong(r) * D4;
    device char4* yr = y_i8 + ulong(r) * D4;

    float4 xv[7];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4 = (g << 5) + lane;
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
    for (uint g = sg; g < G; g += 8u) {
        const uint d4 = (g << 5) + lane;
        const float4 wv = mg_load_bf16x4(w + (d4 << 2));
        const float4 y = xv[idx++] * rstd * (a.pre_is_gemma ? (1.0f + wv) : wv);
        yb[d4] = mg_pack_bf16x4(y);
        const float am = simd_max(max(max(fabs(y.x), fabs(y.y)), max(fabs(y.z), fabs(y.w))));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        yr[d4] = char4(
            int8_t(rint(clamp(y.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) y_sc[ulong(g) * a.rows + r] = gsc;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_rms_norm_bf16_i8_g256(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device uint2* y_bf16   [[buffer(2)]],
    device char4* y_i8     [[buffer(3)]],
    device float* y_sc     [[buffer(4)]], // [D/256, rows]
    constant MgNormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8];
    if (r >= a.rows) return;
    const uint G = a.D >> 8;
    const uint D4 = a.D >> 2;
    device const bfloat* xr = x + ulong(r) * a.D;
    device uint2* yb = y_bf16 + ulong(r) * D4;
    device char4* yr = y_i8 + ulong(r) * D4;

    float4 xv0[4], xv1[4];
    float ss = 0.0f;
    uint cnt = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 v0 = mg_load_bf16x4(xr + (d4_0 << 2));
        const float4 v1 = mg_load_bf16x4(xr + (d4_1 << 2));
        xv0[cnt] = v0; xv1[cnt] = v1; ++cnt;
        ss += dot(v0, v0) + dot(v1, v1);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    uint idx = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 w0 = mg_load_bf16x4(w + (d4_0 << 2));
        const float4 w1 = mg_load_bf16x4(w + (d4_1 << 2));
        const float4 y0 = xv0[idx] * rstd * (a.pre_is_gemma ? (1.0f + w0) : w0);
        const float4 y1 = xv1[idx] * rstd * (a.pre_is_gemma ? (1.0f + w1) : w1);
        ++idx;
        yb[d4_0] = mg_pack_bf16x4(y0);
        yb[d4_1] = mg_pack_bf16x4(y1);
        const float m0 = max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w)));
        const float m1 = max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)));
        const float am = simd_max(max(m0, m1));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        yr[d4_0] = char4(
            int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
        yr[d4_1] = char4(
            int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) y_sc[ulong(g) * a.rows + r] = gsc;
    }
}

// 3d. Fused sandwich post-norm + residual add + next pre-norm + Zero-Barrier I8_G256 Quantization!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_post_norm_add_pre_norm_i8_g256(
    device bfloat* res          [[buffer(0)]],
    device const bfloat* upd    [[buffer(1)]],
    device const bfloat* w_post [[buffer(2)]],
    device const bfloat* w_pre  [[buffer(3)]],
    device char4* x_i8          [[buffer(4)]],
    device float* x_sc          [[buffer(5)]], // [D/256, rows]
    constant MgNormArgs& a      [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[8];
    threadgroup float part_h[8];
    if (r >= a.rows) return;
    const uint G = a.D >> 8;
    const uint D4 = a.D >> 2;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device const bfloat* ur = upd + ulong(r) * a.D;
    device char4* xo = x_i8 + ulong(r) * D4;

    float4 uv0[4], uv1[4];
    float ss_u = 0.0f;
    uint cnt = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 u0 = mg_load_bf16x4(ur + (d4_0 << 2));
        const float4 u1 = mg_load_bf16x4(ur + (d4_1 << 2));
        uv0[cnt] = u0; uv1[cnt] = u1; ++cnt;
        ss_u += dot(u0, u0) + dot(u1, u1);
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_u = (part_u[0] + part_u[1] + part_u[2] + part_u[3]) + (part_u[4] + part_u[5] + part_u[6] + part_u[7]);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float4 hv0[4], hv1[4];
    float ss_h = 0.0f;
    uint idx = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 u0 = uv0[idx], u1 = uv1[idx];
        const float4 wp0 = mg_load_bf16x4(w_post + (d4_0 << 2));
        const float4 wp1 = mg_load_bf16x4(w_post + (d4_1 << 2));
        const float4 n0 = float4(
            float(bfloat(u0.x * rstd_u * (1.0f + wp0.x))), float(bfloat(u0.y * rstd_u * (1.0f + wp0.y))),
            float(bfloat(u0.z * rstd_u * (1.0f + wp0.z))), float(bfloat(u0.w * rstd_u * (1.0f + wp0.w))));
        const float4 n1 = float4(
            float(bfloat(u1.x * rstd_u * (1.0f + wp1.x))), float(bfloat(u1.y * rstd_u * (1.0f + wp1.y))),
            float(bfloat(u1.z * rstd_u * (1.0f + wp1.z))), float(bfloat(u1.w * rstd_u * (1.0f + wp1.w))));
        const float4 r0 = float4(float2(as_type<bfloat2>(rr[d4_0].x)), float2(as_type<bfloat2>(rr[d4_0].y)));
        const float4 r1 = float4(float2(as_type<bfloat2>(rr[d4_1].x)), float2(as_type<bfloat2>(rr[d4_1].y)));
        const uint2 hp0 = mg_pack_bf16x4(r0 + n0);
        const uint2 hp1 = mg_pack_bf16x4(r1 + n1);
        rr[d4_0] = hp0; rr[d4_1] = hp1;
        const float4 hb0 = float4(float2(as_type<bfloat2>(hp0.x)), float2(as_type<bfloat2>(hp0.y)));
        const float4 hb1 = float4(float2(as_type<bfloat2>(hp1.x)), float2(as_type<bfloat2>(hp1.y)));
        hv0[idx] = hb0; hv1[idx] = hb1; ++idx;
        ss_h += dot(hb0, hb0) + dot(hb1, hb1);
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_h = (part_h[0] + part_h[1] + part_h[2] + part_h[3]) + (part_h[4] + part_h[5] + part_h[6] + part_h[7]);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    idx = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 w0 = mg_load_bf16x4(w_pre + (d4_0 << 2));
        const float4 w1 = mg_load_bf16x4(w_pre + (d4_1 << 2));
        const float4 y0 = hv0[idx] * rstd_h * (a.pre_is_gemma ? (1.0f + w0) : w0);
        const float4 y1 = hv1[idx] * rstd_h * (a.pre_is_gemma ? (1.0f + w1) : w1);
        ++idx;
        const float m0 = max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w)));
        const float m1 = max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)));
        const float am = simd_max(max(m0, m1));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        xo[d4_0] = char4(
            int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
        xo[d4_1] = char4(
            int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) x_sc[ulong(g) * a.rows + r] = gsc;
    }
}

// 3e. Wave 14: FUSED Split-K Reduce(O_proj / MLP Down) + Post-Norm + Residual Add + Pre-Norm + I8_G256!
//     Eliminates 104 mg_splitk_reduce_bf16 dispatches + 104 MTLBarriers + buf_upd round-trip (-0.55 ms C=1, -0.52 ms C=8!)
//     Bit-exact with mg_splitk_reduce_bf16 + mg_post_norm_add_pre_norm_i8_g256 (rounds reduced sum to bfloat before post-norm).
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_sk_reduce_post_add_pre_i8_g256(
    device bfloat* res           [[buffer(0)]],
    device const float4* partial [[buffer(1)]],
    device const bfloat* w_post  [[buffer(2)]],
    device const bfloat* w_pre   [[buffer(3)]],
    device char4* x_i8           [[buffer(4)]],
    device float* x_sc           [[buffer(5)]],
    constant MgNormArgs& a       [[buffer(6)]],
    constant uint& sk            [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[8];
    threadgroup float part_h[8];
    if (r >= a.rows) return;
    const uint G = a.D >> 8;
    const uint D4 = a.D >> 2;
    const ulong stride4 = ulong(a.rows) * D4;
    const ulong r_off4  = ulong(r) * D4;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device char4* xo = x_i8 + r_off4;

    float4 uv0[4], uv1[4];
    float ss_u = 0.0f;
    uint cnt = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        float4 s0 = partial[r_off4 + d4_0];
        float4 s1 = partial[r_off4 + d4_1];
        for (uint sp = 1u; sp < sk; ++sp) {
            const ulong so = ulong(sp) * stride4 + r_off4;
            s0 += partial[so + d4_0];
            s1 += partial[so + d4_1];
        }
        const float4 u0 = float4(float(bfloat(s0.x)), float(bfloat(s0.y)), float(bfloat(s0.z)), float(bfloat(s0.w)));
        const float4 u1 = float4(float(bfloat(s1.x)), float(bfloat(s1.y)), float(bfloat(s1.z)), float(bfloat(s1.w)));
        uv0[cnt] = u0; uv1[cnt] = u1; ++cnt;
        ss_u += dot(u0, u0) + dot(u1, u1);
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_u = (part_u[0] + part_u[1] + part_u[2] + part_u[3]) + (part_u[4] + part_u[5] + part_u[6] + part_u[7]);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float4 hv0[4], hv1[4];
    float ss_h = 0.0f;
    uint idx = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 u0 = uv0[idx], u1 = uv1[idx];
        const float4 wp0 = mg_load_bf16x4(w_post + (d4_0 << 2));
        const float4 wp1 = mg_load_bf16x4(w_post + (d4_1 << 2));
        const float4 n0 = float4(
            float(bfloat(u0.x * rstd_u * (1.0f + wp0.x))), float(bfloat(u0.y * rstd_u * (1.0f + wp0.y))),
            float(bfloat(u0.z * rstd_u * (1.0f + wp0.z))), float(bfloat(u0.w * rstd_u * (1.0f + wp0.w))));
        const float4 n1 = float4(
            float(bfloat(u1.x * rstd_u * (1.0f + wp1.x))), float(bfloat(u1.y * rstd_u * (1.0f + wp1.y))),
            float(bfloat(u1.z * rstd_u * (1.0f + wp1.z))), float(bfloat(u1.w * rstd_u * (1.0f + wp1.w))));
        const float4 r0 = float4(float2(as_type<bfloat2>(rr[d4_0].x)), float2(as_type<bfloat2>(rr[d4_0].y)));
        const float4 r1 = float4(float2(as_type<bfloat2>(rr[d4_1].x)), float2(as_type<bfloat2>(rr[d4_1].y)));
        const uint2 hp0 = mg_pack_bf16x4(r0 + n0);
        const uint2 hp1 = mg_pack_bf16x4(r1 + n1);
        rr[d4_0] = hp0; rr[d4_1] = hp1;
        const float4 hb0 = float4(float2(as_type<bfloat2>(hp0.x)), float2(as_type<bfloat2>(hp0.y)));
        const float4 hb1 = float4(float2(as_type<bfloat2>(hp1.x)), float2(as_type<bfloat2>(hp1.y)));
        hv0[idx] = hb0; hv1[idx] = hb1; ++idx;
        ss_h += dot(hb0, hb0) + dot(hb1, hb1);
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_h = (part_h[0] + part_h[1] + part_h[2] + part_h[3]) + (part_h[4] + part_h[5] + part_h[6] + part_h[7]);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    idx = 0u;
    for (uint g = sg; g < G; g += 8u) {
        const uint d4_0 = (g << 6) + lane;
        const uint d4_1 = d4_0 + 32u;
        const float4 w0 = mg_load_bf16x4(w_pre + (d4_0 << 2));
        const float4 w1 = mg_load_bf16x4(w_pre + (d4_1 << 2));
        const float4 y0 = hv0[idx] * rstd_h * (a.pre_is_gemma ? (1.0f + w0) : w0);
        const float4 y1 = hv1[idx] * rstd_h * (a.pre_is_gemma ? (1.0f + w1) : w1);
        ++idx;
        const float m0 = max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w)));
        const float m1 = max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)));
        const float am = simd_max(max(m0, m1));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        xo[d4_0] = char4(
            int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
        xo[d4_1] = char4(
            int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) x_sc[ulong(g) * a.rows + r] = gsc;
    }
}

// 3c. Quantize a single FP32 row [1, D] -> char4 y_i8[1, D/4] + float y_sc[D/256] (for M=1 W4A8_G256 parity!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_quant_i8_g256_row(
    device const float4* x [[buffer(0)]],
    device char4* y_i8     [[buffer(1)]],
    device float* y_sc     [[buffer(2)]],
    constant uint& D       [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg * 8u + sg;
    const uint G = D >> 8;
    if (g >= G) return;
    const uint d4_0 = (g << 6) + lane;
    const uint d4_1 = d4_0 + 32u;
    const float4 y0 = x[d4_0];
    const float4 y1 = x[d4_1];
    const float m0 = max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w)));
    const float m1 = max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)));
    const float am = simd_max(max(m0, m1));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    y_i8[d4_0] = char4(
        int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
    y_i8[d4_1] = char4(
        int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[g] = gsc;
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_quant_i8_g128_row(
    device const float4* x [[buffer(0)]],
    device char4* y_i8     [[buffer(1)]],
    device float* y_sc     [[buffer(2)]],
    constant uint& D       [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg * 8u + sg;
    const uint G = D >> 7;
    if (g >= G) return;
    const uint d4 = (g << 5) + lane;
    const float4 y0 = x[d4];
    const float am = simd_max(max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    y_i8[d4] = char4(
        int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[g] = gsc;
}

// 3f. Wave 14: Quantize BF16 [rows, D] -> I8_G256 (for W4A8_G256 64x64 sg8 Turbo Prefill!)
//     Grid: ((D/256 + 7)/8, rows, 1), TG: (256, 1, 1) -> 1 simdgroup = 256 elements = 1 G256 group!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_quant_bf16_i8_g256(
    device const bfloat* x [[buffer(0)]],
    device char4* y_i8     [[buffer(1)]],
    device float* y_sc     [[buffer(2)]],
    constant uint2& dr     [[buffer(3)]], // x=D, y=rows
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint r = tg.y;
    const uint G = dr.x >> 8;
    if (g >= G || r >= dr.y) return;
    const ulong base4 = ulong(r) * (dr.x >> 2) + (ulong(g) << 6) + lane;
    const float4 y0 = mg_load_bf16x4(x + (base4 << 2));
    const float4 y1 = mg_load_bf16x4(x + ((base4 + 32u) << 2));
    const float am = simd_max(max(max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w))),
                                  max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    y_i8[base4] = char4(int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
                        int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
    y_i8[base4 + 32u] = char4(int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
                              int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[ulong(g) * dr.y + r] = gsc;
}

// 3g. Wave 14: Fused SwiGLU(bfloat gate, bfloat up) -> I8_G256 (for W4A8_G256 Turbo Prefill!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_swiglu_bf16_i8_g256(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device char4* y_i8        [[buffer(2)]],
    device float* y_sc        [[buffer(3)]],
    constant uint2& dr        [[buffer(4)]], // x=D (19968), y=rows
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint r = tg.y;
    const uint G = dr.x >> 8;
    if (g >= G || r >= dr.y) return;
    const ulong base4 = ulong(r) * (dr.x >> 2) + (ulong(g) << 6) + lane;
    const float4 g0 = mg_load_bf16x4(gate + (base4 << 2));
    const float4 u0 = mg_load_bf16x4(up   + (base4 << 2));
    const float4 g1 = mg_load_bf16x4(gate + ((base4 + 32u) << 2));
    const float4 u1 = mg_load_bf16x4(up   + ((base4 + 32u) << 2));
    const float4 y0 = float4(mg_silu(g0.x)*u0.x, mg_silu(g0.y)*u0.y, mg_silu(g0.z)*u0.z, mg_silu(g0.w)*u0.w);
    const float4 y1 = float4(mg_silu(g1.x)*u1.x, mg_silu(g1.y)*u1.y, mg_silu(g1.z)*u1.z, mg_silu(g1.w)*u1.w);
    const float am = simd_max(max(max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w))),
                                  max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w)))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    y_i8[base4] = char4(int8_t(rint(clamp(y0.x * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y0.y * inv, -127.0f, 127.0f))),
                        int8_t(rint(clamp(y0.z * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y0.w * inv, -127.0f, 127.0f))));
    y_i8[base4 + 32u] = char4(int8_t(rint(clamp(y1.x * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y1.y * inv, -127.0f, 127.0f))),
                              int8_t(rint(clamp(y1.z * inv, -127.0f, 127.0f))), int8_t(rint(clamp(y1.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[ulong(g) * dr.y + r] = gsc;
}

// =============================================================================
// Wave 15 (MGQ4v4): Block-512 RHT + Per-Row Int8 Quantization Suite (209 TFLOPS NAX!)
//   16 simdgroups (512 threads) per row -> for D=6656 (13 blocks) each sg < 13 holds EXACTLY 1 block (16 floats/lane)!
//   For D=19968 (39 blocks) each sg holds at most 3 blocks (48 floats/lane), 100% single-pass in registers!
// =============================================================================

[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_rms_norm_gemma_i8_h512(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device char4* y_i8     [[buffer(2)]],
    device float* y_sc     [[buffer(3)]], // [rows]
    constant MgNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_ss[16];
    threadgroup float part_am[16];
    if (r >= a.rows) return;
    const uint nblk = a.D >> 9; // 13 for D=6656
    device const bfloat* xr = x + ulong(r) * a.D;
    device char4* yr = y_i8 + ulong(r) * (a.D >> 2);

    float v[16];
    float ss = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 x4 = mg_load_bf16x4(xr + base + (k << 2));
            v[k*4u+0u] = x4.x; v[k*4u+1u] = x4.y; v[k*4u+2u] = x4.z; v[k*4u+3u] = x4.w;
            ss += dot(x4, x4);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) part_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < nblk) ? part_ss[lane] : 0.0f;
    tot = simd_sum(tot);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    float am = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 w4 = mg_load_bf16x4(w + base + (k << 2));
            const float4 wf = a.pre_is_gemma ? (1.0f + w4) : w4;
            v[k*4u+0u] *= rstd * wf.x;
            v[k*4u+1u] *= rstd * wf.y;
            v[k*4u+2u] *= rstd * wf.z;
            v[k*4u+3u] *= rstd * wf.w;
        }
        mg_rht512_reg(v, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    }
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    if (sg < nblk) {
        mg_store_i8x16(yr + ((sg << 7) + (lane << 2)), v, inv);
    }
}

[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_rms_norm_bf16_i8_h512(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device uint2* y_bf16   [[buffer(2)]],
    device char4* y_i8     [[buffer(3)]],
    device float* y_sc     [[buffer(4)]], // [rows]
    constant MgNormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_ss[16];
    threadgroup float part_am[16];
    if (r >= a.rows) return;
    const uint nblk = a.D >> 9;
    const uint D4 = a.D >> 2;
    device const bfloat* xr = x + ulong(r) * a.D;
    device uint2* yb = y_bf16 + ulong(r) * D4;
    device char4* yr = y_i8 + ulong(r) * D4;

    float v[16];
    float ss = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 x4 = mg_load_bf16x4(xr + base + (k << 2));
            v[k*4u+0u] = x4.x; v[k*4u+1u] = x4.y; v[k*4u+2u] = x4.z; v[k*4u+3u] = x4.w;
            ss += dot(x4, x4);
        }
    }
    ss = simd_sum(ss);
    if (lane == 0u) part_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < nblk) ? part_ss[lane] : 0.0f;
    tot = simd_sum(tot);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);

    float am = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 w4 = mg_load_bf16x4(w + base + (k << 2));
            const float4 wf = a.pre_is_gemma ? (1.0f + w4) : w4;
            const float4 y4 = float4(v[k*4u+0u], v[k*4u+1u], v[k*4u+2u], v[k*4u+3u]) * rstd * wf;
            yb[base4 + k] = mg_pack_bf16x4(y4);
            v[k*4u+0u] = y4.x; v[k*4u+1u] = y4.y; v[k*4u+2u] = y4.z; v[k*4u+3u] = y4.w;
        }
        mg_rht512_reg(v, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    }
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    if (sg < nblk) {
        mg_store_i8x16(yr + ((sg << 7) + (lane << 2)), v, inv);
    }
}

[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_post_norm_add_pre_norm_i8_h512(
    device bfloat* res          [[buffer(0)]],
    device const bfloat* upd    [[buffer(1)]],
    device const bfloat* w_post [[buffer(2)]],
    device const bfloat* w_pre  [[buffer(3)]],
    device char4* x_i8          [[buffer(4)]],
    device float* x_sc          [[buffer(5)]], // [rows]
    constant MgNormArgs& a      [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[16];
    threadgroup float part_h[16];
    threadgroup float part_am[16];
    if (r >= a.rows) return;
    const uint nblk = a.D >> 9;
    const uint D4 = a.D >> 2;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device const bfloat* ur = upd + ulong(r) * a.D;
    device char4* xo = x_i8 + ulong(r) * D4;

    float uv[16];
    float ss_u = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 u4 = mg_load_bf16x4(ur + base + (k << 2));
            uv[k*4u+0u] = u4.x; uv[k*4u+1u] = u4.y; uv[k*4u+2u] = u4.z; uv[k*4u+3u] = u4.w;
            ss_u += dot(u4, u4);
        }
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_u = (lane < nblk) ? part_u[lane] : 0.0f;
    tot_u = simd_sum(tot_u);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float hv[16];
    float ss_h = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 wp = mg_load_bf16x4(w_post + base + (k << 2));
            const float4 u4 = float4(uv[k*4u+0u], uv[k*4u+1u], uv[k*4u+2u], uv[k*4u+3u]);
            const float4 n4 = float4(
                float(bfloat(u4.x * rstd_u * (1.0f + wp.x))), float(bfloat(u4.y * rstd_u * (1.0f + wp.y))),
                float(bfloat(u4.z * rstd_u * (1.0f + wp.z))), float(bfloat(u4.w * rstd_u * (1.0f + wp.w))));
            const uint2 ru = rr[base4 + k];
            const float4 r4 = float4(float2(as_type<bfloat2>(ru.x)), float2(as_type<bfloat2>(ru.y)));
            const uint2 hp = mg_pack_bf16x4(r4 + n4);
            rr[base4 + k] = hp;
            const float4 hb = float4(float2(as_type<bfloat2>(hp.x)), float2(as_type<bfloat2>(hp.y)));
            hv[k*4u+0u] = hb.x; hv[k*4u+1u] = hb.y; hv[k*4u+2u] = hb.z; hv[k*4u+3u] = hb.w;
            ss_h += dot(hb, hb);
        }
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_h = (lane < nblk) ? part_h[lane] : 0.0f;
    tot_h = simd_sum(tot_h);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    float am = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 w4 = mg_load_bf16x4(w_pre + base + (k << 2));
            const float4 wf = a.pre_is_gemma ? (1.0f + w4) : w4;
            hv[k*4u+0u] *= rstd_h * wf.x;
            hv[k*4u+1u] *= rstd_h * wf.y;
            hv[k*4u+2u] *= rstd_h * wf.z;
            hv[k*4u+3u] *= rstd_h * wf.w;
        }
        mg_rht512_reg(hv, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(hv[j]));
    }
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) x_sc[r] = gsc;
    if (sg < nblk) {
        mg_store_i8x16(xo + ((sg << 7) + (lane << 2)), hv, inv);
    }
}

// Wave 23A: Fused post-norm + add + DFlash-2 tap write + pre-norm + RHT-512 I8 (eliminates 5 df_tap dispatches + 5 barriers + 272 MB DRAM!)
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_post_norm_add_pre_norm_i8_h512_tap(
    device bfloat* res          [[buffer(0)]],
    device const bfloat* upd    [[buffer(1)]],
    device const bfloat* w_post [[buffer(2)]],
    device const bfloat* w_pre  [[buffer(3)]],
    device char4* x_i8          [[buffer(4)]],
    device float* x_sc          [[buffer(5)]],
    constant MgNormArgs& a      [[buffer(6)]],
    device uint2* taps4         [[buffer(7)]],
    constant uint& tap_idx      [[buffer(8)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[16];
    threadgroup float part_h[16];
    threadgroup float part_am[16];
    if (r >= a.rows) return;
    const uint nblk = a.D >> 9;
    const uint D4 = a.D >> 2;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device uint2* td = taps4 + (ulong(r) * 5u + tap_idx) * D4;
    device const bfloat* ur = upd + ulong(r) * a.D;
    device char4* xo = x_i8 + ulong(r) * D4;

    float uv[16];
    float ss_u = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 u4 = mg_load_bf16x4(ur + base + (k << 2));
            uv[k*4u+0u] = u4.x; uv[k*4u+1u] = u4.y; uv[k*4u+2u] = u4.z; uv[k*4u+3u] = u4.w;
            ss_u += dot(u4, u4);
        }
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_u = (lane < nblk) ? part_u[lane] : 0.0f;
    tot_u = simd_sum(tot_u);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float hv[16];
    float ss_h = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 wp = mg_load_bf16x4(w_post + base + (k << 2));
            const float4 u4 = float4(uv[k*4u+0u], uv[k*4u+1u], uv[k*4u+2u], uv[k*4u+3u]);
            const float4 n4 = float4(
                float(bfloat(u4.x * rstd_u * (1.0f + wp.x))), float(bfloat(u4.y * rstd_u * (1.0f + wp.y))),
                float(bfloat(u4.z * rstd_u * (1.0f + wp.z))), float(bfloat(u4.w * rstd_u * (1.0f + wp.w))));
            const uint2 ru = rr[base4 + k];
            const float4 r4 = float4(float2(as_type<bfloat2>(ru.x)), float2(as_type<bfloat2>(ru.y)));
            const uint2 hp = mg_pack_bf16x4(r4 + n4);
            rr[base4 + k] = hp;
            td[base4 + k] = hp;
            const float4 hb = float4(float2(as_type<bfloat2>(hp.x)), float2(as_type<bfloat2>(hp.y)));
            hv[k*4u+0u] = hb.x; hv[k*4u+1u] = hb.y; hv[k*4u+2u] = hb.z; hv[k*4u+3u] = hb.w;
            ss_h += dot(hb, hb);
        }
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_h = (lane < nblk) ? part_h[lane] : 0.0f;
    tot_h = simd_sum(tot_h);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    float am = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 w4 = mg_load_bf16x4(w_pre + base + (k << 2));
            const float4 wf = a.pre_is_gemma ? (1.0f + w4) : w4;
            hv[k*4u+0u] *= rstd_h * wf.x;
            hv[k*4u+1u] *= rstd_h * wf.y;
            hv[k*4u+2u] *= rstd_h * wf.z;
            hv[k*4u+3u] *= rstd_h * wf.w;
        }
        mg_rht512_reg(hv, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(hv[j]));
    }
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) x_sc[r] = gsc;
    if (sg < nblk) {
        mg_store_i8x16(xo + ((sg << 7) + (lane << 2)), hv, inv);
    }
}

[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_sk_reduce_post_add_pre_i8_h512(
    device bfloat* res           [[buffer(0)]],
    device const float4* partial [[buffer(1)]],
    device const bfloat* w_post  [[buffer(2)]],
    device const bfloat* w_pre   [[buffer(3)]],
    device char4* x_i8           [[buffer(4)]],
    device float* x_sc           [[buffer(5)]],
    constant MgNormArgs& a       [[buffer(6)]],
    constant uint& sk            [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[16];
    threadgroup float part_h[16];
    threadgroup float part_am[16];
    if (r >= a.rows) return;
    const uint nblk = a.D >> 9;
    const uint D4 = a.D >> 2;
    const ulong stride4 = ulong(a.rows) * D4;
    const ulong r_off4 = ulong(r) * D4;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device char4* xo = x_i8 + r_off4;

    float uv[16];
    float ss_u = 0.0f;
    if (sg < nblk) {
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            float4 s4 = partial[r_off4 + base4 + k];
            for (uint sp = 1u; sp < sk; ++sp) {
                s4 += partial[ulong(sp) * stride4 + r_off4 + base4 + k];
            }
            const float4 u4 = float4(float(bfloat(s4.x)), float(bfloat(s4.y)), float(bfloat(s4.z)), float(bfloat(s4.w)));
            uv[k*4u+0u] = u4.x; uv[k*4u+1u] = u4.y; uv[k*4u+2u] = u4.z; uv[k*4u+3u] = u4.w;
            ss_u += dot(u4, u4);
        }
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_u = (lane < nblk) ? part_u[lane] : 0.0f;
    tot_u = simd_sum(tot_u);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float hv[16];
    float ss_h = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 wp = mg_load_bf16x4(w_post + base + (k << 2));
            const float4 u4 = float4(uv[k*4u+0u], uv[k*4u+1u], uv[k*4u+2u], uv[k*4u+3u]);
            const float4 n4 = float4(
                float(bfloat(u4.x * rstd_u * (1.0f + wp.x))), float(bfloat(u4.y * rstd_u * (1.0f + wp.y))),
                float(bfloat(u4.z * rstd_u * (1.0f + wp.z))), float(bfloat(u4.w * rstd_u * (1.0f + wp.w))));
            const uint2 ru = rr[base4 + k];
            const float4 r4 = float4(float2(as_type<bfloat2>(ru.x)), float2(as_type<bfloat2>(ru.y)));
            const uint2 hp = mg_pack_bf16x4(r4 + n4);
            rr[base4 + k] = hp;
            const float4 hb = float4(float2(as_type<bfloat2>(hp.x)), float2(as_type<bfloat2>(hp.y)));
            hv[k*4u+0u] = hb.x; hv[k*4u+1u] = hb.y; hv[k*4u+2u] = hb.z; hv[k*4u+3u] = hb.w;
            ss_h += dot(hb, hb);
        }
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_h = (lane < nblk) ? part_h[lane] : 0.0f;
    tot_h = simd_sum(tot_h);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    float am = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 w4 = mg_load_bf16x4(w_pre + base + (k << 2));
            const float4 wf = a.pre_is_gemma ? (1.0f + w4) : w4;
            hv[k*4u+0u] *= rstd_h * wf.x;
            hv[k*4u+1u] *= rstd_h * wf.y;
            hv[k*4u+2u] *= rstd_h * wf.z;
            hv[k*4u+3u] *= rstd_h * wf.w;
        }
        mg_rht512_reg(hv, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(hv[j]));
    }
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) x_sc[r] = gsc;
    if (sg < nblk) {
        mg_store_i8x16(xo + ((sg << 7) + (lane << 2)), hv, inv);
    }
}

// Wave 23A: Fused Split-K reduce + post-norm + add + DFlash-2 tap write + pre-norm + RHT-512 I8!
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_sk_reduce_post_add_pre_i8_h512_tap(
    device bfloat* res           [[buffer(0)]],
    device const float4* partial [[buffer(1)]],
    device const bfloat* w_post  [[buffer(2)]],
    device const bfloat* w_pre   [[buffer(3)]],
    device char4* x_i8           [[buffer(4)]],
    device float* x_sc           [[buffer(5)]],
    constant MgNormArgs& a       [[buffer(6)]],
    constant uint& sk            [[buffer(7)]],
    device uint2* taps4          [[buffer(8)]],
    constant uint& tap_idx       [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_u[16];
    threadgroup float part_h[16];
    threadgroup float part_am[16];
    if (r >= a.rows) return;
    const uint nblk = a.D >> 9;
    const uint D4 = a.D >> 2;
    const ulong stride4 = ulong(a.rows) * D4;
    const ulong r_off4 = ulong(r) * D4;
    device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);
    device uint2* td = taps4 + (ulong(r) * 5u + tap_idx) * D4;
    device char4* xo = x_i8 + r_off4;

    float uv[16];
    float ss_u = 0.0f;
    if (sg < nblk) {
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            float4 s4 = partial[r_off4 + base4 + k];
            for (uint sp = 1u; sp < sk; ++sp) {
                s4 += partial[ulong(sp) * stride4 + r_off4 + base4 + k];
            }
            const float4 u4 = float4(float(bfloat(s4.x)), float(bfloat(s4.y)), float(bfloat(s4.z)), float(bfloat(s4.w)));
            uv[k*4u+0u] = u4.x; uv[k*4u+1u] = u4.y; uv[k*4u+2u] = u4.z; uv[k*4u+3u] = u4.w;
            ss_u += dot(u4, u4);
        }
    }
    ss_u = simd_sum(ss_u);
    if (lane == 0u) part_u[sg] = ss_u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_u = (lane < nblk) ? part_u[lane] : 0.0f;
    tot_u = simd_sum(tot_u);
    const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

    float hv[16];
    float ss_h = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        const uint base4 = (sg << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 wp = mg_load_bf16x4(w_post + base + (k << 2));
            const float4 u4 = float4(uv[k*4u+0u], uv[k*4u+1u], uv[k*4u+2u], uv[k*4u+3u]);
            const float4 n4 = float4(
                float(bfloat(u4.x * rstd_u * (1.0f + wp.x))), float(bfloat(u4.y * rstd_u * (1.0f + wp.y))),
                float(bfloat(u4.z * rstd_u * (1.0f + wp.z))), float(bfloat(u4.w * rstd_u * (1.0f + wp.w))));
            const uint2 ru = rr[base4 + k];
            const float4 r4 = float4(float2(as_type<bfloat2>(ru.x)), float2(as_type<bfloat2>(ru.y)));
            const uint2 hp = mg_pack_bf16x4(r4 + n4);
            rr[base4 + k] = hp;
            td[base4 + k] = hp;
            const float4 hb = float4(float2(as_type<bfloat2>(hp.x)), float2(as_type<bfloat2>(hp.y)));
            hv[k*4u+0u] = hb.x; hv[k*4u+1u] = hb.y; hv[k*4u+2u] = hb.z; hv[k*4u+3u] = hb.w;
            ss_h += dot(hb, hb);
        }
    }
    ss_h = simd_sum(ss_h);
    if (lane == 0u) part_h[sg] = ss_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_h = (lane < nblk) ? part_h[lane] : 0.0f;
    tot_h = simd_sum(tot_h);
    const float rstd_h = rsqrt(tot_h / float(a.D) + a.eps);

    float am = 0.0f;
    if (sg < nblk) {
        const uint base = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 w4 = mg_load_bf16x4(w_pre + base + (k << 2));
            const float4 wf = a.pre_is_gemma ? (1.0f + w4) : w4;
            hv[k*4u+0u] *= rstd_h * wf.x;
            hv[k*4u+1u] *= rstd_h * wf.y;
            hv[k*4u+2u] *= rstd_h * wf.z;
            hv[k*4u+3u] *= rstd_h * wf.w;
        }
        mg_rht512_reg(hv, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(hv[j]));
    }
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) x_sc[r] = gsc;
    if (sg < nblk) {
        mg_store_i8x16(xo + ((sg << 7) + (lane << 2)), hv, inv);
    }
}

// Quantize a single FP32 row [1, D] -> RHT-512 + per-row I8 (Grid: (1,1,1), TG: (512,1,1))
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_quant_i8_h512_row(
    device const float4* x [[buffer(0)]],
    device char4* y_i8     [[buffer(1)]],
    device float* y_sc     [[buffer(2)]],
    constant uint& D       [[buffer(3)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[16];
    const uint nblk = D >> 9;
    if (nblk <= 48u) {
        float lv[3][16];
        float am = 0.0f;
        uint ci = 0u;
        for (uint b = sg; b < nblk; b += 16u) {
            const uint base4 = (b << 7) + (lane << 2);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const float4 x4 = x[base4 + k];
                lv[ci][k*4u+0u] = x4.x; lv[ci][k*4u+1u] = x4.y; lv[ci][k*4u+2u] = x4.z; lv[ci][k*4u+3u] = x4.w;
            }
            mg_rht512_reg(lv[ci], lane);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(lv[ci][j]));
            ++ci;
        }
        am = simd_max(am);
        if (lane == 0u) part[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = (lane < 16u) ? part[lane] : 0.0f;
        rmax = simd_max(rmax);
        const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
        const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
        if (sg == 0u && lane == 0u) y_sc[0] = gsc;
        ci = 0u;
        for (uint b = sg; b < nblk; b += 16u) {
            mg_store_i8x16(y_i8 + ((b << 7) + (lane << 2)), lv[ci], inv);
            ++ci;
        }
    } else {
        float am = 0.0f;
        for (uint b = sg; b < nblk; b += 16u) {
            float v[16];
            const uint base4 = (b << 7) + (lane << 2);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const float4 x4 = x[base4 + k];
                v[k*4u+0u] = x4.x; v[k*4u+1u] = x4.y; v[k*4u+2u] = x4.z; v[k*4u+3u] = x4.w;
            }
            mg_rht512_reg(v, lane);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
        }
        am = simd_max(am);
        if (lane == 0u) part[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = (lane < 16u) ? part[lane] : 0.0f;
        rmax = simd_max(rmax);
        const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
        const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
        if (sg == 0u && lane == 0u) y_sc[0] = gsc;
        for (uint b = sg; b < nblk; b += 16u) {
            float v[16];
            const uint base4 = (b << 7) + (lane << 2);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const float4 x4 = x[base4 + k];
                v[k*4u+0u] = x4.x; v[k*4u+1u] = x4.y; v[k*4u+2u] = x4.z; v[k*4u+3u] = x4.w;
            }
            mg_rht512_reg(v, lane);
            mg_store_i8x16(y_i8 + base4, v, inv);
        }
    }
}

// Quantize BF16 [rows, D] -> RHT-512 + per-row I8 (Grid: (rows, 1, 1), TG: (min(nblk,16)*32, 1, 1))
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_quant_bf16_i8_h512(
    device const bfloat* x [[buffer(0)]],
    device char4* y_i8     [[buffer(1)]],
    device float* y_sc     [[buffer(2)]],
    constant uint2& dr     [[buffer(3)]], // x=D, y=rows
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[16];
    if (r >= dr.y) return;
    const uint nblk = dr.x >> 9;
    const uint nsg = min(nblk, 16u);
    device const bfloat* xr = x + ulong(r) * dr.x;
    device char4* yr = y_i8 + ulong(r) * (dr.x >> 2);

    if (nblk <= 48u) {
        float lv[3][16];
        float am = 0.0f;
        uint ci = 0u;
        for (uint b = sg; b < nblk; b += nsg) {
            const uint base = (b << 9) + (lane << 4);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const float4 x4 = mg_load_bf16x4(xr + base + (k << 2));
                lv[ci][k*4u+0u] = x4.x; lv[ci][k*4u+1u] = x4.y; lv[ci][k*4u+2u] = x4.z; lv[ci][k*4u+3u] = x4.w;
            }
            mg_rht512_reg(lv[ci], lane);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(lv[ci][j]));
            ++ci;
        }
        am = simd_max(am);
        if (lane == 0u) part[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = (lane < nsg) ? part[lane] : 0.0f;
        rmax = simd_max(rmax);
        const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
        const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
        if (sg == 0u && lane == 0u) y_sc[r] = gsc;
        ci = 0u;
        for (uint b = sg; b < nblk; b += nsg) {
            mg_store_i8x16(yr + ((b << 7) + (lane << 2)), lv[ci], inv);
            ++ci;
        }
    } else {
        float am = 0.0f;
        for (uint b = sg; b < nblk; b += nsg) {
            float v[16];
            const uint base = (b << 9) + (lane << 4);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const float4 x4 = mg_load_bf16x4(xr + base + (k << 2));
                v[k*4u+0u] = x4.x; v[k*4u+1u] = x4.y; v[k*4u+2u] = x4.z; v[k*4u+3u] = x4.w;
            }
            mg_rht512_reg(v, lane);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
        }
        am = simd_max(am);
        if (lane == 0u) part[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rmax = (lane < nsg) ? part[lane] : 0.0f;
        rmax = simd_max(rmax);
        const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
        const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
        if (sg == 0u && lane == 0u) y_sc[r] = gsc;
        for (uint b = sg; b < nblk; b += nsg) {
            float v[16];
            const uint base = (b << 9) + (lane << 4);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 4u; ++k) {
                const float4 x4 = mg_load_bf16x4(xr + base + (k << 2));
                v[k*4u+0u] = x4.x; v[k*4u+1u] = x4.y; v[k*4u+2u] = x4.z; v[k*4u+3u] = x4.w;
            }
            mg_rht512_reg(v, lane);
            mg_store_i8x16(yr + ((b << 7) + (lane << 2)), v, inv);
        }
    }
}

// Fused SwiGLU(bfloat gate, bfloat up) -> RHT-512 + per-row I8 (Grid: (rows, 1, 1), TG: (512, 1, 1))
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_swiglu_bf16_i8_h512(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device char4* y_i8        [[buffer(2)]],
    device float* y_sc        [[buffer(3)]],
    constant uint2& dr        [[buffer(4)]], // x=D (19968 = 39*512), y=rows
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[16];
    if (r >= dr.y) return;
    const uint nblk = dr.x >> 9;
    device const bfloat* gr = gate + ulong(r) * dr.x;
    device const bfloat* ur = up   + ulong(r) * dr.x;
    device char4* yr = y_i8 + ulong(r) * (dr.x >> 2);

    float lv[3][16];
    float am = 0.0f;
    uint ci = 0u;
    for (uint b = sg; b < nblk; b += 16u) {
        const uint base = (b << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 g4 = mg_load_bf16x4(gr + base + (k << 2));
            const float4 u4 = mg_load_bf16x4(ur + base + (k << 2));
            lv[ci][k*4u+0u] = mg_silu(g4.x) * u4.x;
            lv[ci][k*4u+1u] = mg_silu(g4.y) * u4.y;
            lv[ci][k*4u+2u] = mg_silu(g4.z) * u4.z;
            lv[ci][k*4u+3u] = mg_silu(g4.w) * u4.w;
        }
        mg_rht512_reg(lv[ci], lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(lv[ci][j]));
        ++ci;
    }
    am = simd_max(am);
    if (lane == 0u) part[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < 16u) ? part[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    ci = 0u;
    for (uint b = sg; b < nblk; b += 16u) {
        mg_store_i8x16(yr + ((b << 7) + (lane << 2)), lv[ci], inv);
        ++ci;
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
    device const MgTreeOut* tree_buf [[buffer(6)]],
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
    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint rope_pos = (a.is_tree & 1u) ? (a.start_pos + (tree_gpu ? tree_buf->depth[r] : a.tree_depth[r])) : kv_pos;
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
    device const MgTreeOut* tree_buf [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    threadgroup float part_k[2];
    threadgroup float part_v[2];
    const uint h = tg.x;
    const uint r = tg.y;
    if (r >= a.rows || h >= (MG_HEADS + MG_KV_HEADS)) return;

    const uint half_d = MG_HEAD_DIM >> 1; // 64
    const uint kv_pos   = a.start_pos + r;
    const bool tree_gpu = ((a.is_tree & 2u) != 0u);
    const uint rope_pos = (a.is_tree & 1u) ? (a.start_pos + (tree_gpu ? tree_buf->depth[r] : a.tree_depth[r])) : kv_pos;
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
        if (lane == 0u) { part_k[sg] = km; part_v[sg] = vm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float k_amax = max(part_k[0], part_k[1]);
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

// 4e. Wave 13 FUSED Split-K Reduce(Q/K/V) + QK-Norm + RoPE + BF16 KV Write!
//     Eliminates 156 mg_splitk_reduce_bf16 dispatches + 52 MTLBarriers!
//     a.is_tree packs: bit 0 = is_tree, bits 8..15 = sk_q, bits 16..23 = sk_kv
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_sk_reduce_qk_rope_kv(
    device const float* part_q [[buffer(0)]],
    device const float* part_k [[buffer(1)]],
    device const float* part_v [[buffer(2)]],
    device bfloat* q_out       [[buffer(3)]],
    device bfloat* k_cache     [[buffer(4)]],
    device bfloat* v_cache     [[buffer(5)]],
    constant MgQkRopeArgs& a   [[buffer(6)]],
    device const MgTreeOut* tree_buf [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    const uint h = tg.x;
    const uint r = tg.y;
    if (r >= a.rows || h >= (MG_HEADS + MG_KV_HEADS)) return;

    const uint half_d = MG_HEAD_DIM >> 1;
    const bool is_tree = ((a.is_tree & 1u) != 0u);
    const uint sk_q  = max(1u, (a.is_tree >> 8) & 0xFFu);
    const uint sk_kv = max(1u, (a.is_tree >> 16) & 0xFFu);
    const uint kv_pos   = a.start_pos + r;
    const uint t_dep    = ((a.is_tree & 2u) != 0u) ? tree_buf->depth[r] : a.tree_depth[r];
    const uint rope_pos = is_tree ? (a.start_pos + t_dep) : kv_pos;
    const bool is_q = (h < MG_HEADS);

    float x0, x1;
    if (is_q) {
        const ulong q_stride = ulong(a.rows) * MG_Q_DIM;
        const ulong base = (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        float s0 = part_q[base + tid];
        float s1 = part_q[base + tid + half_d];
        for (uint sp = 1u; sp < sk_q; ++sp) {
            s0 += part_q[ulong(sp) * q_stride + base + tid];
            s1 += part_q[ulong(sp) * q_stride + base + tid + half_d];
        }
        x0 = float(bfloat(s0));
        x1 = float(bfloat(s1));
    } else {
        const uint kvh = h - MG_HEADS;
        const ulong kv_stride = ulong(a.rows) * MG_KV_DIM;
        const ulong base = (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        float s0 = part_k[base + tid];
        float s1 = part_k[base + tid + half_d];
        for (uint sp = 1u; sp < sk_kv; ++sp) {
            s0 += part_k[ulong(sp) * kv_stride + base + tid];
            s1 += part_k[ulong(sp) * kv_stride + base + tid + half_d];
        }
        x0 = float(bfloat(s0));
        x1 = float(bfloat(s1));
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
        y0 = ry0; y1 = ry1;
    }

    if (is_q) {
        device bfloat* qh = q_out + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        qh[tid] = bfloat(y0);
        qh[tid + half_d] = bfloat(y1);
    } else {
        const uint kvh = h - MG_HEADS;
        const ulong kv_stride = ulong(a.rows) * MG_KV_DIM;
        const ulong base = (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        float sv0 = part_v[base + tid];
        float sv1 = part_v[base + tid + half_d];
        for (uint sp = 1u; sp < sk_kv; ++sp) {
            sv0 += part_v[ulong(sp) * kv_stride + base + tid];
            sv1 += part_v[ulong(sp) * kv_stride + base + tid + half_d];
        }
        const uint cpos = (a.ring_mask != 0u) ? (kv_pos & a.ring_mask) : kv_pos;
        const ulong dst_off = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        k_cache[dst_off + tid] = bfloat(y0);
        k_cache[dst_off + tid + half_d] = bfloat(y1);
        v_cache[dst_off + tid] = bfloat(sv0);
        v_cache[dst_off + tid + half_d] = bfloat(sv1);
    }
}

// 4f. Wave 13 FUSED Split-K Reduce(Q/K/V) + QK-Norm + NoPE + INT8 KV Cache Write!
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_sk_reduce_qk_rope_kv_i8(
    device const float* part_q [[buffer(0)]],
    device const float* part_k [[buffer(1)]],
    device const float* part_v [[buffer(2)]],
    device bfloat* q_out       [[buffer(3)]],
    device int8_t* k_cache     [[buffer(4)]],
    device int8_t* v_cache     [[buffer(5)]],
    device half* k_scale       [[buffer(6)]],
    device half* v_scale       [[buffer(7)]],
    constant MgQkRopeArgs& a   [[buffer(8)]],
    device const MgTreeOut* tree_buf [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    threadgroup float part_k_s[2];
    threadgroup float part_v_s[2];
    const uint h = tg.x;
    const uint r = tg.y;
    if (r >= a.rows || h >= (MG_HEADS + MG_KV_HEADS)) return;

    const uint half_d = MG_HEAD_DIM >> 1;
    const bool is_tree = ((a.is_tree & 1u) != 0u);
    const uint sk_q  = max(1u, (a.is_tree >> 8) & 0xFFu);
    const uint sk_kv = max(1u, (a.is_tree >> 16) & 0xFFu);
    const uint kv_pos   = a.start_pos + r;
    const uint t_dep    = ((a.is_tree & 2u) != 0u) ? tree_buf->depth[r] : a.tree_depth[r];
    const uint rope_pos = is_tree ? (a.start_pos + t_dep) : kv_pos;
    const bool is_q = (h < MG_HEADS);

    float x0, x1;
    if (is_q) {
        const ulong q_stride = ulong(a.rows) * MG_Q_DIM;
        const ulong base = (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        float s0 = part_q[base + tid];
        float s1 = part_q[base + tid + half_d];
        for (uint sp = 1u; sp < sk_q; ++sp) {
            s0 += part_q[ulong(sp) * q_stride + base + tid];
            s1 += part_q[ulong(sp) * q_stride + base + tid + half_d];
        }
        x0 = float(bfloat(s0));
        x1 = float(bfloat(s1));
    } else {
        const uint kvh = h - MG_HEADS;
        const ulong kv_stride = ulong(a.rows) * MG_KV_DIM;
        const ulong base = (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        float s0 = part_k[base + tid];
        float s1 = part_k[base + tid + half_d];
        for (uint sp = 1u; sp < sk_kv; ++sp) {
            s0 += part_k[ulong(sp) * kv_stride + base + tid];
            s1 += part_k[ulong(sp) * kv_stride + base + tid + half_d];
        }
        x0 = float(bfloat(s0));
        x1 = float(bfloat(s1));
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
        y0 = ry0; y1 = ry1;
    }

    if (is_q) {
        device bfloat* qh = q_out + (ulong(r) * MG_HEADS + h) * MG_HEAD_DIM;
        qh[tid] = bfloat(y0);
        qh[tid + half_d] = bfloat(y1);
    } else {
        const uint kvh = h - MG_HEADS;
        const ulong kv_stride = ulong(a.rows) * MG_KV_DIM;
        const ulong base = (ulong(r) * MG_KV_HEADS + kvh) * MG_HEAD_DIM;
        float sv0 = part_v[base + tid];
        float sv1 = part_v[base + tid + half_d];
        for (uint sp = 1u; sp < sk_kv; ++sp) {
            sv0 += part_v[ulong(sp) * kv_stride + base + tid];
            sv1 += part_v[ulong(sp) * kv_stride + base + tid + half_d];
        }
        const float v0 = float(bfloat(sv0));
        const float v1 = float(bfloat(sv1));

        const float km = simd_max(max(fabs(y0), fabs(y1)));
        const float vm = simd_max(max(fabs(v0), fabs(v1)));
        if (lane == 0u) { part_k_s[sg] = km; part_v_s[sg] = vm; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float k_amax = max(part_k_s[0], part_k_s[1]);
        const float v_amax = max(part_v_s[0], part_v_s[1]);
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
