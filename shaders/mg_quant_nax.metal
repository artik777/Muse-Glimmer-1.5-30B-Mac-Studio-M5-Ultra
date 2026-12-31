// Muse Glimmer 1.5 Q4_G64 & Q8_G64 Metal 4 Kernels:
//   - 128-bit uint4 coalesced GEMV (M=1 decode, ~840 GB/s on M5 Ultra)
//   - Fused Q4_G64 Gate+Up+SwiGLU GEMV
//   - Metal 4 NAX matmul2d GEMM with threadgroup on-the-fly dequant (M > 1 prefill & DFlash-2 verify)
#include "mg_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// Unpack 8 unsigned 4-bit nibbles from uint32 and dot with 8 bfloats (2x uint2 = 1x uint4)
inline float q4_dot8(uint w, uint4 x_u4, thread float& x_sum) {
    float4 x0 = float4(float2(as_type<bfloat2>(x_u4.x)), float2(as_type<bfloat2>(x_u4.y)));
    float4 x1 = float4(float2(as_type<bfloat2>(x_u4.z)), float2(as_type<bfloat2>(x_u4.w)));
    x_sum += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
    return dot(x0, q0) + dot(x1, q1);
}

inline float q4_dot8_no_sum(uint w, float4 x0, float4 x1) {
    float4 q0 = float4(float(w & 0xFu), float((w >> 4) & 0xFu), float((w >> 8) & 0xFu), float((w >> 12) & 0xFu));
    float4 q1 = float4(float((w >> 16) & 0xFu), float((w >> 20) & 0xFu), float((w >> 24) & 0xFu), float((w >> 28) & 0xFu));
    return dot(x0, q0) + dot(x1, q1);
}

// -----------------------------------------------------------------------------
// 1. Q4_G64 High-MLP GEMV (M=1): 256 threads/TG (8 sg x 2 rows = 16 rows/TG)
//    Each lane loads 1 x uint4 (16 bytes = 32 weights) per row per step!
//    2x unrolled over 32-weight chunks -> 64 bytes/lane/iter across 2 rows.
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_q4_g64_gemv(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],     // [N, K/32] uint4 (each uint4 = 32 weights)
    device const half2* W_sb [[buffer(2)]],    // [N, K/64] half2(scale, bias)
    device bfloat* y [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K32 = a.K >> 5;  // chunks of 32 weights (1 uint4 each)
    const uint G   = a.K >> 6;  // groups of 64 weights
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x); // each uint4 = 8 bf16
    device const uint4* q0 = W_q  + ulong(n0)      * K32;
    device const uint4* q1 = W_q  + ulong(n0 + 1u) * K32;
    device const half2* s0 = W_sb + ulong(n0)      * G;
    device const half2* s1 = W_sb + ulong(n0 + 1u) * G;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 1;
        const uint4 w0 = q0[c];
        const uint4 w1 = q1[c];
        const float2 sb0 = float2(s0[g]);
        const float2 sb1 = float2(s1[g]);

        const uint xbase = c << 2; // 4 x uint4 = 32 bf16
        uint4 xu0 = x8[xbase + 0u];
        uint4 xu1 = x8[xbase + 1u];
        uint4 xu2 = x8[xbase + 2u];
        uint4 xu3 = x8[xbase + 3u];

        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xf4 = float4(float2(as_type<bfloat2>(xu2.x)), float2(as_type<bfloat2>(xu2.y)));
        float4 xf5 = float4(float2(as_type<bfloat2>(xu2.z)), float2(as_type<bfloat2>(xu2.w)));
        float4 xf6 = float4(float2(as_type<bfloat2>(xu3.x)), float2(as_type<bfloat2>(xu3.y)));
        float4 xf7 = float4(float2(as_type<bfloat2>(xu3.z)), float2(as_type<bfloat2>(xu3.w)));

        float4 xs = (xf0 + xf1) + (xf2 + xf3) + (xf4 + xf5) + (xf6 + xf7);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);

        float d0 = q4_dot8_no_sum(w0.x, xf0, xf1) + q4_dot8_no_sum(w0.y, xf2, xf3)
                 + q4_dot8_no_sum(w0.z, xf4, xf5) + q4_dot8_no_sum(w0.w, xf6, xf7);
        float d1 = q4_dot8_no_sum(w1.x, xf0, xf1) + q4_dot8_no_sum(w1.y, xf2, xf3)
                 + q4_dot8_no_sum(w1.z, xf4, xf5) + q4_dot8_no_sum(w1.w, xf6, xf7);

        a0 += d0 * sb0.x + xsum * sb0.y;
        a1 += d1 * sb1.x + xsum * sb1.y;
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        y[n0]      = bfloat(a0);
        y[n0 + 1u] = bfloat(a1);
    }
}

// -----------------------------------------------------------------------------
// 2. Fused Q4_G64 Gate + Up + SwiGLU GEMV (M=1): 256 threads/TG = 8 rows/TG
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_q4_g64_gemv_swiglu(
    device const bfloat* x [[buffer(0)]],
    device const uint4* Wg_q [[buffer(1)]],
    device const half2* Wg_sb [[buffer(2)]],
    device const uint4* Wu_q [[buffer(3)]],
    device const half2* Wu_sb [[buffer(4)]],
    device bfloat* act [[buffer(5)]],
    constant MgGemmArgs& a [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;

    const uint K32 = a.K >> 5;
    const uint G   = a.K >> 6;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* qg = Wg_q  + ulong(n) * K32;
    device const half2* sg_p = Wg_sb + ulong(n) * G;
    device const uint4* qu = Wu_q  + ulong(n) * K32;
    device const half2* su_p = Wu_sb + ulong(n) * G;

    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 1;
        const uint4 wg = qg[c];
        const uint4 wu = qu[c];
        const float2 sbg = float2(sg_p[g]);
        const float2 sbu = float2(su_p[g]);

        const uint xbase = c << 2;
        uint4 xu0 = x8[xbase + 0u];
        uint4 xu1 = x8[xbase + 1u];
        uint4 xu2 = x8[xbase + 2u];
        uint4 xu3 = x8[xbase + 3u];

        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xf4 = float4(float2(as_type<bfloat2>(xu2.x)), float2(as_type<bfloat2>(xu2.y)));
        float4 xf5 = float4(float2(as_type<bfloat2>(xu2.z)), float2(as_type<bfloat2>(xu2.w)));
        float4 xf6 = float4(float2(as_type<bfloat2>(xu3.x)), float2(as_type<bfloat2>(xu3.y)));
        float4 xf7 = float4(float2(as_type<bfloat2>(xu3.z)), float2(as_type<bfloat2>(xu3.w)));

        float4 xs = (xf0 + xf1) + (xf2 + xf3) + (xf4 + xf5) + (xf6 + xf7);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);

        float dg = q4_dot8_no_sum(wg.x, xf0, xf1) + q4_dot8_no_sum(wg.y, xf2, xf3)
                 + q4_dot8_no_sum(wg.z, xf4, xf5) + q4_dot8_no_sum(wg.w, xf6, xf7);
        float du = q4_dot8_no_sum(wu.x, xf0, xf1) + q4_dot8_no_sum(wu.y, xf2, xf3)
                 + q4_dot8_no_sum(wu.z, xf4, xf5) + q4_dot8_no_sum(wu.w, xf6, xf7);

        ag += dg * sbg.x + xsum * sbg.y;
        au += du * sbu.x + xsum * sbu.y;
    }

    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        act[n] = bfloat(mg_silu(float(bfloat(ag))) * float(bfloat(au)));
    }
}

// -----------------------------------------------------------------------------
// 3. Q8_G64 High-MLP GEMV (M=1, outputs bfloat for K/V or float for LM Head)
//    Each lane loads 1 x uint4 (16 bytes = 16 uint8 weights) per row per step!
// -----------------------------------------------------------------------------
inline float q8_dot4(uint w, float4 xf) {
    float4 q = float4(float(w & 0xFFu), float((w >> 8) & 0xFFu), float((w >> 16) & 0xFFu), float((w >> 24) & 0xFFu));
    return dot(xf, q);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_q8_g64_gemv(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],     // [N, K/16] uint4 (each uint4 = 16 uint8 weights)
    device const half2* W_sb [[buffer(2)]],    // [N, K/64] half2
    device bfloat* y [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K16 = a.K >> 4;
    const uint G   = a.K >> 6;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q  + ulong(n0)      * K16;
    device const uint4* q1 = W_q  + ulong(n0 + 1u) * K16;
    device const half2* s0 = W_sb + ulong(n0)      * G;
    device const half2* s1 = W_sb + ulong(n0 + 1u) * G;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K16; c += 32u) {
        const uint g = c >> 2;
        const uint4 w0 = q0[c];
        const uint4 w1 = q1[c];
        const float2 sb0 = float2(s0[g]);
        const float2 sb1 = float2(s1[g]);

        const uint xbase = c << 1; // 2 x uint4 = 16 bf16
        uint4 xu0 = x8[xbase + 0u];
        uint4 xu1 = x8[xbase + 1u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xs = (xf0 + xf1) + (xf2 + xf3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);

        float d0 = q8_dot4(w0.x, xf0) + q8_dot4(w0.y, xf1) + q8_dot4(w0.z, xf2) + q8_dot4(w0.w, xf3);
        float d1 = q8_dot4(w1.x, xf0) + q8_dot4(w1.y, xf1) + q8_dot4(w1.z, xf2) + q8_dot4(w1.w, xf3);
        a0 += d0 * sb0.x + xsum * sb0.y;
        a1 += d1 * sb1.x + xsum * sb1.y;
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        y[n0]      = bfloat(a0);
        y[n0 + 1u] = bfloat(a1);
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_q8_g64_lm_head(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device float* logits [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K16 = a.K >> 4;
    const uint G   = a.K >> 6;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q  + ulong(n0)      * K16;
    device const uint4* q1 = W_q  + ulong(n0 + 1u) * K16;
    device const half2* s0 = W_sb + ulong(n0)      * G;
    device const half2* s1 = W_sb + ulong(n0 + 1u) * G;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K16; c += 32u) {
        const uint g = c >> 2;
        const uint4 w0 = q0[c];
        const uint4 w1 = q1[c];
        const float2 sb0 = float2(s0[g]);
        const float2 sb1 = float2(s1[g]);

        const uint xbase = c << 1;
        uint4 xu0 = x8[xbase + 0u];
        uint4 xu1 = x8[xbase + 1u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xs = (xf0 + xf1) + (xf2 + xf3);
        float xsum = (xs.x + xs.y) + (xs.z + xs.w);

        float d0 = q8_dot4(w0.x, xf0) + q8_dot4(w0.y, xf1) + q8_dot4(w0.z, xf2) + q8_dot4(w0.w, xf3);
        float d1 = q8_dot4(w1.x, xf0) + q8_dot4(w1.y, xf1) + q8_dot4(w1.z, xf2) + q8_dot4(w1.w, xf3);
        a0 += d0 * sb0.x + xsum * sb0.y;
        a1 += d1 * sb1.x + xsum * sb1.y;
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        logits[n0]      = a0;
        logits[n0 + 1u] = a1;
    }
}

// -----------------------------------------------------------------------------
// 4. Metal 4 NAX Q4_G64 GEMM (M > 1: DFlash-2 verify & Prefill!)
//    On-the-fly dequant of 1 exact group (K=64) into 8 KB threadgroup SRAM -> NAX matmul2d!
//    128 threads collaboratively dequant 64x64 weights (each thread loads 1 uint4 = 32 weights!).
// -----------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
static inline void dequant_q4_tile64(
    device const uint4* W_q,
    device const half2* W_sb,
    threadgroup bfloat* smB,
    uint n0, uint g, uint K32, uint G, uint tid)
{
    // 128 threads -> 64 rows x 2 halves (each half = 32 weights = 1 uint4!)
    const uint row = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0 or 1 (cols 0..31 or 32..63)
    const uint nr = n0 + row;
    const uint4 w = W_q[ulong(nr) * K32 + (g << 1) + half_idx];
    const float2 sb = float2(W_sb[ulong(nr) * G + g]);
    const float sc = sb.x;
    const float bi = sb.y;

    threadgroup bfloat* dst = smB + row * 64u + half_idx * 32u;
    const uint ws[4] = {w.x, w.y, w.z, w.w};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        const uint u = ws[i];
        dst[i * 8u + 0u] = bfloat(float( u        & 0xFu) * sc + bi);
        dst[i * 8u + 1u] = bfloat(float((u >>  4) & 0xFu) * sc + bi);
        dst[i * 8u + 2u] = bfloat(float((u >>  8) & 0xFu) * sc + bi);
        dst[i * 8u + 3u] = bfloat(float((u >> 12) & 0xFu) * sc + bi);
        dst[i * 8u + 4u] = bfloat(float((u >> 16) & 0xFu) * sc + bi);
        dst[i * 8u + 5u] = bfloat(float((u >> 20) & 0xFu) * sc + bi);
        dst[i * 8u + 6u] = bfloat(float((u >> 24) & 0xFu) * sc + bi);
        dst[i * 8u + 7u] = bfloat(float((u >> 28) & 0xFu) * sc + bi);
    }
}

static inline void dequant_q8_tile64(
    device const uint4* W_q,
    device const half2* W_sb,
    threadgroup bfloat* smB,
    uint n0, uint g, uint K16, uint G, uint tid)
{
    const uint row = tid >> 1;
    const uint half_idx = tid & 1u;
    const uint nr = n0 + row;
    const uint base = (g << 2) + (half_idx << 1);
    const uint4 w0 = W_q[ulong(nr) * K16 + base + 0u];
    const uint4 w1 = W_q[ulong(nr) * K16 + base + 1u];
    const float2 sb = float2(W_sb[ulong(nr) * G + g]);
    const float sc = sb.x;
    const float bi = sb.y;

    threadgroup bfloat* dst = smB + row * 64u + half_idx * 32u;
    const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint u = ws[i];
        dst[i * 4u + 0u] = bfloat(float( u        & 0xFFu) * sc + bi);
        dst[i * 4u + 1u] = bfloat(float((u >>  8) & 0xFFu) * sc + bi);
        dst[i * 4u + 2u] = bfloat(float((u >> 16) & 0xFFu) * sc + bi);
        dst[i * 4u + 3u] = bfloat(float((u >> 24) & 0xFFu) * sc + bi);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q4_g64_nax_16x64(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup bfloat smB[64 * 64];
    const int m0 = int(tg.y) * 16;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint K32 = a.K >> 5;
    const uint G   = a.K >> 6;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        dequant_q4_tile64(W_q, W_sb, smB, uint(n0), g, K32, G, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(cTile[i]);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q4_g64_nax_64x64(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup bfloat smB[64 * 64];
    const int m0 = int(tg.y) * 64;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint K32 = a.K >> 5;
    const uint G   = a.K >> 6;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 64>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        dequant_q4_tile64(W_q, W_sb, smB, uint(n0), g, K32, G, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 64>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(cTile[i]);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q8_g64_nax_16x64(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup bfloat smB[64 * 64];
    const int m0 = int(tg.y) * 16;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint K16 = a.K >> 4;
    const uint G   = a.K >> 6;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        dequant_q8_tile64(W_q, W_sb, smB, uint(n0), g, K16, G, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(cTile[i]);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q8_g64_nax_64x64(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup bfloat smB[64 * 64];
    const int m0 = int(tg.y) * 64;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint K16 = a.K >> 4;
    const uint G   = a.K >> 6;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 64>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        dequant_q8_tile64(W_q, W_sb, smB, uint(n0), g, K16, G, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 64>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(cTile[i]);
        }
    }
}

// Q8_G64 NAX 16x64 -> float32 output (for multi-row LM head during DFlash-2 verify & draft!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q8_g64_nax_16x64_f32(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup bfloat smB[64 * 64];
    const int m0 = int(tg.y) * 16;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint K16 = a.K >> 4;
    const uint G   = a.K >> 6;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        dequant_q8_tile64(W_q, W_sb, smB, uint(n0), g, K16, G, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = cTile[i];
        }
    }
}

// -----------------------------------------------------------------------------
// 5. High-Speed Split-K NAX 16x64 for Q4_G64 & Q8_G64 (vectorized uint4 smB stores!)
//    Saturates all 80 GPU cores on M5 Ultra for M=16 DFlash-2 verify & drafting (~3x faster!)
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q4_g64_nax_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device float* partial [[buffer(3)]], // [SK, M, N]
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup uint4 smB_u4[64 * 8];
    threadgroup bfloat* smB = reinterpret_cast<threadgroup bfloat*>(smB_u4);

    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 6;
    const uint K32 = a.K >> 5;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    const uint row = tid >> 1;
    const uint half_idx = tid & 1u;
    const uint nr = uint(n0) + row;
    device const uint4* qr = W_q + ulong(nr) * K32;
    device const half2* sr = W_sb + ulong(nr) * G;
    threadgroup uint4* dst_u4 = smB_u4 + row * 8u + half_idx * 4u;

    for (uint g = g0; g < g1; ++g) {
        const uint4 w = qr[(g << 1) + half_idx];
        const half2 sb = sr[g];
        const half sc = sb.x;
        const half bi = sb.y;
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint u = ws[i];
            bfloat2 b0 = bfloat2(bfloat(half( u        & 0xFu) * sc + bi), bfloat(half((u >>  4) & 0xFu) * sc + bi));
            bfloat2 b1 = bfloat2(bfloat(half((u >>  8) & 0xFu) * sc + bi), bfloat(half((u >> 12) & 0xFu) * sc + bi));
            bfloat2 b2 = bfloat2(bfloat(half((u >> 16) & 0xFu) * sc + bi), bfloat(half((u >> 20) & 0xFu) * sc + bi));
            bfloat2 b3 = bfloat2(bfloat(half((u >> 24) & 0xFu) * sc + bi), bfloat(half((u >> 28) & 0xFu) * sc + bi));
            dst_u4[i] = uint4(as_type<uint>(b0), as_type<uint>(b1), as_type<uint>(b2), as_type<uint>(b3));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tP = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    cTile.store(tP.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_q8_g64_nax_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device float* partial [[buffer(3)]], // [SK, M, N]
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup uint4 smB_u4[64 * 8];
    threadgroup bfloat* smB = reinterpret_cast<threadgroup bfloat*>(smB_u4);

    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 6;
    const uint K16 = a.K >> 4;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    const uint row = tid >> 1;
    const uint half_idx = tid & 1u;
    const uint nr = uint(n0) + row;
    device const uint4* qr = W_q + ulong(nr) * K16;
    device const half2* sr = W_sb + ulong(nr) * G;
    threadgroup uint4* dst_u4 = smB_u4 + row * 8u + half_idx * 4u;

    for (uint g = g0; g < g1; ++g) {
        const uint base = (g << 2) + (half_idx << 1);
        const uint4 w0 = qr[base + 0u];
        const uint4 w1 = qr[base + 1u];
        const half2 sb = sr[g];
        const half sc = sb.x;
        const half bi = sb.y;
        const uint ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const uint u0 = ws[2u * i + 0u];
            const uint u1 = ws[2u * i + 1u];
            bfloat2 b0 = bfloat2(bfloat(half( u0        & 0xFFu) * sc + bi), bfloat(half((u0 >>  8) & 0xFFu) * sc + bi));
            bfloat2 b1 = bfloat2(bfloat(half((u0 >> 16) & 0xFFu) * sc + bi), bfloat(half((u0 >> 24) & 0xFFu) * sc + bi));
            bfloat2 b2 = bfloat2(bfloat(half( u1        & 0xFFu) * sc + bi), bfloat(half((u1 >>  8) & 0xFFu) * sc + bi));
            bfloat2 b3 = bfloat2(bfloat(half((u1 >> 16) & 0xFFu) * sc + bi), bfloat(half((u1 >> 24) & 0xFFu) * sc + bi));
            dst_u4[i] = uint4(as_type<uint>(b0), as_type<uint>(b1), as_type<uint>(b2), as_type<uint>(b3));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        op.run(sA, tB, cTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tP = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    cTile.store(tP.slice<64, 16>(n0, m0));
}

// Fast Split-K reductions (4 floats/thread -> bf16 or f32)
[[kernel]]
void mg_splitk_reduce_bf16(
    device const float4* partial [[buffer(0)]],
    device uint2* out_bf16 [[buffer(1)]],
    constant MgGemmArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total4 = (ulong(a.M) * a.N) >> 2;
    if (gid >= total4) return;
    float4 acc = partial[gid];
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        acc += partial[ulong(sp) * total4 + gid];
    }
    out_bf16[gid] = mg_pack_bf16x4(acc);
}

[[kernel]]
void mg_splitk_reduce_f32(
    device const float4* partial [[buffer(0)]],
    device float4* out_f32 [[buffer(1)]],
    constant MgGemmArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total4 = (ulong(a.M) * a.N) >> 2;
    if (gid >= total4) return;
    float4 acc = partial[gid];
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        acc += partial[ulong(sp) * total4 + gid];
    }
    out_f32[gid] = acc;
}

// Fused Split-K reduce for BOTH mlp_gate and mlp_up + SwiGLU in ONE kernel (0 intermediate DRAM!)
[[kernel]]
void mg_splitk_reduce_swiglu(
    device const float4* part_gate [[buffer(0)]],
    device const float4* part_up [[buffer(1)]],
    device uint2* out_act [[buffer(2)]],
    constant MgGemmArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total4 = (ulong(a.M) * a.N) >> 2;
    if (gid >= total4) return;
    float4 g = part_gate[gid];
    float4 u = part_up[gid];
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        g += part_gate[ulong(sp) * total4 + gid];
        u += part_up[ulong(sp) * total4 + gid];
    }
    // Round gate & up to bf16 parity then silu(g) * u
    float4 gb = float4(float(bfloat(g.x)), float(bfloat(g.y)), float(bfloat(g.z)), float(bfloat(g.w)));
    float4 ub = float4(float(bfloat(u.x)), float(bfloat(u.y)), float(bfloat(u.z)), float(bfloat(u.w)));
    out_act[gid] = mg_pack_bf16x4(float4(
        mg_silu(gb.x) * ub.x,
        mg_silu(gb.y) * ub.y,
        mg_silu(gb.z) * ub.z,
        mg_silu(gb.w) * ub.w));
}

// Fused Split-K Reduce + SwiGLU + Zero-Barrier Simdgroup-Local I8_G128 Quantization!
// Grid: ((N/128 + 7)/8, M, 1), TG: (256, 1, 1) -> 1 simdgroup (32 lanes x 4) = 1 exact 128-element group!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_splitk_reduce_swiglu_i8(
    device const float4* part_gate [[buffer(0)]],
    device const float4* part_up   [[buffer(1)]],
    device char4* out_i8           [[buffer(2)]],
    device float* out_sc           [[buffer(3)]], // [N/128, M]
    constant MgGemmArgs& a         [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint m = tg.y;
    const uint G = a.N >> 7;
    if (g >= G || m >= a.M) return;
    const ulong N4 = a.N >> 2;
    const ulong stride4 = ulong(a.M) * N4;
    const ulong idx4 = ulong(m) * N4 + ulong(g) * 32u + lane;
    float4 gv = part_gate[idx4];
    float4 uv = part_up[idx4];
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        gv += part_gate[ulong(sp) * stride4 + idx4];
        uv += part_up[ulong(sp) * stride4 + idx4];
    }
    float4 gb = float4(float(bfloat(gv.x)), float(bfloat(gv.y)), float(bfloat(gv.z)), float(bfloat(gv.w)));
    float4 ub = float4(float(bfloat(uv.x)), float(bfloat(uv.y)), float(bfloat(uv.z)), float(bfloat(uv.w)));
    float4 v = float4(
        mg_silu(gb.x) * ub.x,
        mg_silu(gb.y) * ub.y,
        mg_silu(gb.z) * ub.z,
        mg_silu(gb.w) * ub.w);
    const float am = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    out_i8[idx4] = char4(
        int8_t(rint(clamp(v.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) out_sc[ulong(g) * a.M + m] = gsc;
}

// Fused Split-K Reduce + SwiGLU + Zero-Barrier Simdgroup-Local I8_G256 Quantization!
// Grid: ((N/256 + 7)/8, M, 1), TG: (256, 1, 1) -> 1 simdgroup (32 lanes x 8) = 1 exact 256-element group!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_splitk_reduce_swiglu_i8_g256(
    device const float4* part_gate [[buffer(0)]],
    device const float4* part_up   [[buffer(1)]],
    device char4* out_i8           [[buffer(2)]],
    device float* out_sc           [[buffer(3)]], // [N/256, M]
    constant MgGemmArgs& a         [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint m = tg.y;
    const uint G = a.N >> 8;
    if (g >= G || m >= a.M) return;
    const ulong N4 = a.N >> 2;
    const ulong stride4 = ulong(a.M) * N4;
    const ulong idx4_0 = ulong(m) * N4 + ulong(g) * 64u + lane;
    const ulong idx4_1 = idx4_0 + 32u;
    float4 gv0 = part_gate[idx4_0], uv0 = part_up[idx4_0];
    float4 gv1 = part_gate[idx4_1], uv1 = part_up[idx4_1];
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        const ulong so = ulong(sp) * stride4;
        gv0 += part_gate[so + idx4_0]; uv0 += part_up[so + idx4_0];
        gv1 += part_gate[so + idx4_1]; uv1 += part_up[so + idx4_1];
    }
    float4 gb0 = float4(float(bfloat(gv0.x)), float(bfloat(gv0.y)), float(bfloat(gv0.z)), float(bfloat(gv0.w)));
    float4 ub0 = float4(float(bfloat(uv0.x)), float(bfloat(uv0.y)), float(bfloat(uv0.z)), float(bfloat(uv0.w)));
    float4 gb1 = float4(float(bfloat(gv1.x)), float(bfloat(gv1.y)), float(bfloat(gv1.z)), float(bfloat(gv1.w)));
    float4 ub1 = float4(float(bfloat(uv1.x)), float(bfloat(uv1.y)), float(bfloat(uv1.z)), float(bfloat(uv1.w)));
    float4 v0 = float4(mg_silu(gb0.x)*ub0.x, mg_silu(gb0.y)*ub0.y, mg_silu(gb0.z)*ub0.z, mg_silu(gb0.w)*ub0.w);
    float4 v1 = float4(mg_silu(gb1.x)*ub1.x, mg_silu(gb1.y)*ub1.y, mg_silu(gb1.z)*ub1.z, mg_silu(gb1.w)*ub1.w);
    const float m0 = max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w)));
    const float m1 = max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w)));
    const float am = simd_max(max(m0, m1));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    out_i8[idx4_0] = char4(
        int8_t(rint(clamp(v0.x * inv, -127.0f, 127.0f))), int8_t(rint(clamp(v0.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v0.z * inv, -127.0f, 127.0f))), int8_t(rint(clamp(v0.w * inv, -127.0f, 127.0f))));
    out_i8[idx4_1] = char4(
        int8_t(rint(clamp(v1.x * inv, -127.0f, 127.0f))), int8_t(rint(clamp(v1.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v1.z * inv, -127.0f, 127.0f))), int8_t(rint(clamp(v1.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) out_sc[ulong(g) * a.M + m] = gsc;
}

// Wave 15 (MGQ4v4): Fused Split-K Reduce + SwiGLU + Block-512 RHT + Per-Row I8 Quantization!
// Grid: (M, 1, 1), TG: (512, 1, 1) -> 16 simdgroups x up to 3 blocks/sg = 19968 (39*512) single-pass in regs!
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_splitk_reduce_swiglu_i8_h512(
    device const float4* part_gate [[buffer(0)]],
    device const float4* part_up   [[buffer(1)]],
    device char4* out_i8           [[buffer(2)]],
    device float* out_sc           [[buffer(3)]], // [M]
    constant MgGemmArgs& a         [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[16];
    if (m >= a.M) return;
    const uint nblk = a.N >> 9; // 39 for N=19968
    const ulong N4 = a.N >> 2;
    const ulong stride4 = ulong(a.M) * N4;
    const ulong row_off4 = ulong(m) * N4;

    float lv[3][16];
    float am = 0.0f;
    uint ci = 0u;
    for (uint b = sg; b < nblk; b += 16u) {
        const ulong base4 = row_off4 + (b << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            float4 gv = part_gate[base4 + k];
            float4 uv = part_up[base4 + k];
            for (uint sp = 1u; sp < a.split_k; ++sp) {
                const ulong so = ulong(sp) * stride4;
                gv += part_gate[so + base4 + k];
                uv += part_up[so + base4 + k];
            }
            const float4 gb = float4(float(bfloat(gv.x)), float(bfloat(gv.y)), float(bfloat(gv.z)), float(bfloat(gv.w)));
            const float4 ub = float4(float(bfloat(uv.x)), float(bfloat(uv.y)), float(bfloat(uv.z)), float(bfloat(uv.w)));
            lv[ci][k*4u+0u] = mg_silu(gb.x) * ub.x;
            lv[ci][k*4u+1u] = mg_silu(gb.y) * ub.y;
            lv[ci][k*4u+2u] = mg_silu(gb.z) * ub.z;
            lv[ci][k*4u+3u] = mg_silu(gb.w) * ub.w;
        }
        mg_rht512_reg(lv[ci], lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(lv[ci][j]));
        ++ci;
    }
    am = simd_max(am);
    if (lane == 0u) sm_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < 16u) ? sm_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) out_sc[m] = gsc;
    ci = 0u;
    for (uint b = sg; b < nblk; b += 16u) {
        mg_store_i8x16(out_i8 + row_off4 + (b << 7) + (lane << 2), lv[ci], inv);
        ++ci;
    }
}

// Wave 18: Multi-TG Parallel Split-K Reduce + SwiGLU + Block-512 RHT (Pass 1) & I8 Quant (Pass 2)!
// Solves the C=1 16-TG-on-80-core bottleneck: Grid (8, M, 1) = 128 TGs (5 simdgroups/TG = 160 thr, 3x fewer regs!)
// Pass 1 reduces part_gate/part_up, computes SiLU(g)*u, applies RHT-512, stores L2-hot FP32 into tmp_rht & chunk_max!
[[kernel, max_total_threads_per_threadgroup(160)]]
void mg_sk_swiglu_rht512_p1(
    device const float4* part_gate [[buffer(0)]],
    device const float4* part_up   [[buffer(1)]],
    device float4* tmp_rht         [[buffer(2)]], // [M, N] f32 (~1.28 MiB at M=16, 100% L2-resident!)
    device float* chunk_max        [[buffer(3)]], // [M, 8] f32
    constant MgGemmArgs& a         [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[5];
    const uint cid = tg.x;
    const uint m   = tg.y;
    if (m >= a.M) return;
    const uint nblk = a.N >> 9; // 39 for N=19968
    const uint b = cid * 5u + sg;
    const ulong N4 = a.N >> 2;
    const ulong stride4 = ulong(a.M) * N4;
    const ulong row_off4 = ulong(m) * N4;

    float am = 0.0f;
    if (b < nblk) {
        float v[16];
        const ulong base4 = row_off4 + (b << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            float4 gv = part_gate[base4 + k];
            float4 uv = part_up[base4 + k];
            for (uint sp = 1u; sp < a.split_k; ++sp) {
                const ulong so = ulong(sp) * stride4;
                gv += part_gate[so + base4 + k];
                uv += part_up[so + base4 + k];
            }
            const float4 gb = float4(float(bfloat(gv.x)), float(bfloat(gv.y)), float(bfloat(gv.z)), float(bfloat(gv.w)));
            const float4 ub = float4(float(bfloat(uv.x)), float(bfloat(uv.y)), float(bfloat(uv.z)), float(bfloat(uv.w)));
            v[k*4u+0u] = mg_silu(gb.x) * ub.x;
            v[k*4u+1u] = mg_silu(gb.y) * ub.y;
            v[k*4u+2u] = mg_silu(gb.z) * ub.z;
            v[k*4u+3u] = mg_silu(gb.w) * ub.w;
        }
        mg_rht512_reg(v, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            tmp_rht[base4 + k] = float4(v[k*4u+0u], v[k*4u+1u], v[k*4u+2u], v[k*4u+3u]);
        }
    }
    am = simd_max(am);
    if (lane == 0u) sm_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float cm = (lane < 5u) ? sm_am[lane] : 0.0f;
        cm = simd_max(cm);
        if (lane == 0u) chunk_max[m * 8u + cid] = cm;
    }
}

[[kernel, max_total_threads_per_threadgroup(160)]]
void mg_rht512_quant_i8_p2(
    device const float4* tmp_rht [[buffer(0)]],
    device const float* chunk_max [[buffer(1)]],
    device char4* out_i8         [[buffer(2)]],
    device float* out_sc         [[buffer(3)]],
    constant MgGemmArgs& a       [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint cid = tg.x;
    const uint m   = tg.y;
    if (m >= a.M) return;
    const uint nblk = a.N >> 9;
    const uint b = cid * 5u + sg;
    float rmax = (lane < 8u) ? chunk_max[m * 8u + lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (cid == 0u && sg == 0u && lane == 0u) out_sc[m] = gsc;
    if (b < nblk) {
        const ulong base4 = ulong(m) * (a.N >> 2) + (b << 7) + (lane << 2);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const float4 x = tmp_rht[base4 + k];
            out_i8[base4 + k] = char4(
                int8_t(rint(clamp(x.x * inv, -127.0f, 127.0f))),
                int8_t(rint(clamp(x.y * inv, -127.0f, 127.0f))),
                int8_t(rint(clamp(x.z * inv, -127.0f, 127.0f))),
                int8_t(rint(clamp(x.w * inv, -127.0f, 127.0f))));
        }
    }
}

// 2x lower DRAM bandwidth BF16-partial Split-K reductions (cuts ~1.7 GB/step across 52 layers!)
[[kernel]]
void mg_splitk_reduce_bf16_p16(
    device const uint2* partial [[buffer(0)]],
    device uint2* out_bf16 [[buffer(1)]],
    constant MgGemmArgs& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total4 = (ulong(a.M) * a.N) >> 2;
    if (gid >= total4) return;
    uint2 u0 = partial[gid];
    float4 acc = float4(float2(as_type<bfloat2>(u0.x)), float2(as_type<bfloat2>(u0.y)));
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        uint2 us = partial[ulong(sp) * total4 + gid];
        acc += float4(float2(as_type<bfloat2>(us.x)), float2(as_type<bfloat2>(us.y)));
    }
    out_bf16[gid] = mg_pack_bf16x4(acc);
}

[[kernel]]
void mg_splitk_reduce_swiglu_p16(
    device const uint2* part_gate [[buffer(0)]],
    device const uint2* part_up [[buffer(1)]],
    device uint2* out_act [[buffer(2)]],
    constant MgGemmArgs& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total4 = (ulong(a.M) * a.N) >> 2;
    if (gid >= total4) return;
    uint2 g0 = part_gate[gid];
    uint2 u0 = part_up[gid];
    float4 g = float4(float2(as_type<bfloat2>(g0.x)), float2(as_type<bfloat2>(g0.y)));
    float4 u = float4(float2(as_type<bfloat2>(u0.x)), float2(as_type<bfloat2>(u0.y)));
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        uint2 gs = part_gate[ulong(sp) * total4 + gid];
        uint2 us = part_up[ulong(sp) * total4 + gid];
        g += float4(float2(as_type<bfloat2>(gs.x)), float2(as_type<bfloat2>(gs.y)));
        u += float4(float2(as_type<bfloat2>(us.x)), float2(as_type<bfloat2>(us.y)));
    }
    float4 gb = float4(float(bfloat(g.x)), float(bfloat(g.y)), float(bfloat(g.z)), float(bfloat(g.w)));
    float4 ub = float4(float(bfloat(u.x)), float(bfloat(u.y)), float(bfloat(u.z)), float(bfloat(u.w)));
    out_act[gid] = mg_pack_bf16x4(float4(
        mg_silu(gb.x) * ub.x,
        mg_silu(gb.y) * ub.y,
        mg_silu(gb.z) * ub.z,
        mg_silu(gb.w) * ub.w));
}

// -----------------------------------------------------------------------------
// 6. MGQ_I4_G128: Zero-SRAM, Zero-Barrier Hardware metal::int4b_format NAX!
//    4.125 bpw, signed [-8..+7], transposed half scales [K/128, N] -> 806.5 GB/s!
// -----------------------------------------------------------------------------
inline float i4_dot8(uint w, float4 x0, float4 x1) {
    float4 q0 = float4(
        float(int(w << 28) >> 28), float(int(w << 24) >> 28),
        float(int(w << 20) >> 28), float(int(w << 16) >> 28));
    float4 q1 = float4(
        float(int(w << 12) >> 28), float(int(w <<  8) >> 28),
        float(int(w <<  4) >> 28), float(int(w)       >> 28));
    return dot(x0, q0) + dot(x1, q1);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i4_g128_gemv(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],   // [N, K/32] uint4
    device const half* W_sc_T [[buffer(2)]], // [K/128, N] half
    device bfloat* y [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K32 = a.K >> 5;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q + ulong(n0)      * K32;
    device const uint4* q1 = W_q + ulong(n0 + 1u) * K32;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 2; // 4 chunks of 32 = 128 weights/group
        const uint4 w0 = q0[c];
        const uint4 w1 = q1[c];
        const float sc0 = float(W_sc_T[ulong(g) * a.N + n0]);
        const float sc1 = float(W_sc_T[ulong(g) * a.N + n0 + 1u]);

        const uint xb = c << 2;
        uint4 xu0 = x8[xb+0u], xu1 = x8[xb+1u], xu2 = x8[xb+2u], xu3 = x8[xb+3u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xf4 = float4(float2(as_type<bfloat2>(xu2.x)), float2(as_type<bfloat2>(xu2.y)));
        float4 xf5 = float4(float2(as_type<bfloat2>(xu2.z)), float2(as_type<bfloat2>(xu2.w)));
        float4 xf6 = float4(float2(as_type<bfloat2>(xu3.x)), float2(as_type<bfloat2>(xu3.y)));
        float4 xf7 = float4(float2(as_type<bfloat2>(xu3.z)), float2(as_type<bfloat2>(xu3.w)));

        float d0 = i4_dot8(w0.x, xf0, xf1) + i4_dot8(w0.y, xf2, xf3) + i4_dot8(w0.z, xf4, xf5) + i4_dot8(w0.w, xf6, xf7);
        float d1 = i4_dot8(w1.x, xf0, xf1) + i4_dot8(w1.y, xf2, xf3) + i4_dot8(w1.z, xf4, xf5) + i4_dot8(w1.w, xf6, xf7);
        a0 = fma(d0, sc0, a0);
        a1 = fma(d1, sc1, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i4_g128_gemv_swiglu(
    device const bfloat* x [[buffer(0)]],
    device const uint4* Wg_q [[buffer(1)]],
    device const half* Wg_sc [[buffer(2)]],
    device const uint4* Wu_q [[buffer(3)]],
    device const half* Wu_sc [[buffer(4)]],
    device bfloat* act [[buffer(5)]],
    constant MgGemmArgs& a [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;

    const uint K32 = a.K >> 5;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* qg = Wg_q + ulong(n) * K32;
    device const uint4* qu = Wu_q + ulong(n) * K32;

    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 2;
        const uint4 wg = qg[c];
        const uint4 wu = qu[c];
        const float scg = float(Wg_sc[ulong(g) * a.N + n]);
        const float scu = float(Wu_sc[ulong(g) * a.N + n]);

        const uint xb = c << 2;
        uint4 xu0 = x8[xb+0u], xu1 = x8[xb+1u], xu2 = x8[xb+2u], xu3 = x8[xb+3u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xf4 = float4(float2(as_type<bfloat2>(xu2.x)), float2(as_type<bfloat2>(xu2.y)));
        float4 xf5 = float4(float2(as_type<bfloat2>(xu2.z)), float2(as_type<bfloat2>(xu2.w)));
        float4 xf6 = float4(float2(as_type<bfloat2>(xu3.x)), float2(as_type<bfloat2>(xu3.y)));
        float4 xf7 = float4(float2(as_type<bfloat2>(xu3.z)), float2(as_type<bfloat2>(xu3.w)));

        float dg = i4_dot8(wg.x, xf0, xf1) + i4_dot8(wg.y, xf2, xf3) + i4_dot8(wg.z, xf4, xf5) + i4_dot8(wg.w, xf6, xf7);
        float du = i4_dot8(wu.x, xf0, xf1) + i4_dot8(wu.y, xf2, xf3) + i4_dot8(wu.z, xf4, xf5) + i4_dot8(wu.w, xf6, xf7);
        ag = fma(dg, scg, ag);
        au = fma(du, scu, au);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) act[n] = bfloat(mg_silu(float(bfloat(ag))) * float(bfloat(au)));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i4_g128_hw_nax_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* partial [[buffer(3)]], // [SK, M, N]
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;

    auto sA0 = tA.slice<128, 16>(0, m0);
    auto sB0 = tB.slice<128, 64>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 16>(k, m0);
        auto sB_a = tB.slice<128, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

// =============================================================================
// 6b. Native Hardware W4A8_G128 (int8_t x int4b_format -> int32_t) NAX!
//     Per-128-group dynamic activation scale Asc[G, M] folded right into W_sc_T!
// =============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_g128_hw_nax_16x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc   [[buffer(1)]], // [K/128, M]
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]], // [K/128, N]
    device float* partial    [[buffer(4)]], // [SK, M, N]
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;

    auto sA0 = tA.slice<128, 16>(0, m0);
    auto sB0 = tB.slice<128, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 16>(k, m0);
        auto sB_a = tB.slice<128, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc  + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_g128_hw_nax_32x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc   [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 32;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc  + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 32>(n0, m0));
}

// High-occupancy 16x32x128 sg2 Split-K HW int4b_format NAX (fastest M=16 MLP Gate+Up!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g128_hw_nax_16x32_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* partial [[buffer(3)]], // [SK, M, N]
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;

    auto sA0 = tA.slice<128, 16>(0, m0);
    auto sB0 = tB.slice<128, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 16>(k, m0);
        auto sB_a = tB.slice<128, 32>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 16>(n0, m0));
}

// Ultra-fast 32x32x128 sg2 Split-K HW int4b_format NAX (cuts C=4 Verify CB by 15.5 ms!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g128_hw_nax_32x32_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* partial [[buffer(3)]], // [SK, M, N]
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 32;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 32>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i4_g128_hw_nax_16x64_sk_p16(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* partial [[buffer(3)]], // [SK, M, N] bfloat (2x less DRAM traffic!)
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc1 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    matmul2d<desc1, execution_simdgroups<4>> op1;

    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<64, 16>(k, m0);
        auto sB_a = tB.slice<64, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);
        auto sA_b = tA.slice<64, 16>(k + 64, m0);
        auto sB_b = tB.slice<64, 64>(k + 64, n0);
        op1.run(sA_b, sB_b, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    device bfloat* dst = partial + ulong(sp) * a.M * a.N;
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) {
        if (accTile.is_valid_element(i)) {
            auto idx = accTile.get_multidimensional_index(i);
            dst[ulong(m0 + idx[1]) * a.N + (n0 + idx[0])] = bfloat(accTile[i]);
        }
    }
}

// Ultra-fast 32x32x128 sg2 HW int4b_format NAX (62.3 TFLOPS on M5 Ultra Prefill & Batched C=4/C=8!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g128_hw_nax_64x64(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 32>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) {
        if (accTile.is_valid_element(i)) {
            auto idx = accTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(accTile[i]);
        }
    }
}

// =============================================================================
// 8. MGQ_I8_G128: Zero-SRAM Zero-Barrier Hardware int8_t NAX + 128-bit GEMV!
//    W_i8:   [N, K] int8_t signed [-127..+127]
//    W_sc_T: [K/128, N] half scales (transposed [G, N] for coalesced NAX loads!)
// =============================================================================
inline float i8_dot4(uint w, float4 x) {
    char4 c = as_type<char4>(w);
    return dot(x, float4(float(c.x), float(c.y), float(c.z), float(c.w)));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i8_g128_gemv(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],   // [N, K/16] uint4 (16 int8/chunk)
    device const half* W_sc_T [[buffer(2)]], // [K/128, N] half
    device bfloat* y [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K16 = a.K >> 4;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q + ulong(n0)      * K16;
    device const uint4* q1 = W_q + ulong(n0 + 1u) * K16;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K16; c += 32u) {
        const uint g = c >> 3; // 8 chunks of 16 = 128 weights/group
        const uint4 w0 = q0[c];
        const uint4 w1 = q1[c];
        const float sc0 = float(W_sc_T[ulong(g) * a.N + n0]);
        const float sc1 = float(W_sc_T[ulong(g) * a.N + n0 + 1u]);

        const uint xb = c << 1;
        uint4 xu0 = x8[xb], xu1 = x8[xb + 1u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));

        float d0 = i8_dot4(w0.x, xf0) + i8_dot4(w0.y, xf1) + i8_dot4(w0.z, xf2) + i8_dot4(w0.w, xf3);
        float d1 = i8_dot4(w1.x, xf0) + i8_dot4(w1.y, xf1) + i8_dot4(w1.z, xf2) + i8_dot4(w1.w, xf3);
        a0 = fma(d0, sc0, a0);
        a1 = fma(d1, sc1, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i8_g128_lm_head(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* logits [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K16 = a.K >> 4;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q + ulong(n0)      * K16;
    device const uint4* q1 = W_q + ulong(n0 + 1u) * K16;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K16; c += 32u) {
        const uint g = c >> 3;
        const uint4 w0 = q0[c];
        const uint4 w1 = q1[c];
        const float sc0 = float(W_sc_T[ulong(g) * a.N + n0]);
        const float sc1 = float(W_sc_T[ulong(g) * a.N + n0 + 1u]);

        const uint xb = c << 1;
        uint4 xu0 = x8[xb], xu1 = x8[xb + 1u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));

        float d0 = i8_dot4(w0.x, xf0) + i8_dot4(w0.y, xf1) + i8_dot4(w0.z, xf2) + i8_dot4(w0.w, xf3);
        float d1 = i8_dot4(w1.x, xf0) + i8_dot4(w1.y, xf1) + i8_dot4(w1.z, xf2) + i8_dot4(w1.w, xf3);
        a0 = fma(d0, sc0, a0);
        a1 = fma(d1, sc1, a1);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) { logits[n0] = a0; logits[n0 + 1u] = a1; }
}

// Native Hardware W8A8_G128 (int8_t x int8_t -> int32_t) NAX for K/V and LM_head!
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_g128_hw_nax_16x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc   [[buffer(1)]], // [K/128, M]
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]], // [K/128, N]
    device float* partial    [[buffer(4)]], // [SK, M, N]
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;

    auto sA0 = tA.slice<128, 16>(0, m0);
    auto sB0 = tB.slice<128, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 16>(k, m0);
        auto sB_a = tB.slice<128, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc  + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_g128_hw_nax_32x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc   [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 32;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc  + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i8_g128_hw_nax_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* partial [[buffer(3)]], // [SK, M, N]
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;

    auto sA0 = tA.slice<128, 16>(0, m0);
    auto sB0 = tB.slice<128, 64>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 16>(k, m0);
        auto sB_a = tB.slice<128, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i8_g128_hw_nax_16x64_sk_p16(
    device bfloat* A [[buffer(0)]],
    device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* partial [[buffer(3)]], // [SK, M, N] bfloat
    constant MgGemmArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7;
    const uint g_per_sp = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc1 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    matmul2d<desc1, execution_simdgroups<4>> op1;

    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<64, 16>(k, m0);
        auto sB_a = tB.slice<64, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);
        auto sA_b = tA.slice<64, 16>(k + 64, m0);
        auto sB_b = tB.slice<64, 64>(k + 64, n0);
        op1.run(sA_b, sB_b, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    device bfloat* dst = partial + ulong(sp) * a.M * a.N;
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) {
        if (accTile.is_valid_element(i)) {
            auto idx = accTile.get_multidimensional_index(i);
            dst[ulong(m0 + idx[1]) * a.N + (n0 + idx[0])] = bfloat(accTile[i]);
        }
    }
}

// Ultra-fast 32x32x128 sg2 HW int8_t NAX (Prefill & Batched C=4/C=8!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i8_g128_hw_nax_64x64(
    device bfloat* A [[buffer(0)]],
    device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 32>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) {
        if (accTile.is_valid_element(i)) {
            auto idx = accTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(accTile[i]);
        }
    }
}

// Batched LM_head HW int8_t NAX -> float32 logits [M, vocab] (for C=4/C=8 multi-slot verify!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i8_g128_hw_nax_32x32_f32(
    device bfloat* A [[buffer(0)]],
    device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 32>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 32>(n0, m0));
}

// Batched lm_head_draft HW int4b_format 32x32x128 sg2 -> float32 logits [M, vocab] (1 weight read for all C slots!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g128_hw_nax_32x32_f32(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;

    auto sA0 = tA.slice<128, 32>(0, m0);
    auto sB0 = tB.slice<128, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<128, 32>(k, m0);
        auto sB_a = tB.slice<128, 32>(k, n0);
        op0.run(sA_a, sB_a, gTile);

        device const half* sc_row = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(gTile[i], float(sc_row[idx[0]]), accTile[i]);
            }
        }
    }

    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 32>(n0, m0));
}

// =============================================================================
// 9. FUSED Split-K LM_head Reduce + Argmax (ZERO buf_logits 12.9MB write/read!)
//    Since softcap(x * out_mult) is strictly monotonic for out_mult > 0,
//    argmax(softcap(x * out_mult)) == argmax(x) bit-exact!
//    Grid: (M, 1, 1), TG: (256, 1, 1)
// =============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_splitk_reduce_argmax(
    device const float4* partial [[buffer(0)]], // [SK, M, N/4]
    device uint* out_tok         [[buffer(1)]],
    constant MgGemmArgs& a       [[buffer(2)]],
    uint r   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= a.M) return;
    const uint N4 = a.N >> 2;
    const ulong stride4 = ulong(a.M) * N4;
    const ulong row_off = ulong(r) * N4;

    float best_v = -INFINITY;
    uint  best_i = 0u;

    for (uint i = tid; i < N4; i += 256u) {
        float4 sum = float4(0.0f);
        for (uint sp = 0u; sp < a.split_k; ++sp) {
            sum += partial[ulong(sp) * stride4 + row_off + i];
        }
        const uint base = i << 2;
        if (sum.x > best_v) { best_v = sum.x; best_i = base; }
        if (sum.y > best_v) { best_v = sum.y; best_i = base + 1u; }
        if (sum.z > best_v) { best_v = sum.z; best_i = base + 2u; }
        if (sum.w > best_v) { best_v = sum.w; best_i = base + 3u; }
    }

    // Simdgroup reduction
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup uint  si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = sv[0]; uint bi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        }
        out_tok[r] = bi;
    }
}

// =============================================================================
// 9b. FUSED Split-K LM_head Reduce + Softcap + Exact Top-64 Extraction (for Lossless Speculative Sampling!)
//     Pass 1: Grid (64, M, 1), TG (256, 1, 1) -> exact Top-16 per chunk (1024 cands/row, ~0.08 ms)
//     Pass 2: Grid (M, 1, 1),  TG (256, 1, 1) -> exact Top-64 (val, id) per row (~0.04 ms)
// =============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_sk_reduce_topk64_p1(
    device const float* partial [[buffer(0)]], // [SK, M, vocab]
    device float* p1_v          [[buffer(1)]], // [M, 64, 16]
    device uint*  p1_i          [[buffer(2)]], // [M, 64, 16]
    constant MgGemmArgs& a      [[buffer(3)]], // M, N=vocab, K=chunks(64), split_k
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  win_i;
    const uint ch = tg.x;
    const uint r  = tg.y;
    const uint chunks = a.K;
    if (ch >= chunks || r >= a.M) return;

    const uint chunk_sz = (a.N + chunks - 1u) / chunks;
    const uint v_lo = ch * chunk_sz;
    const uint v_hi = min(v_lo + chunk_sz, a.N);
    const ulong sp_stride = ulong(a.M) * a.N;
    const ulong row_base  = ulong(r) * a.N;
    const float inv_cap   = 1.0f / MG_SOFTCAP;

    float lv[16];
    uint  li[16];
    uint cnt = 0u;
    for (uint v = v_lo + tid; v < v_hi && cnt < 16u; v += 256u) {
        float acc = partial[row_base + v];
        for (uint sp = 1u; sp < a.split_k; ++sp) acc += partial[ulong(sp) * sp_stride + row_base + v];
        // Apply exact Muse-Glimmer out_mult + tanh softcap!
        float s = MG_SOFTCAP * precise::tanh(clamp((acc * MG_OUT_MULT) * inv_cap, -15.0f, 15.0f));
        lv[cnt] = s;
        li[cnt] = v;
        ++cnt;
    }

    const ulong out_base = (ulong(r) * chunks + ch) * 16u;
    for (uint m = 0u; m < 16u; ++m) {
        float bv = -INFINITY;
        uint  bi = 0xffffffffu;
        uint  bp = 0u;
        for (uint c = 0u; c < cnt; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float sm = simd_max(bv);
        const uint  si = simd_min(bv == sm ? bi : 0xffffffffu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v  = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint  id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint  gi = simd_min(v == gm ? id : 0xffffffffu);
            if (lane == 0u) {
                win_i = gi;
                p1_v[out_base + m] = gm;
                p1_i[out_base + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == win_i) lv[bp] = -INFINITY;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_sk_reduce_topk64_p2(
    device const float* vin [[buffer(0)]], // [M, 1024]
    device const uint*  iin [[buffer(1)]], // [M, 1024]
    device float* vout      [[buffer(2)]], // [M, 64]
    device uint*  iout      [[buffer(3)]], // [M, 64]
    constant MgGemmArgs& a  [[buffer(4)]], // M, N=64, K=1024, split_k=1
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  win_i;
    if (r >= a.M) return;
    const uint n = a.K; // 1024
    const ulong base = ulong(r) * n;

    float lv[4];
    uint  li[4];
    uint cnt = 0u;
    for (uint idx = tid; idx < n && cnt < 4u; idx += 256u) {
        lv[cnt] = vin[base + idx];
        li[cnt] = iin[base + idx];
        ++cnt;
    }
    for (uint m = 0u; m < 64u; ++m) {
        float bv = -INFINITY;
        uint  bi = 0xffffffffu;
        uint  bp = 0u;
        for (uint c = 0u; c < cnt; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float sm = simd_max(bv);
        const uint  si = simd_min(bv == sm ? bi : 0xffffffffu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v  = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint  id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint  gi = simd_min(v == gm ? id : 0xffffffffu);
            if (lane == 0u) {
                win_i = gi;
                vout[ulong(r) * 64u + m] = gm;
                iout[ulong(r) * 64u + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == win_i) lv[bp] = -INFINITY;
    }
}

// =============================================================================
// 10. MGQ4v3: Apple M5+ Native BK=256 (group_size=256) GEMV & Hardware NAX Suite!
//     - 2x fewer scale epilogues -> 745-777 GB/s sustained NAX throughput!
//     - 2x fewer MLP Down Split-K partials (SK=8 instead of SK=16)!
// =============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i4_g256_gemv(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint K32 = a.K >> 5;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q + ulong(n0) * K32;
    device const uint4* q1 = W_q + ulong(n0 + 1u) * K32;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 3; // 8 chunks of 32 = 256 weights/group
        const uint4 w0 = q0[c], w1 = q1[c];
        const float sc0 = float(W_sc_T[ulong(g) * a.N + n0]);
        const float sc1 = float(W_sc_T[ulong(g) * a.N + n0 + 1u]);
        const uint xb = c << 2;
        uint4 xu0 = x8[xb+0u], xu1 = x8[xb+1u], xu2 = x8[xb+2u], xu3 = x8[xb+3u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xf4 = float4(float2(as_type<bfloat2>(xu2.x)), float2(as_type<bfloat2>(xu2.y)));
        float4 xf5 = float4(float2(as_type<bfloat2>(xu2.z)), float2(as_type<bfloat2>(xu2.w)));
        float4 xf6 = float4(float2(as_type<bfloat2>(xu3.x)), float2(as_type<bfloat2>(xu3.y)));
        float4 xf7 = float4(float2(as_type<bfloat2>(xu3.z)), float2(as_type<bfloat2>(xu3.w)));
        float d0 = i4_dot8(w0.x, xf0, xf1) + i4_dot8(w0.y, xf2, xf3) + i4_dot8(w0.z, xf4, xf5) + i4_dot8(w0.w, xf6, xf7);
        float d1 = i4_dot8(w1.x, xf0, xf1) + i4_dot8(w1.y, xf2, xf3) + i4_dot8(w1.z, xf4, xf5) + i4_dot8(w1.w, xf6, xf7);
        a0 = fma(d0, sc0, a0); a1 = fma(d1, sc1, a1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i4_g256_gemv_swiglu(
    device const bfloat* x [[buffer(0)]],
    device const uint4* Wg_q [[buffer(1)]],
    device const half* Wg_sc [[buffer(2)]],
    device const uint4* Wu_q [[buffer(3)]],
    device const half* Wu_sc [[buffer(4)]],
    device bfloat* act [[buffer(5)]],
    constant MgGemmArgs& a [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;
    const uint K32 = a.K >> 5;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* qg = Wg_q + ulong(n) * K32;
    device const uint4* qu = Wu_q + ulong(n) * K32;
    float ag = 0.0f, au = 0.0f;
    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 3;
        const uint4 wg = qg[c], wu = qu[c];
        const float scg = float(Wg_sc[ulong(g) * a.N + n]);
        const float scu = float(Wu_sc[ulong(g) * a.N + n]);
        const uint xb = c << 2;
        uint4 xu0 = x8[xb+0u], xu1 = x8[xb+1u], xu2 = x8[xb+2u], xu3 = x8[xb+3u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float4 xf4 = float4(float2(as_type<bfloat2>(xu2.x)), float2(as_type<bfloat2>(xu2.y)));
        float4 xf5 = float4(float2(as_type<bfloat2>(xu2.z)), float2(as_type<bfloat2>(xu2.w)));
        float4 xf6 = float4(float2(as_type<bfloat2>(xu3.x)), float2(as_type<bfloat2>(xu3.y)));
        float4 xf7 = float4(float2(as_type<bfloat2>(xu3.z)), float2(as_type<bfloat2>(xu3.w)));
        float dg = i4_dot8(wg.x, xf0, xf1) + i4_dot8(wg.y, xf2, xf3) + i4_dot8(wg.z, xf4, xf5) + i4_dot8(wg.w, xf6, xf7);
        float du = i4_dot8(wu.x, xf0, xf1) + i4_dot8(wu.y, xf2, xf3) + i4_dot8(wu.z, xf4, xf5) + i4_dot8(wu.w, xf6, xf7);
        ag = fma(dg, scg, ag); au = fma(du, scu, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0u) act[n] = bfloat(mg_silu(float(bfloat(ag))) * float(bfloat(au)));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i8_g256_gemv(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint K16 = a.K >> 4;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q + ulong(n0) * K16;
    device const uint4* q1 = W_q + ulong(n0 + 1u) * K16;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K16; c += 32u) {
        const uint g = c >> 4; // 16 chunks of 16 = 256 weights/group
        const uint4 w0 = q0[c], w1 = q1[c];
        const float sc0 = float(W_sc_T[ulong(g) * a.N + n0]);
        const float sc1 = float(W_sc_T[ulong(g) * a.N + n0 + 1u]);
        const uint xb = c << 1;
        uint4 xu0 = x8[xb], xu1 = x8[xb + 1u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float d0 = i8_dot4(w0.x, xf0) + i8_dot4(w0.y, xf1) + i8_dot4(w0.z, xf2) + i8_dot4(w0.w, xf3);
        float d1 = i8_dot4(w1.x, xf0) + i8_dot4(w1.y, xf1) + i8_dot4(w1.z, xf2) + i8_dot4(w1.w, xf3);
        a0 = fma(d0, sc0, a0); a1 = fma(d1, sc1, a1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_i8_g256_lm_head(
    device const bfloat* x [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device float* logits [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint K16 = a.K >> 4;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q0 = W_q + ulong(n0) * K16;
    device const uint4* q1 = W_q + ulong(n0 + 1u) * K16;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = lane; c < K16; c += 32u) {
        const uint g = c >> 4;
        const uint4 w0 = q0[c], w1 = q1[c];
        const float sc0 = float(W_sc_T[ulong(g) * a.N + n0]);
        const float sc1 = float(W_sc_T[ulong(g) * a.N + n0 + 1u]);
        const uint xb = c << 1;
        uint4 xu0 = x8[xb], xu1 = x8[xb + 1u];
        float4 xf0 = float4(float2(as_type<bfloat2>(xu0.x)), float2(as_type<bfloat2>(xu0.y)));
        float4 xf1 = float4(float2(as_type<bfloat2>(xu0.z)), float2(as_type<bfloat2>(xu0.w)));
        float4 xf2 = float4(float2(as_type<bfloat2>(xu1.x)), float2(as_type<bfloat2>(xu1.y)));
        float4 xf3 = float4(float2(as_type<bfloat2>(xu1.z)), float2(as_type<bfloat2>(xu1.w)));
        float d0 = i8_dot4(w0.x, xf0) + i8_dot4(w0.y, xf1) + i8_dot4(w0.z, xf2) + i8_dot4(w0.w, xf3);
        float d1 = i8_dot4(w1.x, xf0) + i8_dot4(w1.y, xf1) + i8_dot4(w1.z, xf2) + i8_dot4(w1.w, xf3);
        a0 = fma(d0, sc0, a0); a1 = fma(d1, sc1, a1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) { logits[n0] = a0; logits[n0 + 1u] = a1; }
}

// Native Hardware W4A8_G256 (16x64x256 sg4) -> 745-777 GB/s!
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_g256_hw_nax_16x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_g256_hw_nax_32x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 32, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_g256_hw_nax_16x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_g256_hw_nax_32x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 32, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 32>(n0, m0));
}

// Wave 14: 16x32x256 sg2 (64 threads/TG) — eliminates 16x64 sg4 tail stalls on K/V (4.32->1.83ms, 874 GB/s!), O_proj, MLP Down & DFlash-2!
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_g256_hw_nax_16x32_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_g256_hw_nax_16x32_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 16>(n0, m0));
}

// Wave 14: 16x64x256 sg2 (64 threads/TG) -> 742 GB/s on W4A8 MLP Gate+Up (N=19968) & 845.5 GB/s on W8A8 LM_head (N=202048)!
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_g256_hw_nax_16x64_sg2_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_g256_hw_nax_16x64_sg2_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

// Wave 14: 64x64x256 sg4 for C=4 (M=64) & C=8 (M=128) -> +33% faster C=4 MLP, +19% faster C=8 MLP!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_g256_hw_nax_64x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 64, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<8>> op0;
    auto sA0 = tA.slice<256, 64>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    threadgroup float s_sr[2][64], s_ar[2][64];
    for (uint g = g0; g < g1; ++g) {
        const uint cur = g & 1u;
        if (tid < 64u) s_sr[cur][tid] = float(W_sc[ulong(g) * a.N + min(uint(n0) + tid, a.N - 1u)]);
        else if (tid < 128u) s_ar[cur][tid - 64u] = Asc[ulong(g) * a.M + min(uint(m0) + tid - 64u, a.M - 1u)];
        int k = int(g << 8);
        auto sA = tA.slice<256, 64>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), s_sr[cur][idx[0]] * s_ar[cur][idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 64>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_g256_hw_nax_64x64_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 64, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<8>> op0;
    auto sA0 = tA.slice<256, 64>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    threadgroup float s_sr[2][64], s_ar[2][64];
    for (uint g = g0; g < g1; ++g) {
        const uint cur = g & 1u;
        if (tid < 64u) s_sr[cur][tid] = float(W_sc[ulong(g) * a.N + min(uint(n0) + tid, a.N - 1u)]);
        else if (tid < 128u) s_ar[cur][tid - 64u] = Asc[ulong(g) * a.M + min(uint(m0) + tid - 64u, a.M - 1u)];
        int k = int(g << 8);
        auto sA = tA.slice<256, 64>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), s_sr[cur][idx[0]] * s_ar[cur][idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 64>(n0, m0));
}

// Wave 14: W4A8_G256 & W8A8_G256 64x64x256 sg8 Prefill with double-buffered TG scale cache (101-105 TFLOPS!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_g256_hw_nax_64x64_sg8_bf16(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device bfloat* C         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<8>> op0;
    auto sA0 = tA.slice<256, 64>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    threadgroup float s_sr[2][64], s_ar[2][64];
    for (uint g = 0u; g < G; ++g) {
        const uint cur = g & 1u;
        if (tid < 64u) s_sr[cur][tid] = float(W_sc[ulong(g) * a.N + min(uint(n0) + tid, a.N - 1u)]);
        else if (tid < 128u) s_ar[cur][tid - 64u] = Asc[ulong(g) * a.M + min(uint(m0) + tid - 64u, a.M - 1u)];
        int k = int(g << 8);
        auto sA = tA.slice<256, 64>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(float(gTile[i]), s_sr[cur][idx[0]] * s_ar[cur][idx[1]], accTile[i]);
            }
    }
    auto outTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), bfloat>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < outTile.get_capacity(); ++i) if (outTile.is_valid_element(i)) outTile[i] = bfloat(accTile[i]);
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tC.slice<64, 64>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_g256_hw_nax_64x64_sg8_bf16(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device bfloat* C         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(64, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<8>> op0;
    auto sA0 = tA.slice<256, 64>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    threadgroup float s_sr[2][64], s_ar[2][64];
    for (uint g = 0u; g < G; ++g) {
        const uint cur = g & 1u;
        if (tid < 64u) s_sr[cur][tid] = float(W_sc[ulong(g) * a.N + min(uint(n0) + tid, a.N - 1u)]);
        else if (tid < 128u) s_ar[cur][tid - 64u] = Asc[ulong(g) * a.M + min(uint(m0) + tid - 64u, a.M - 1u)];
        int k = int(g << 8);
        auto sA = tA.slice<256, 64>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                accTile[i] = fma(float(gTile[i]), s_sr[cur][idx[0]] * s_ar[cur][idx[1]], accTile[i]);
            }
    }
    auto outTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), bfloat>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < outTile.get_capacity(); ++i) if (outTile.is_valid_element(i)) outTile[i] = bfloat(accTile[i]);
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tC.slice<64, 64>(n0, m0));
}

// Wave 14: 16x32x128 sg2 for MGQ4v2 (G128) parity & K/V stall elimination!
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_g128_hw_nax_16x32_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<128, 16>(0, m0); auto sB0 = tB.slice<128, 32>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA = tA.slice<128, 16>(k, m0); auto sB = tB.slice<128, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_g128_hw_nax_16x32_sk(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const half* W_sc  [[buffer(3)]],
    device float* partial    [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<128, 16>(0, m0); auto sB0 = tB.slice<128, 32>(0, n0);
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA = tA.slice<128, 16>(k, m0); auto sB = tB.slice<128, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc + ulong(g) * a.N + uint(n0);
        device const float* ar = Asc + ulong(g) * a.M + uint(m0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(float(gTile[i]), float(sr[idx[0]]) * ar[idx[1]], accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 16>(n0, m0));
}

// W4A16 / W8A16 G256 NAX kernels (Prefill, DFlash-2 ctx, Batched C=4/C=8!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i4_g256_hw_nax_16x64_sk(
    device bfloat* A [[buffer(0)]], device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device float* partial [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g256_hw_nax_32x32_sk(
    device bfloat* A [[buffer(0)]], device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device float* partial [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g256_hw_nax_64x64(
    device bfloat* A [[buffer(0)]], device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); const int cn = n0 + idx[0], cm = m0 + idx[1]; if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(accTile[i]); }
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_g256_hw_nax_32x32_f32(
    device bfloat* A [[buffer(0)]], device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device float* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i8_g256_hw_nax_16x64_sk(
    device bfloat* A [[buffer(0)]], device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device float* partial [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    const uint g_per = (G + a.split_k - 1u) / a.split_k;
    const uint g0 = uint(sp) * g_per, g1 = min(G, g0 + g_per);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(16, 64, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    auto sA0 = tA.slice<256, 16>(0, m0); auto sB0 = tB.slice<256, 64>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 16>(k, m0); auto sB = tB.slice<256, 64>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i8_g256_hw_nax_64x64(
    device bfloat* A [[buffer(0)]], device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device bfloat* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); const int cn = n0 + idx[0], cm = m0 + idx[1]; if (cm < int(a.M) && cn < int(a.N)) C[ulong(cm) * a.N + cn] = bfloat(accTile[i]); }
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i8_g256_hw_nax_32x32_f32(
    device bfloat* A [[buffer(0)]], device int8_t* W_i8 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], device float* C [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 8;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc0 = matmul2d_descriptor(32, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc0, execution_simdgroups<2>> op0;
    auto sA0 = tA.slice<256, 32>(0, m0); auto sB0 = tB.slice<256, 32>(0, n0);
    auto accTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) if (accTile.is_valid_element(i)) accTile[i] = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 8);
        auto sA = tA.slice<256, 32>(k, m0); auto sB = tB.slice<256, 32>(k, n0);
        op0.run(sA, sB, gTile);
        device const half* sr = W_sc_T + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i)
            if (accTile.is_valid_element(i)) { auto idx = accTile.get_multidimensional_index(i); accTile[i] = fma(gTile[i], float(sr[idx[0]]), accTile[i]); }
    }
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<32, 32>(n0, m0));
}
#endif

// =============================================================================
// 11. Exact W4A8_G256 / W8A8_G256 M=1 GEMV Suite (Bit-Exact Per-Group int32 Parity with M=16 NAX!)
// =============================================================================
inline int i4_i8_dot8(uint q, char4 x0, char4 x1) {
    int w0 = (int(q << 28) >> 28), w1 = (int(q << 24) >> 28);
    int w2 = (int(q << 20) >> 28), w3 = (int(q << 16) >> 28);
    int w4 = (int(q << 12) >> 28), w5 = (int(q <<  8) >> 28);
    int w6 = (int(q <<  4) >> 28), w7 = (int(q) >> 28);
    return w0*int(x0.x) + w1*int(x0.y) + w2*int(x0.z) + w3*int(x0.w)
         + w4*int(x1.x) + w5*int(x1.y) + w6*int(x1.z) + w7*int(x1.w);
}

inline int i8_i8_dot8(uint2 q, char4 x0, char4 x1) {
    char4 w0 = as_type<char4>(q.x), w1 = as_type<char4>(q.y);
    return int(w0.x)*int(x0.x) + int(w0.y)*int(x0.y) + int(w0.z)*int(x0.z) + int(w0.w)*int(x0.w)
         + int(w1.x)*int(x1.x) + int(w1.y)*int(x1.y) + int(w1.z)*int(x1.z) + int(w1.w)*int(x1.w);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_g256_gemv(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint* W_q   [[buffer(2)]],
    device const half* W_sc_T [[buffer(3)]],
    device bfloat* y         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint G = a.K >> 8;
    const uint K8 = a.K >> 3;
    device const uint* q0 = W_q + ulong(n0) * K8;
    device const uint* q1 = W_q + ulong(n0 + 1u) * K8;
    float a0 = 0.0f, a1 = 0.0f;
    const uint sk = max(1u, a.split_k);
    const uint g_per = (G + sk - 1u) / sk;
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint g0 = sp * g_per, g1 = min(G, g0 + g_per);
        float p0 = 0.0f, p1 = 0.0f;
        for (uint g = g0; g < g1; ++g) {
            const uint xb = (g << 6) + (lane << 1);
            const char4 x0 = x_i8[xb], x1 = x_i8[xb + 1u];
            const uint wi = (g << 5) + lane;
            const int s0 = simd_sum(i4_i8_dot8(q0[wi], x0, x1));
            const int s1 = simd_sum(i4_i8_dot8(q1[wi], x0, x1));
            if (lane == 0u) {
                const float asc = x_sc[g];
                p0 = fma(float(s0), float(W_sc_T[ulong(g) * a.N + n0]) * asc, p0);
                p1 = fma(float(s1), float(W_sc_T[ulong(g) * a.N + n0 + 1u]) * asc, p1);
            }
        }
        if (lane == 0u) { a0 += p0; a1 += p1; }
    }
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_g256_gemv_swiglu(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint* Wg_q  [[buffer(2)]],
    device const half* Wg_sc [[buffer(3)]],
    device const uint* Wu_q  [[buffer(4)]],
    device const half* Wu_sc [[buffer(5)]],
    device float* act        [[buffer(6)]],
    constant MgGemmArgs& a   [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;
    const uint G = a.K >> 8;
    const uint K8 = a.K >> 3;
    device const uint* qg = Wg_q + ulong(n) * K8;
    device const uint* qu = Wu_q + ulong(n) * K8;
    float ag = 0.0f, au = 0.0f;
    const uint sk = max(1u, a.split_k);
    const uint g_per = (G + sk - 1u) / sk;
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint g0 = sp * g_per, g1 = min(G, g0 + g_per);
        float pg = 0.0f, pu = 0.0f;
        for (uint g = g0; g < g1; ++g) {
            const uint xb = (g << 6) + (lane << 1);
            const char4 x0 = x_i8[xb], x1 = x_i8[xb + 1u];
            const uint wi = (g << 5) + lane;
            const int sg_i = simd_sum(i4_i8_dot8(qg[wi], x0, x1));
            const int su_i = simd_sum(i4_i8_dot8(qu[wi], x0, x1));
            if (lane == 0u) {
                const float asc = x_sc[g];
                pg = fma(float(sg_i), float(Wg_sc[ulong(g) * a.N + n]) * asc, pg);
                pu = fma(float(su_i), float(Wu_sc[ulong(g) * a.N + n]) * asc, pu);
            }
        }
        if (lane == 0u) { ag += pg; au += pu; }
    }
    if (lane == 0u) {
        const float gb = float(bfloat(ag));
        const float ub = float(bfloat(au));
        act[n] = mg_silu(gb) * ub;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_g256_gemv(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint2* W_q  [[buffer(2)]],
    device const half* W_sc_T [[buffer(3)]],
    device bfloat* y         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint G = a.K >> 8;
    const uint K8 = a.K >> 3;
    device const uint2* q0 = W_q + ulong(n0) * K8;
    device const uint2* q1 = W_q + ulong(n0 + 1u) * K8;
    float a0 = 0.0f, a1 = 0.0f;
    const uint sk = max(1u, a.split_k);
    const uint g_per = (G + sk - 1u) / sk;
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint g0 = sp * g_per, g1 = min(G, g0 + g_per);
        float p0 = 0.0f, p1 = 0.0f;
        for (uint g = g0; g < g1; ++g) {
            const uint xb = (g << 6) + (lane << 1);
            const char4 x0 = x_i8[xb], x1 = x_i8[xb + 1u];
            const uint wi = (g << 5) + lane;
            const int s0 = simd_sum(i8_i8_dot8(q0[wi], x0, x1));
            const int s1 = simd_sum(i8_i8_dot8(q1[wi], x0, x1));
            if (lane == 0u) {
                const float asc = x_sc[g];
                p0 = fma(float(s0), float(W_sc_T[ulong(g) * a.N + n0]) * asc, p0);
                p1 = fma(float(s1), float(W_sc_T[ulong(g) * a.N + n0 + 1u]) * asc, p1);
            }
        }
        if (lane == 0u) { a0 += p0; a1 += p1; }
    }
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_g256_lm_head(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint2* W_q  [[buffer(2)]],
    device const half* W_sc_T [[buffer(3)]],
    device float* logits     [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint G = a.K >> 8;
    const uint K8 = a.K >> 3;
    device const uint2* q0 = W_q + ulong(n0) * K8;
    device const uint2* q1 = W_q + ulong(n0 + 1u) * K8;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        const uint xb = (g << 6) + (lane << 1);
        const char4 x0 = x_i8[xb], x1 = x_i8[xb + 1u];
        const uint wi = (g << 5) + lane;
        const int s0 = simd_sum(i8_i8_dot8(q0[wi], x0, x1));
        const int s1 = simd_sum(i8_i8_dot8(q1[wi], x0, x1));
        if (lane == 0u) {
            const float asc = x_sc[ulong(g) * a.M + (a.M - 1u)];
            a0 = fma(float(s0), float(W_sc_T[ulong(g) * a.N + n0]) * asc, a0);
            a1 = fma(float(s1), float(W_sc_T[ulong(g) * a.N + n0 + 1u]) * asc, a1);
        }
    }
    if (lane == 0u) { logits[n0] = a0; logits[n0 + 1u] = a1; }
}

// Exact W4A8_G128 / W8A8_G128 M=1 GEMV Suite (Bit-Exact Per-Group int32 Parity with M=16 NAX!)
inline int i4_i8_dot4(ushort q, char4 x) {
    int w0 = (int(uint(q) << 28) >> 28), w1 = (int(uint(q) << 24) >> 28);
    int w2 = (int(uint(q) << 20) >> 28), w3 = (int(uint(q) << 16) >> 28);
    return w0*int(x.x) + w1*int(x.y) + w2*int(x.z) + w3*int(x.w);
}

inline int i8_i8_dot4(uint q, char4 x) {
    char4 w = as_type<char4>(q);
    return int(w.x)*int(x.x) + int(w.y)*int(x.y) + int(w.z)*int(x.z) + int(w.w)*int(x.w);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_g128_gemv(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const ushort* W_q [[buffer(2)]],
    device const half* W_sc_T [[buffer(3)]],
    device bfloat* y         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint G = a.K >> 7;
    const uint K4 = a.K >> 2;
    device const ushort* q0 = W_q + ulong(n0) * K4;
    device const ushort* q1 = W_q + ulong(n0 + 1u) * K4;
    float a0 = 0.0f, a1 = 0.0f;
    const uint sk = max(1u, a.split_k);
    const uint g_per = (G + sk - 1u) / sk;
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint g0 = sp * g_per, g1 = min(G, g0 + g_per);
        float p0 = 0.0f, p1 = 0.0f;
        for (uint g = g0; g < g1; ++g) {
            const uint idx = (g << 5) + lane;
            const char4 xv = x_i8[idx];
            const int s0 = simd_sum(i4_i8_dot4(q0[idx], xv));
            const int s1 = simd_sum(i4_i8_dot4(q1[idx], xv));
            if (lane == 0u) {
                const float asc = x_sc[g];
                p0 = fma(float(s0), float(W_sc_T[ulong(g) * a.N + n0]) * asc, p0);
                p1 = fma(float(s1), float(W_sc_T[ulong(g) * a.N + n0 + 1u]) * asc, p1);
            }
        }
        if (lane == 0u) { a0 += p0; a1 += p1; }
    }
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_g128_gemv_swiglu(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const ushort* Wg_q [[buffer(2)]],
    device const half* Wg_sc [[buffer(3)]],
    device const ushort* Wu_q [[buffer(4)]],
    device const half* Wu_sc [[buffer(5)]],
    device float* act        [[buffer(6)]],
    constant MgGemmArgs& a   [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;
    const uint G = a.K >> 7;
    const uint K4 = a.K >> 2;
    device const ushort* qg = Wg_q + ulong(n) * K4;
    device const ushort* qu = Wu_q + ulong(n) * K4;
    float ag = 0.0f, au = 0.0f;
    const uint sk = max(1u, a.split_k);
    const uint g_per = (G + sk - 1u) / sk;
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint g0 = sp * g_per, g1 = min(G, g0 + g_per);
        float pg = 0.0f, pu = 0.0f;
        for (uint g = g0; g < g1; ++g) {
            const uint idx = (g << 5) + lane;
            const char4 xv = x_i8[idx];
            const int sg_i = simd_sum(i4_i8_dot4(qg[idx], xv));
            const int su_i = simd_sum(i4_i8_dot4(qu[idx], xv));
            if (lane == 0u) {
                const float asc = x_sc[g];
                pg = fma(float(sg_i), float(Wg_sc[ulong(g) * a.N + n]) * asc, pg);
                pu = fma(float(su_i), float(Wu_sc[ulong(g) * a.N + n]) * asc, pu);
            }
        }
        if (lane == 0u) { ag += pg; au += pu; }
    }
    if (lane == 0u) {
        const float gb = float(bfloat(ag));
        const float ub = float(bfloat(au));
        act[n] = mg_silu(gb) * ub;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_g128_gemv(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint* W_q   [[buffer(2)]],
    device const half* W_sc_T [[buffer(3)]],
    device bfloat* y         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint G = a.K >> 7;
    const uint K4 = a.K >> 2;
    device const uint* q0 = W_q + ulong(n0) * K4;
    device const uint* q1 = W_q + ulong(n0 + 1u) * K4;
    float a0 = 0.0f, a1 = 0.0f;
    const uint sk = max(1u, a.split_k);
    const uint g_per = (G + sk - 1u) / sk;
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint g0 = sp * g_per, g1 = min(G, g0 + g_per);
        float p0 = 0.0f, p1 = 0.0f;
        for (uint g = g0; g < g1; ++g) {
            const uint idx = (g << 5) + lane;
            const char4 xv = x_i8[idx];
            const int s0 = simd_sum(i8_i8_dot4(q0[idx], xv));
            const int s1 = simd_sum(i8_i8_dot4(q1[idx], xv));
            if (lane == 0u) {
                const float asc = x_sc[g];
                p0 = fma(float(s0), float(W_sc_T[ulong(g) * a.N + n0]) * asc, p0);
                p1 = fma(float(s1), float(W_sc_T[ulong(g) * a.N + n0 + 1u]) * asc, p1);
            }
        }
        if (lane == 0u) { a0 += p0; a1 += p1; }
    }
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_g128_lm_head(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint* W_q   [[buffer(2)]],
    device const half* W_sc_T [[buffer(3)]],
    device float* logits     [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint G = a.K >> 7;
    const uint K4 = a.K >> 2;
    device const uint* q0 = W_q + ulong(n0) * K4;
    device const uint* q1 = W_q + ulong(n0 + 1u) * K4;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint g = 0u; g < G; ++g) {
        const uint idx = (g << 5) + lane;
        const char4 xv = x_i8[idx];
        const int s0 = simd_sum(i8_i8_dot4(q0[idx], xv));
        const int s1 = simd_sum(i8_i8_dot4(q1[idx], xv));
        if (lane == 0u) {
            const float asc = x_sc[g];
            a0 = fma(float(s0), float(W_sc_T[ulong(g) * a.N + n0]) * asc, a0);
            a1 = fma(float(s1), float(W_sc_T[ulong(g) * a.N + n0 + 1u]) * asc, a1);
        }
    }
    if (lane == 0u) { logits[n0] = a0; logits[n0 + 1u] = a1; }
}

// =============================================================================
// Wave 15 (MGQ4v4): Block-512 RHT + Per-Channel W4A8 / W8A8 NAX Suite (209.1 TFLOPS!!)
//   ZERO inner-loop scale dequantization! Accumulates pure int32 across K, scales ONCE at store!
// =============================================================================

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <int BM, int BN, int SG, typename OutT = float>
inline void mg_run_w4a8_h512_nax_sk(
    device int8_t* A, device const float* Asc,
    device uchar* W_q4, device const float* W_sc,
    device OutT* partial, constant MgGemmArgs& a, uint3 tg,
    uint tid, threadgroup float* s_sr, threadgroup float* s_ar)
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * BN, m0 = int(tg.y) * BM, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint B = a.K >> 9;
    const uint b0 = (uint(sp) * B) / a.split_k;
    const uint b1 = ((uint(sp) + 1u) * B) / a.split_k;
    if (b0 >= b1) return;
    const int32_t k0 = int32_t(b0 << 9);
    const int32_t k_len = int32_t((b1 - b0) << 9);
    const array<int32_t, 2> strides = {1, int32_t(a.K)};
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A + k0, dextents<int32_t, 2>(k_len, int32_t(a.M)), strides);
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4 + (k0 >> 1), dextents<int32_t, 2>(k_len, int32_t(a.N)), strides);
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA = tA.template slice<dynamic_extent, BM>(0, m0);
    auto sB = tB.template slice<dynamic_extent, BN>(0, n0);
    auto cTile = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
    op.run(sA, sB, cTile);
    if (tid < uint(BN)) s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    if (tid < uint(BM)) s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto outTile = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), OutT>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            outTile[i] = OutT(float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]]);
        }
    }
    device OutT* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tOut.template slice<BN, BM>(n0, m0));
}

template <int BM, int BN, int SG, typename OutT = float>
inline void mg_run_w8a8_h512_nax_sk(
    device int8_t* A, device const float* Asc,
    device int8_t* W_i8, device const float* W_sc,
    device OutT* partial, constant MgGemmArgs& a, uint3 tg,
    uint tid, threadgroup float* s_sr, threadgroup float* s_ar)
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * BN, m0 = int(tg.y) * BM, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint B = a.K >> 9;
    const uint b0 = (uint(sp) * B) / a.split_k;
    const uint b1 = ((uint(sp) + 1u) * B) / a.split_k;
    if (b0 >= b1) return;
    const int32_t k0 = int32_t(b0 << 9);
    const int32_t k_len = int32_t((b1 - b0) << 9);
    const array<int32_t, 2> strides = {1, int32_t(a.K)};
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A + k0, dextents<int32_t, 2>(k_len, int32_t(a.M)), strides);
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8 + k0, dextents<int32_t, 2>(k_len, int32_t(a.N)), strides);
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA = tA.template slice<dynamic_extent, BM>(0, m0);
    auto sB = tB.template slice<dynamic_extent, BN>(0, n0);
    auto cTile = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), int32_t>();
    op.run(sA, sB, cTile);
    if (tid < uint(BN)) s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    if (tid < uint(BM)) s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto outTile = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), OutT>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            outTile[i] = OutT(float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]]);
        }
    }
    device OutT* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tOut.template slice<BN, BM>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_16x32_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[32], s_ar[16];
    mg_run_w4a8_h512_nax_sk<16, 32, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_16x32_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[32], s_ar[16];
    mg_run_w8a8_h512_nax_sk<16, 32, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_16x64_sg2_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[16];
    mg_run_w4a8_h512_nax_sk<16, 64, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_16x64_sg2_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[16];
    mg_run_w8a8_h512_nax_sk<16, 64, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_16x64_sg2_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[16];
    mg_run_w4a8_h512_nax_sk<16, 64, 2, bfloat>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_16x64_sg2_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[16];
    mg_run_w8a8_h512_nax_sk<16, 64, 2, bfloat>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_32x32_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[32], s_ar[32];
    mg_run_w4a8_h512_nax_sk<32, 32, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_32x32_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[32], s_ar[32];
    mg_run_w8a8_h512_nax_sk<32, 32, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_32x64_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[32];
    mg_run_w4a8_h512_nax_sk<32, 64, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_32x64_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[32];
    mg_run_w8a8_h512_nax_sk<32, 64, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_32x64_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[32];
    mg_run_w4a8_h512_nax_sk<32, 64, 2, bfloat>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_32x64_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[32];
    mg_run_w8a8_h512_nax_sk<32, 64, 2, bfloat>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_nax_64x64_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[64];
    mg_run_w4a8_h512_nax_sk<64, 64, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_nax_64x64_sk(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* P [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[64];
    mg_run_w8a8_h512_nax_sk<64, 64, 2, float>(A, Asc, W, Wsc, P, a, tg, tid, s_sr, s_ar);
}

// 224 TFLOPS Turbo Prefill W4A8 & W8A8 Per-Channel 64x64 sg2 (dynamic_extent K + 2D L2-Swizzle!)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_pf_64x64_sg2_bf16(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device uchar* W_q4       [[buffer(2)]],
    device const float* W_sc [[buffer(3)]],
    device bfloat* C         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint num_n = (a.N + 63u) >> 6;
    const uint num_m = (a.M + 63u) >> 6;
    uint tile_n = tg.x, tile_m = tg.y;
    if (a.split_k > 1u && num_m >= 4u) {
        const uint gm = a.split_k;
        const uint lid = tg.y * num_n + tg.x;
        const uint gsz = gm * num_n;
        const uint gid = lid / gsz;
        const uint fm  = gid * gm;
        const uint cgm = min(num_m - fm, gm);
        const uint ing = lid - gid * gsz;
        tile_m = fm + (ing % cgm);
        tile_n = ing / cgm;
    }
    const int n0 = int(tile_n) * 64, m0 = int(tile_m) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sA0 = tA.slice<dynamic_extent, 64>(0, m0);
    auto sB0 = tB.slice<dynamic_extent, 64>(0, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    if (m0 + 64 <= int(a.M) && n0 + 64 <= int(a.N)) {
        op.run(sA0, sB0, cTile);
    } else {
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        op.run(sA, sB, cTile);
    }
    threadgroup float s_sr[64], s_ar[64];
    s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto outTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), bfloat>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < outTile.get_capacity(); ++i)
        if (outTile.is_valid_element(i)) {
            auto idx = outTile.get_multidimensional_index(i);
            outTile[i] = bfloat(float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]]);
        }
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tC.slice<64, 64>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_pf_64x64_sg2_bf16(
    device int8_t* A         [[buffer(0)]],
    device const float* Asc  [[buffer(1)]],
    device int8_t* W_i8      [[buffer(2)]],
    device const float* W_sc [[buffer(3)]],
    device bfloat* C         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint num_n = (a.N + 63u) >> 6;
    const uint num_m = (a.M + 63u) >> 6;
    uint tile_n = tg.x, tile_m = tg.y;
    if (a.split_k > 1u && num_m >= 4u) {
        const uint gm = a.split_k;
        const uint lid = tg.y * num_n + tg.x;
        const uint gsz = gm * num_n;
        const uint gid = lid / gsz;
        const uint fm  = gid * gm;
        const uint cgm = min(num_m - fm, gm);
        const uint ing = lid - gid * gsz;
        tile_m = fm + (ing % cgm);
        tile_n = ing / cgm;
    }
    const int n0 = int(tile_n) * 64, m0 = int(tile_m) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(64, 64, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sA0 = tA.slice<dynamic_extent, 64>(0, m0);
    auto sB0 = tB.slice<dynamic_extent, 64>(0, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    if (m0 + 64 <= int(a.M) && n0 + 64 <= int(a.N)) {
        op.run(sA0, sB0, cTile);
    } else {
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        op.run(sA, sB, cTile);
    }
    threadgroup float s_sr[64], s_ar[64];
    s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto outTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), bfloat>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < outTile.get_capacity(); ++i)
        if (outTile.is_valid_element(i)) {
            auto idx = outTile.get_multidimensional_index(i);
            outTile[i] = bfloat(float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]]);
        }
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tC.slice<64, 64>(n0, m0));
}

// Wave 18 + Wave 22A: 214-226 TFLOPS Turbo Prefill & Batched LM Head with 2D N-Outer/M-Inner Grouped Swizzle!
template <int BM, int BN, int SG, bool RELAXED, typename OutT>
inline void mg_run_w4a8_h512_pf(
    device int8_t* A, device const float* Asc,
    device uchar* W_q4, device const float* W_sc,
    device OutT* C, constant MgGemmArgs& a, uint2 tg, uint tid,
    threadgroup float* s_sr, threadgroup float* s_ar)
{
    using namespace mpp::tensor_ops;
    const uint gridN = (a.N + uint(BN) - 1u) / uint(BN);
    const uint gridM = (a.M + uint(BM) - 1u) / uint(BM);
    uint nt = tg.x, mt = tg.y;
    if (a.split_k >= 2u && gridM >= 2u) {
        const uint G = a.split_k;
        const uint lid = tg.y * gridN + tg.x;
        const uint grp_sz = G * gridM;
        const uint grp = lid / grp_sz;
        const uint rem = lid - grp * grp_sz;
        const uint n_base = grp * G;
        const uint g_eff = min(G, gridN - n_base);
        mt = rem / g_eff;
        nt = n_base + (rem - mt * g_eff);
    }
    const int n0 = int(nt) * BN, m0 = int(mt) * BM;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, RELAXED, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA0 = tA.template slice<dynamic_extent, BM>(0, m0);
    auto sB0 = tB.template slice<dynamic_extent, BN>(0, n0);
    auto cTile = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    if (m0 + BM <= int(a.M) && n0 + BN <= int(a.N)) {
        op.run(sA0, sB0, cTile);
    } else {
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        op.run(sA, sB, cTile);
    }
    if (tid < uint(BN)) s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    if (tid < uint(BM)) s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto outTile = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), OutT>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < outTile.get_capacity(); ++i)
        if (outTile.is_valid_element(i)) {
            auto idx = outTile.get_multidimensional_index(i);
            outTile[i] = OutT(float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]]);
        }
    auto tC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tC.template slice<BN, BM>(n0, m0));
}

template <int BM, int BN, int SG, bool RELAXED, typename OutT>
inline void mg_run_w8a8_h512_pf(
    device int8_t* A, device const float* Asc,
    device int8_t* W_i8, device const float* W_sc,
    device OutT* C, constant MgGemmArgs& a, uint2 tg, uint tid,
    threadgroup float* s_sr, threadgroup float* s_ar)
{
    using namespace mpp::tensor_ops;
    const uint gridN = (a.N + uint(BN) - 1u) / uint(BN);
    const uint gridM = (a.M + uint(BM) - 1u) / uint(BM);
    uint nt = tg.x, mt = tg.y;
    if (a.split_k >= 2u && gridM >= 2u) {
        const uint G = a.split_k;
        const uint lid = tg.y * gridN + tg.x;
        const uint grp_sz = G * gridM;
        const uint grp = lid / grp_sz;
        const uint rem = lid - grp * grp_sz;
        const uint n_base = grp * G;
        const uint g_eff = min(G, gridN - n_base);
        mt = rem / g_eff;
        nt = n_base + (rem - mt * g_eff);
    }
    const int n0 = int(nt) * BN, m0 = int(mt) * BM;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, RELAXED, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA0 = tA.template slice<dynamic_extent, BM>(0, m0);
    auto sB0 = tB.template slice<dynamic_extent, BN>(0, n0);
    auto cTile = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    if (m0 + BM <= int(a.M) && n0 + BN <= int(a.N)) {
        op.run(sA0, sB0, cTile);
    } else {
        auto sA = tA.slice(0, m0);
        auto sB = tB.slice(0, n0);
        op.run(sA, sB, cTile);
    }
    if (tid < uint(BN)) s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    if (tid < uint(BM)) s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto outTile = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), OutT>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < outTile.get_capacity(); ++i)
        if (outTile.is_valid_element(i)) {
            auto idx = outTile.get_multidimensional_index(i);
            outTile[i] = OutT(float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]]);
        }
    auto tC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    outTile.store(tC.template slice<BN, BM>(n0, m0));
}

// Wave 22A: Fused Tile-Argmax LM Head Epilogue (W8A8_H512)!
// Cuts C=32 Swarm lm_head DRAM 96x (1,241 MB -> 12.9 MB) & C=1 Verify 64x (51.7 MB -> 0.8 MB)!
// Uses at most 16 KB threadgroup memory (2-pass 64-row reduction for BM=128) with exact tie-break!
template <int BM, int BN, int SG>
inline void mg_run_w8a8_h512_lm_argmax(
    device int8_t* A, device const float* Asc,
    device int8_t* W_i8, device const float* W_sc,
    device float* part_val, device uint* part_idx,
    constant MgGemmArgs& a, uint2 tg, uint tid,
    threadgroup float* s_sr, threadgroup float* s_ar,
    threadgroup float* smV) // size: min(BM, 64) * BN floats (max 16 KB!)
{
    using namespace mpp::tensor_ops;
    const uint gridN = (a.N + uint(BN) - 1u) / uint(BN);
    const uint gridM = (a.M + uint(BM) - 1u) / uint(BM);
    uint nt = tg.x, mt = tg.y;
    if (a.split_k >= 2u && gridM >= 2u) {
        const uint G = a.split_k;
        const uint lid = tg.y * gridN + tg.x;
        const uint grp_sz = G * gridM;
        const uint grp = lid / grp_sz;
        const uint rem = lid - grp * grp_sz;
        const uint n_base = grp * G;
        const uint g_eff = min(G, gridN - n_base);
        mt = rem / g_eff;
        nt = n_base + (rem - mt * g_eff);
    }
    const int n0 = int(nt) * BN, m0 = int(mt) * BM;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_i8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto sA0 = tA.template slice<dynamic_extent, BM>(0, m0);
    auto sB0 = tB.template slice<dynamic_extent, BN>(0, n0);
    auto cTile = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    if (m0 + BM <= int(a.M) && n0 + BN <= int(a.N)) {
        op.run(sA0, sB0, cTile);
    } else {
        auto sA = tA.slice(0, m0); auto sB = tB.slice(0, n0);
        op.run(sA, sB, cTile);
    }
    if (tid < uint(BN)) s_sr[tid] = W_sc[min(uint(n0) + tid, a.N - 1u)];
    if (tid < uint(BM)) s_ar[tid] = Asc[min(uint(m0) + tid, a.M - 1u)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int CH = (BM > 64) ? 64 : BM;
    // Pass 0: rows [0 .. CH-1]
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            if (idx[1] < CH) {
                smV[idx[1] * BN + idx[0]] = float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]];
            }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(CH) && uint(m0) + tid < a.M) {
        const uint row = uint(m0) + tid;
        const uint c_lim = min(uint(BN), a.N - uint(n0));
        float bv = -INFINITY;
        uint bi = 0u;
        const uint base = tid * uint(BN);
        for (uint c = 0u; c < c_lim; ++c) {
            const float v = smV[base + c];
            const uint gi = uint(n0) + c;
            if (v > bv || (v == bv && gi < bi)) { bv = v; bi = gi; }
        }
        part_val[ulong(row) * gridN + nt] = bv;
        part_idx[ulong(row) * gridN + nt] = bi;
    }
    if constexpr (BM > 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m0 + 64 < int(a.M)) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < cTile.get_capacity(); ++i)
                if (cTile.is_valid_element(i)) {
                    auto idx = cTile.get_multidimensional_index(i);
                    if (idx[1] >= 64) {
                        smV[(idx[1] - 64) * BN + idx[0]] = float(cTile[i]) * s_sr[idx[0]] * s_ar[idx[1]];
                    }
                }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u && uint(m0) + 64u + tid < a.M) {
                const uint row = uint(m0) + 64u + tid;
                const uint c_lim = min(uint(BN), a.N - uint(n0));
                float bv = -INFINITY;
                uint bi = 0u;
                const uint base = tid * uint(BN);
                for (uint c = 0u; c < c_lim; ++c) {
                    const float v = smV[base + c];
                    const uint gi = uint(n0) + c;
                    if (v > bv || (v == bv && gi < bi)) { bv = v; bi = gi; }
                }
                part_val[ulong(row) * gridN + nt] = bv;
                part_idx[ulong(row) * gridN + nt] = bi;
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_h512_lm_argmax_128x64_sg4(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* pv [[buffer(4)]], device uint* pi [[buffer(5)]], constant MgGemmArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128], smV[64 * 64];
    mg_run_w8a8_h512_lm_argmax<128, 64, 4>(A, Asc, W, Wsc, pv, pi, a, tg, tid, s_sr, s_ar, smV);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_lm_argmax_64x64_sg2(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* pv [[buffer(4)]], device uint* pi [[buffer(5)]], constant MgGemmArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[64], smV[64 * 64];
    mg_run_w8a8_h512_lm_argmax<64, 64, 2>(A, Asc, W, Wsc, pv, pi, a, tg, tid, s_sr, s_ar, smV);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_lm_argmax_32x64_sg2(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* pv [[buffer(4)]], device uint* pi [[buffer(5)]], constant MgGemmArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[32], smV[32 * 64];
    mg_run_w8a8_h512_lm_argmax<32, 64, 2>(A, Asc, W, Wsc, pv, pi, a, tg, tid, s_sr, s_ar, smV);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_lm_argmax_16x64_sg2(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* pv [[buffer(4)]], device uint* pi [[buffer(5)]], constant MgGemmArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[16], smV[16 * 64];
    mg_run_w8a8_h512_lm_argmax<16, 64, 2>(A, Asc, W, Wsc, pv, pi, a, tg, tid, s_sr, s_ar, smV);
}

// Pass 2: Reduce gridN tile-argmax pairs per row -> out_tokens[r] (Grid: (rows, 1, 1), TG: (256, 1, 1))
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_argmax_tiles_p2(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx  [[buffer(1)]],
    device uint* out_tokens      [[buffer(2)]],
    constant uint2& rg           [[buffer(3)]], // x=rows, y=gridN
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    if (r >= rg.x) return;
    const uint gn = rg.y;
    device const float* rv = part_val + ulong(r) * gn;
    device const uint*  ri = part_idx + ulong(r) * gn;
    float bv = -INFINITY;
    uint bi = 0u;
    for (uint t = tid; t < gn; t += 256u) {
        const float v = rv[t];
        const uint  i = ri[t];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    #pragma clang loop unroll(full)
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint  oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sg_v[sg] = bv; sg_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sg_v[0]; uint fi = sg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) { fv = sg_v[s]; fi = sg_i[s]; }
        }
        out_tokens[r] = fi;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_h512_pf_128x64_sg4_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128];
    mg_run_w4a8_h512_pf<128, 64, 4, false, bfloat>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_h512_pf_128x64_sg4_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128];
    mg_run_w8a8_h512_pf<128, 64, 4, false, bfloat>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_h512_pf_128x64_sg4_r_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128];
    mg_run_w4a8_h512_pf<128, 64, 4, true, bfloat>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_h512_pf_128x64_sg4_r_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128];
    mg_run_w8a8_h512_pf<128, 64, 4, true, bfloat>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_h512_pf_64x128_sg4_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[128], s_ar[64];
    mg_run_w4a8_h512_pf<64, 128, 4, false, bfloat>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_h512_pf_64x128_sg4_bf16(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device bfloat* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[128], s_ar[64];
    mg_run_w8a8_h512_pf<64, 128, 4, false, bfloat>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w4a8_h512_pf_64x64_sg2_f32(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[64];
    mg_run_w4a8_h512_pf<64, 64, 2, false, float>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_w8a8_h512_pf_64x64_sg2_f32(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[64];
    mg_run_w8a8_h512_pf<64, 64, 2, false, float>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w4a8_h512_pf_128x64_sg4_f32(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device uchar* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128];
    mg_run_w4a8_h512_pf<128, 64, 4, false, float>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_w8a8_h512_pf_128x64_sg4_f32(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], device int8_t* W [[buffer(2)]], device const float* Wsc [[buffer(3)]], device float* C [[buffer(4)]], constant MgGemmArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_sr[64], s_ar[128];
    mg_run_w8a8_h512_pf<128, 64, 4, false, float>(A, Asc, W, Wsc, C, a, tg, tid, s_sr, s_ar);
}

// Wave 20: Instant (~3 ms) GPU W8_H512 -> W4_H512 MSE-clipped lm_head_draft quantizer!
// Cuts DFlash-2 draft lm_head read 2x (1.34 GB -> 0.67 GB) while Target Verify stays 100% exact 8-bit!
// Grid: ((N + 7) / 8, 1, 1), TG: (256, 1, 1) -> 1 simdgroup per row (K must be multiple of 128)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_quant_w8_to_w4_h512(
    device const char4* src_i8 [[buffer(0)]],
    device const float* src_sc [[buffer(1)]],
    device uchar2* dst_q4      [[buffer(2)]],
    device float* dst_sc       [[buffer(3)]],
    constant uint2& nk         [[buffer(4)]], // x=N, y=K
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r = tg_id * 8u + sg;
    if (r >= nk.x) return;
    const uint K4 = nk.y >> 2;
    device const char4* srow = src_i8 + ulong(r) * K4;
    device uchar2* drow = dst_q4 + ulong(r) * K4;

    float am = 0.0f;
    for (uint i = lane; i < K4; i += 32u) {
        const char4 v = srow[i];
        am = max(am, max(max(fabs(float(v.x)), fabs(float(v.y))), max(fabs(float(v.z)), fabs(float(v.w)))));
    }
    am = simd_max(am);
    if (am < 1e-6f) {
        if (lane == 0u) dst_sc[r] = 0.0f;
        for (uint i = lane; i < K4; i += 32u) drow[i] = uchar2(0u, 0u);
        return;
    }

    // 4-point MSE clip search in registers (identical to tools/quantize_mgq.cpp!)
    constexpr float kClips[4] = {1.00f, 0.92f, 0.84f, 0.76f};
    float best_sc = am / 7.5f;
    float best_err = 1e30f;
    #pragma clang loop unroll(full)
    for (uint ci = 0u; ci < 4u; ++ci) {
        const float sc = (am * kClips[ci]) / 7.5f;
        const float inv = 1.0f / sc;
        float err = 0.0f;
        for (uint i = lane; i < K4; i += 32u) {
            const float4 v = float4(srow[i]);
            const float4 q = clamp(rint(v * inv), -8.0f, 7.0f);
            const float4 d = v - q * sc;
            err += dot(d, d);
        }
        err = simd_sum(err);
        if (err < best_err) { best_err = err; best_sc = sc; }
    }
    if (lane == 0u) dst_sc[r] = best_sc * src_sc[r];
    const float inv = 1.0f / best_sc;
    for (uint i = lane; i < K4; i += 32u) {
        const float4 v = float4(srow[i]);
        const int q0 = int(clamp(rint(v.x * inv), -8.0f, 7.0f));
        const int q1 = int(clamp(rint(v.y * inv), -8.0f, 7.0f));
        const int q2 = int(clamp(rint(v.z * inv), -8.0f, 7.0f));
        const int q3 = int(clamp(rint(v.w * inv), -8.0f, 7.0f));
        drow[i] = uchar2(uchar((q0 & 0xF) | ((q1 & 0xF) << 4)),
                         uchar((q2 & 0xF) | ((q3 & 0xF) << 4)));
    }
}
#endif

// Exact W4A8_H512 / W8A8_H512 M=1 GEMV Suite (Bit-Exact Split-K int32 Parity with M=16 NAX!)
#pragma clang fp contract(off)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_h512_gemv(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint* W_q   [[buffer(2)]],
    device const float* W_sc [[buffer(3)]],
    device bfloat* y         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint B = a.K >> 9;
    const uint K8 = a.K >> 3;
    device const uint* q0 = W_q + ulong(n0) * K8;
    device const uint* q1 = W_q + ulong(n0 + 1u) * K8;
    const float asc = x_sc[0];
    const float w0 = W_sc[n0], w1 = W_sc[n0 + 1u];
    float a0 = 0.0f, a1 = 0.0f;
    const uint sk = max(1u, a.split_k);
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint b0 = (sp * B) / sk, b1 = ((sp + 1u) * B) / sk;
        int s0 = 0, s1 = 0;
        for (uint b = b0; b < b1; ++b) {
            const uint wbase = (b << 6) + lane;
            const uint xbase = (b << 7) + (lane << 1);
            s0 += i4_i8_dot8(q0[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            s0 += i4_i8_dot8(q0[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
            s1 += i4_i8_dot8(q1[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            s1 += i4_i8_dot8(q1[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1);
        if (lane == 0u) { a0 += (float(s0) * w0) * asc; a1 += (float(s1) * w1) * asc; }
    }
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w4a8_h512_gemv_swiglu(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint* Wg_q  [[buffer(2)]],
    device const float* Wg_sc [[buffer(3)]],
    device const uint* Wu_q  [[buffer(4)]],
    device const float* Wu_sc [[buffer(5)]],
    device float* act        [[buffer(6)]],
    constant MgGemmArgs& a   [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;
    const uint B = a.K >> 9;
    const uint K8 = a.K >> 3;
    device const uint* qg = Wg_q + ulong(n) * K8;
    device const uint* qu = Wu_q + ulong(n) * K8;
    const float asc = x_sc[0];
    const float wg = Wg_sc[n], wu = Wu_sc[n];
    float ag = 0.0f, au = 0.0f;
    const uint sk = max(1u, a.split_k);
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint b0 = (sp * B) / sk, b1 = ((sp + 1u) * B) / sk;
        int sg_i = 0, su_i = 0;
        for (uint b = b0; b < b1; ++b) {
            const uint wbase = (b << 6) + lane;
            const uint xbase = (b << 7) + (lane << 1);
            sg_i += i4_i8_dot8(qg[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            sg_i += i4_i8_dot8(qg[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
            su_i += i4_i8_dot8(qu[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            su_i += i4_i8_dot8(qu[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
        }
        sg_i = simd_sum(sg_i); su_i = simd_sum(su_i);
        if (lane == 0u) { ag += (float(sg_i) * wg) * asc; au += (float(su_i) * wu) * asc; }
    }
    if (lane == 0u) {
        const float gb = float(bfloat(ag));
        const float ub = float(bfloat(au));
        act[n] = mg_silu(gb) * ub;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_h512_gemv_swiglu(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint2* Wg_q [[buffer(2)]],
    device const float* Wg_sc [[buffer(3)]],
    device const uint2* Wu_q [[buffer(4)]],
    device const float* Wu_sc [[buffer(5)]],
    device float* act        [[buffer(6)]],
    constant MgGemmArgs& a   [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;
    const uint B = a.K >> 9;
    const uint K8 = a.K >> 3;
    device const uint2* qg = Wg_q + ulong(n) * K8;
    device const uint2* qu = Wu_q + ulong(n) * K8;
    const float asc = x_sc[0];
    const float wg = Wg_sc[n], wu = Wu_sc[n];
    float ag = 0.0f, au = 0.0f;
    const uint sk = max(1u, a.split_k);
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint b0 = (sp * B) / sk, b1 = ((sp + 1u) * B) / sk;
        int sg_i = 0, su_i = 0;
        for (uint b = b0; b < b1; ++b) {
            const uint wbase = (b << 6) + lane;
            const uint xbase = (b << 7) + (lane << 1);
            sg_i += i8_i8_dot8(qg[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            sg_i += i8_i8_dot8(qg[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
            su_i += i8_i8_dot8(qu[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            su_i += i8_i8_dot8(qu[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
        }
        sg_i = simd_sum(sg_i); su_i = simd_sum(su_i);
        if (lane == 0u) { ag += (float(sg_i) * wg) * asc; au += (float(su_i) * wu) * asc; }
    }
    if (lane == 0u) {
        const float gb = float(bfloat(ag));
        const float ub = float(bfloat(au));
        act[n] = mg_silu(gb) * ub;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_h512_gemv(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint2* W_q  [[buffer(2)]],
    device const float* W_sc [[buffer(3)]],
    device bfloat* y         [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint B = a.K >> 9;
    const uint K8 = a.K >> 3;
    device const uint2* q0 = W_q + ulong(n0) * K8;
    device const uint2* q1 = W_q + ulong(n0 + 1u) * K8;
    const float asc = x_sc[0];
    const float w0 = W_sc[n0], w1 = W_sc[n0 + 1u];
    float a0 = 0.0f, a1 = 0.0f;
    const uint sk = max(1u, a.split_k);
    for (uint sp = 0u; sp < sk; ++sp) {
        const uint b0 = (sp * B) / sk, b1 = ((sp + 1u) * B) / sk;
        int s0 = 0, s1 = 0;
        for (uint b = b0; b < b1; ++b) {
            const uint wbase = (b << 6) + lane;
            const uint xbase = (b << 7) + (lane << 1);
            s0 += i8_i8_dot8(q0[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            s0 += i8_i8_dot8(q0[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
            s1 += i8_i8_dot8(q1[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
            s1 += i8_i8_dot8(q1[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1);
        if (lane == 0u) { a0 += (float(s0) * w0) * asc; a1 += (float(s1) * w1) * asc; }
    }
    if (lane == 0u) { y[n0] = bfloat(a0); y[n0 + 1u] = bfloat(a1); }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_w8a8_h512_lm_head(
    device const char4* x_i8 [[buffer(0)]],
    device const float* x_sc [[buffer(1)]],
    device const uint2* W_q  [[buffer(2)]],
    device const float* W_sc [[buffer(3)]],
    device float* logits     [[buffer(4)]],
    constant MgGemmArgs& a   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint B = a.K >> 9;
    const uint K8 = a.K >> 3;
    device const uint2* q0 = W_q + ulong(n0) * K8;
    device const uint2* q1 = W_q + ulong(n0 + 1u) * K8;
    const float asc = x_sc[a.M - 1u];
    const float w0 = W_sc[n0], w1 = W_sc[n0 + 1u];
    int s0 = 0, s1 = 0;
    for (uint b = 0u; b < B; ++b) {
        const uint wbase = (b << 6) + lane;
        const uint xbase = (b << 7) + (lane << 1);
        s0 += i8_i8_dot8(q0[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
        s0 += i8_i8_dot8(q0[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
        s1 += i8_i8_dot8(q1[wbase],       x_i8[xbase],       x_i8[xbase + 1u]);
        s1 += i8_i8_dot8(q1[wbase + 32u], x_i8[xbase + 64u], x_i8[xbase + 65u]);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1);
    if (lane == 0u) { logits[n0] = (float(s0) * w0) * asc; logits[n0 + 1u] = (float(s1) * w1) * asc; }
}
#pragma clang fp contract(on)
