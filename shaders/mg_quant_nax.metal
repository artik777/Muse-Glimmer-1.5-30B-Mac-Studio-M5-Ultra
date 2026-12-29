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
#endif
