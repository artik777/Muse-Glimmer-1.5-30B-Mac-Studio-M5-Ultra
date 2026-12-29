// Muse Glimmer 1.5 Metal 4 NAX BF16 GEMM (prefill/verify) & coalesced BF16 GEMV (M=1 decode)
#include "mg_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// -----------------------------------------------------------------------------
// 1. Ultra-fast BF16 GEMV for M=1: y[N] = W[N, K] * x[K]
//    4 simdgroups (128 threads) per TG; each simdgroup computes 2 output rows (8 rows/TG)
//    sharing x[K] across rows in registers for ~900+ GB/s bandwidth utilization.
// -----------------------------------------------------------------------------
inline float dot_u2_pair(uint2 xa, uint2 xb, uint2 wa, uint2 wb) {
    float4 x0 = float4(float2(as_type<bfloat2>(xa.x)), float2(as_type<bfloat2>(xa.y)));
    float4 x1 = float4(float2(as_type<bfloat2>(xb.x)), float2(as_type<bfloat2>(xb.y)));
    float4 w0 = float4(float2(as_type<bfloat2>(wa.x)), float2(as_type<bfloat2>(wa.y)));
    float4 w1 = float4(float2(as_type<bfloat2>(wb.x)), float2(as_type<bfloat2>(wb.y)));
    return dot(x0, w0) + dot(x1, w1);
}

// -----------------------------------------------------------------------------
// 1. High-MLP BF16 GEMV for M=1: 256 threads/TG (8 sg x 2 rows = 16 rows/TG),
//    4x K-unrolled (32 bf16 = 64B/lane/iter), 8-byte aligned safe for all safetensors!
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_bf16_gemv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant MgGemmArgs& a [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K8 = a.K >> 3;
    device const uint2* x4 = reinterpret_cast<device const uint2*>(x);
    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(n0) * a.K);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(n0 + 1u) * a.K);

    float a0 = 0.0f, a1 = 0.0f;
    uint k = lane;
    for (; k + 96u < K8; k += 128u) {
        uint k0 = k << 1, k1 = (k + 32u) << 1, k2 = (k + 64u) << 1, k3 = (k + 96u) << 1;
        uint2 x0a = x4[k0], x0b = x4[k0+1u], x1a = x4[k1], x1b = x4[k1+1u];
        uint2 x2a = x4[k2], x2b = x4[k2+1u], x3a = x4[k3], x3b = x4[k3+1u];
        a0 += dot_u2_pair(x0a, x0b, w0[k0], w0[k0+1u]) + dot_u2_pair(x1a, x1b, w0[k1], w0[k1+1u])
            + dot_u2_pair(x2a, x2b, w0[k2], w0[k2+1u]) + dot_u2_pair(x3a, x3b, w0[k3], w0[k3+1u]);
        a1 += dot_u2_pair(x0a, x0b, w1[k0], w1[k0+1u]) + dot_u2_pair(x1a, x1b, w1[k1], w1[k1+1u])
            + dot_u2_pair(x2a, x2b, w1[k2], w1[k2+1u]) + dot_u2_pair(x3a, x3b, w1[k3], w1[k3+1u]);
    }
    for (; k < K8; k += 32u) {
        uint k0 = k << 1;
        uint2 x0a = x4[k0], x0b = x4[k0+1u];
        a0 += dot_u2_pair(x0a, x0b, w0[k0], w0[k0+1u]);
        a1 += dot_u2_pair(x0a, x0b, w1[k0], w1[k0+1u]);
    }

    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        y[n0] = bfloat(a0);
        y[n0 + 1u] = bfloat(a1);
    }
}

// -----------------------------------------------------------------------------
// 2. High-MLP Fused BF16 Gate+Up+SwiGLU GEMV for M=1 (256 threads/TG = 8 rows/TG, 4x K-unrolled)
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_bf16_gemv_swiglu(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* W_gate [[buffer(1)]],
    device const bfloat* W_up [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant MgGemmArgs& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;

    const uint K8 = a.K >> 3;
    device const uint2* x4 = reinterpret_cast<device const uint2*>(x);
    device const uint2* wg = reinterpret_cast<device const uint2*>(W_gate + ulong(n) * a.K);
    device const uint2* wu = reinterpret_cast<device const uint2*>(W_up + ulong(n) * a.K);

    float ag = 0.0f, au = 0.0f;
    uint k = lane;
    for (; k + 96u < K8; k += 128u) {
        uint k0 = k << 1, k1 = (k + 32u) << 1, k2 = (k + 64u) << 1, k3 = (k + 96u) << 1;
        uint2 x0a = x4[k0], x0b = x4[k0+1u], x1a = x4[k1], x1b = x4[k1+1u];
        uint2 x2a = x4[k2], x2b = x4[k2+1u], x3a = x4[k3], x3b = x4[k3+1u];
        ag += dot_u2_pair(x0a, x0b, wg[k0], wg[k0+1u]) + dot_u2_pair(x1a, x1b, wg[k1], wg[k1+1u])
            + dot_u2_pair(x2a, x2b, wg[k2], wg[k2+1u]) + dot_u2_pair(x3a, x3b, wg[k3], wg[k3+1u]);
        au += dot_u2_pair(x0a, x0b, wu[k0], wu[k0+1u]) + dot_u2_pair(x1a, x1b, wu[k1], wu[k1+1u])
            + dot_u2_pair(x2a, x2b, wu[k2], wu[k2+1u]) + dot_u2_pair(x3a, x3b, wu[k3], wu[k3+1u]);
    }
    for (; k < K8; k += 32u) {
        uint k0 = k << 1;
        uint2 x0a = x4[k0], x0b = x4[k0+1u];
        ag += dot_u2_pair(x0a, x0b, wg[k0], wg[k0+1u]);
        au += dot_u2_pair(x0a, x0b, wu[k0], wu[k0+1u]);
    }

    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) {
        act[n] = bfloat(mg_silu(float(bfloat(ag))) * float(bfloat(au)));
    }
}

// -----------------------------------------------------------------------------
// 3. High-MLP BF16 LM-Head GEMV (M=1 -> float logits[vocab], 256 threads/TG)
// -----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_bf16_lm_head_gemv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant MgGemmArgs& a [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tg_id * 16u + sg * 2u;
    if (n0 >= a.N) return;

    const uint K8 = a.K >> 3;
    device const uint2* x4 = reinterpret_cast<device const uint2*>(x);
    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(n0) * a.K);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(n0 + 1u) * a.K);

    float a0 = 0.0f, a1 = 0.0f;
    uint k = lane;
    for (; k + 96u < K8; k += 128u) {
        uint k0 = k << 1, k1 = (k + 32u) << 1, k2 = (k + 64u) << 1, k3 = (k + 96u) << 1;
        uint2 x0a = x4[k0], x0b = x4[k0+1u], x1a = x4[k1], x1b = x4[k1+1u];
        uint2 x2a = x4[k2], x2b = x4[k2+1u], x3a = x4[k3], x3b = x4[k3+1u];
        a0 += dot_u2_pair(x0a, x0b, w0[k0], w0[k0+1u]) + dot_u2_pair(x1a, x1b, w0[k1], w0[k1+1u])
            + dot_u2_pair(x2a, x2b, w0[k2], w0[k2+1u]) + dot_u2_pair(x3a, x3b, w0[k3], w0[k3+1u]);
        a1 += dot_u2_pair(x0a, x0b, w1[k0], w1[k0+1u]) + dot_u2_pair(x1a, x1b, w1[k1], w1[k1+1u])
            + dot_u2_pair(x2a, x2b, w1[k2], w1[k2+1u]) + dot_u2_pair(x3a, x3b, w1[k3], w1[k3+1u]);
    }
    for (; k < K8; k += 32u) {
        uint k0 = k << 1;
        uint2 x0a = x4[k0], x0b = x4[k0+1u];
        a0 += dot_u2_pair(x0a, x0b, w0[k0], w0[k0+1u]);
        a1 += dot_u2_pair(x0a, x0b, w1[k0], w1[k0+1u]);
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        logits[n0] = a0;
        logits[n0 + 1u] = a1;
    }
}

// -----------------------------------------------------------------------------
// 4. Metal 4 NAX BF16 GEMM (M > 1: prefill & DFlash-2 verify)
//    C[M, N] = A[M, K] * B[N, K]^T
//    Handles arbitrary M (pads tail cleanly in bounds checks via clamped slice)
// -----------------------------------------------------------------------------
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_nax_gemm_bf16_16x64(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant MgGemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int m0 = int(tg.y) * 16;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64,
        false, true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;
    }

    for (int k = 0; k < int(a.K); k += 64) {
        auto sA = tA.slice<64, 16>(k, m0);
        auto sB = tB.slice<64, 64>(k, n0);
        op.run(sA, sB, cTile);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) {
                C[ulong(cm) * a.N + cn] = bfloat(cTile[i]);
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_nax_gemm_bf16_64x64(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant MgGemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int m0 = int(tg.y) * 64;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 64>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;
    }

    for (int k = 0; k < int(a.K); k += 64) {
        auto sA = tA.slice<64, 64>(k, m0);
        auto sB = tB.slice<64, 64>(k, n0);
        op.run(sA, sB, cTile);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N)) {
                C[ulong(cm) * a.N + cn] = bfloat(cTile[i]);
            }
        }
    }
}
#endif
