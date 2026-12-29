#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct Args { uint M; uint N; uint K; uint SK; };

// Precompute A group sums: a_gsum[m, g] = sum_{i=0..63} A[m, 64*g + i]
// Tiny kernel (< 0.003 ms for M=16, K=6656)!
[[kernel, max_total_threads_per_threadgroup(64)]]
void compute_a_gsum(
    device const bfloat* A [[buffer(0)]],
    device float* a_gsum [[buffer(1)]],
    constant Args& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    const uint g = tg.x;
    const uint m = tg.y;
    const uint G = a.K >> 6;
    if (g >= G || m >= a.M) return;
    float v = float(A[ulong(m) * a.K + (g << 6) + tid]);
    float s = simd_sum(v);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) a_gsum[ulong(m) * G + g] = part[0] + part[1];
}

// ZERO-SRAM HARDWARE uint4b_format NAX Group-64 Affine GEMM!
// Computes: C[m,n] = sum_g ( scale[n,g] * (A[m,64g..] . q4[n,64g..]) + bias[n,g] * a_gsum[m,g] )
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_q4_g64_nax_16x64(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device const float* a_gsum [[buffer(3)]],
    device float* out_f32 [[buffer(4)]], // [M, N] (or [SK, M, N] when SK>1)
    constant Args& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 6;
    const uint g_per_sp = (G + a.SK - 1u) / a.SK;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);
    if (g0 >= g1) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 16>(int(g0 << 6), m0);
    auto sB0 = tB.slice<64, 64>(int(g0 << 6), n0);
    auto accTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        auto sB = tB.slice<64, 64>(int(g << 6), n0);
        op.run(sA, sB, gTile);

        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                const uint cn = uint(n0 + idx[0]);
                const uint cm = uint(m0 + idx[1]);
                const float2 sb = float2(W_sb[ulong(cn) * G + g]);
                const float as = a_gsum[ulong(cm) * G + g];
                accTile[i] += gTile[i] * sb.x + as * sb.y;
            }
        }
    }

    device float* dst = out_f32 + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

// Same for Q8_G64 using hardware uint8_t NAX!
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_q8_g64_nax_16x64(
    device bfloat* A [[buffer(0)]],
    device uint8_t* W_q8 [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device const float* a_gsum [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant Args& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 6;
    const uint g_per_sp = (G + a.SK - 1u) / a.SK;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);
    if (g0 >= g1) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline>(W_q8, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 16>(int(g0 << 6), m0);
    auto sB0 = tB.slice<64, 64>(int(g0 << 6), n0);
    auto accTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        auto sB = tB.slice<64, 64>(int(g << 6), n0);
        op.run(sA, sB, gTile);

        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                const uint cn = uint(n0 + idx[0]);
                const uint cm = uint(m0 + idx[1]);
                const float2 sb = float2(W_sb[ulong(cn) * G + g]);
                const float as = a_gsum[ulong(cm) * G + g];
                accTile[i] += gTile[i] * sb.x + as * sb.y;
            }
        }
    }

    device float* dst = out_f32 + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}
)METAL";

struct Args { uint32_t M, N, K, SK; };

static inline uint16_t f32_to_bf16(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }
static inline float bf16_to_f32(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f32_to_f16(float x) { __fp16 h = (__fp16)x; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float f16_to_f32(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "compile err:\n%s\n", err.localizedDescription.UTF8String); return 1; }

        auto make_pso = [&](const char* fn) {
            NSError* e = nil;
            return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:fn]] error:&e];
        };
        id<MTLComputePipelineState> p_gsum = make_pso("compute_a_gsum");
        id<MTLComputePipelineState> p_q4   = make_pso("hw_q4_g64_nax_16x64");
        id<MTLComputePipelineState> p_q8   = make_pso("hw_q8_g64_nax_16x64");

        // --- 1. Exact correctness test vs CPU reference (M=16, N=64, K=128) ---
        {
            const uint32_t M = 16, N = 64, K = 128, G = K / 64;
            id<MTLBuffer> bA  = [dev newBufferWithLength:M * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQ4 = [dev newBufferWithLength:N * (K / 2) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQ8 = [dev newBufferWithLength:N * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSB = [dev newBufferWithLength:N * G * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGS = [dev newBufferWithLength:M * G * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO4 = [dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bO8 = [dev newBufferWithLength:M * N * 4 options:MTLResourceStorageModeShared];

            uint16_t* pA = (uint16_t*)bA.contents;
            uint8_t* pQ4 = (uint8_t*)bQ4.contents;
            uint8_t* pQ8 = (uint8_t*)bQ8.contents;
            uint16_t* pSB = (uint16_t*)bSB.contents;
            for (uint32_t i = 0; i < M * K; ++i) pA[i] = f32_to_bf16(((int)(i % 17) - 8) * 0.125f);
            for (uint32_t i = 0; i < N * (K / 2); ++i) pQ4[i] = (uint8_t)((((i * 7) % 16) & 0xF) | ((((i * 11 + 3) % 16) & 0xF) << 4));
            for (uint32_t i = 0; i < N * K; ++i) pQ8[i] = (uint8_t)((i * 13 + 5) % 256);
            for (uint32_t i = 0; i < N * G; ++i) { pSB[2*i] = f32_to_f16(0.05f + (i % 5) * 0.01f); pSB[2*i+1] = f32_to_f16(-0.3f + (i % 3) * 0.1f); }

            Args a{M, N, K, 1};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_gsum];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bGS offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(G, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [e setComputePipelineState:p_q4];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ4 offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
            [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bO4 offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(N/64, M/16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [e setComputePipelineState:p_q8];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ8 offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
            [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bO8 offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
            [e dispatchThreadgroups:MTLSizeMake(N/64, M/16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];

            float max_err4 = 0.0f, max_err8 = 0.0f;
            const float* o4 = (const float*)bO4.contents;
            const float* o8 = (const float*)bO8.contents;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    float ref4 = 0.0f, ref8 = 0.0f;
                    for (uint32_t g = 0; g < G; ++g) {
                        float sc = f16_to_f32(pSB[(n * G + g) * 2]);
                        float bi = f16_to_f32(pSB[(n * G + g) * 2 + 1]);
                        for (uint32_t i = 0; i < 64; ++i) {
                            uint32_t k = g * 64 + i;
                            float av = bf16_to_f32(pA[m * K + k]);
                            uint8_t byte = pQ4[n * (K / 2) + (k >> 1)];
                            uint8_t q4 = (k & 1) ? (byte >> 4) : (byte & 0xF);
                            ref4 += av * (q4 * sc + bi);
                            ref8 += av * (pQ8[n * K + k] * sc + bi);
                        }
                    }
                    max_err4 = fmaxf(max_err4, fabsf(o4[m * N + n] - ref4));
                    max_err8 = fmaxf(max_err8, fabsf(o8[m * N + n] - ref8));
                }
            }
            printf("[Correctness] HW uint4b_format Q4_G64 max_abs_err = %.6e | HW uint8_t Q8_G64 max_abs_err = %.6e\n\n",
                   max_err4, max_err8);
        }

        // --- 2. Speed benchmark on exact Muse Glimmer MLP (N=19968, K=6656, M=16) ---
        {
            const uint32_t M = 16, N = 19968, K = 6656, G = K / 64;
            size_t q4_b = (size_t)N * (K / 2), q8_b = (size_t)N * K, sb_b = (size_t)N * G * 4;
            id<MTLBuffer> bA  = [dev newBufferWithLength:M * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQ4 = [dev newBufferWithLength:q4_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> bQ8 = [dev newBufferWithLength:q8_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSB = [dev newBufferWithLength:sb_b options:MTLResourceStorageModeShared];
            id<MTLBuffer> bGS = [dev newBufferWithLength:M * G * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bO  = [dev newBufferWithLength:(size_t)8 * M * N * 4 options:MTLResourceStorageModePrivate];
            memset(bA.contents, 0x3C, M * K * 2); memset(bQ4.contents, 0x55, q4_b); memset(bQ8.contents, 0x55, q8_b); memset(bSB.contents, 0x3C, sb_b);

            auto bench = [&](const char* label, id<MTLComputePipelineState> pso, id<MTLBuffer> bW, double gb, uint32_t sk) {
                Args a{M, N, K, sk};
                for (int w = 0; w < 3; ++w) {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:pso];
                    [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
                    [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bO offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(N/64, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                }
                const int iters = 40;
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bW offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
                [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bO offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
                for (int i = 0; i < iters; ++i)
                    [e dispatchThreadgroups:MTLSizeMake(N/64, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
                printf("  %-26s SK=%u: %6.3f ms | eff BW = %6.1f GB/s | %5.2f TFLOPS\n",
                       label, sk, ms, gb / (ms * 1e-3), (2.0 * M * N * K) / (ms * 1e-3) / 1e12);
            };

            printf("=== Zero-SRAM Hardware NAX Group-64 Speed (N=19968, K=6656, M=16) ===\n");
            for (uint32_t sk : {1u, 2u, 4u}) bench("HW uint4b Q4_G64 NAX", p_q4, bQ4, (q4_b + sb_b) / 1e9, sk);
            for (uint32_t sk : {1u, 2u, 4u}) bench("HW uint8  Q8_G64 NAX", p_q8, bQ8, (q8_b + sb_b) / 1e9, sk);
        }
    }
    return 0;
}
