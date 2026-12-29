#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct Args { uint M; uint N; uint K; uint SK; };

// HW uint4b_format NAX with coalesced [G, N] W_sb + [G, M] a_gsum cached in 320B SRAM + Split-K!
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_q4_fast_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half2* W_sb_T [[buffer(2)]],   // [G, N] contiguous per group!
    device const float* a_gsum_T [[buffer(3)]], // [G, M] contiguous per group!
    device float* partial [[buffer(4)]],        // [SK, M, N]
    constant Args& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup float2 smSB[64];
    threadgroup float  smGS[16];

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

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 16>(int(g0 << 6), m0);
    auto sB0 = tB.slice<64, 64>(int(g0 << 6), n0);
    auto accTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        if (tid < 64u) smSB[tid] = float2(W_sb_T[ulong(g) * a.N + uint(n0) + tid]);
        else if (tid < 80u) smGS[tid - 64u] = a_gsum_T[ulong(g) * a.M + uint(m0) + (tid - 64u)];

        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        auto sB = tB.slice<64, 64>(int(g << 6), n0);
        op.run(sA, sB, gTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                const float2 sb = smSB[idx[0]];
                accTile[i] = fma(gTile[i], sb.x, fma(smGS[idx[1]], sb.y, accTile[i]));
            }
        }
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

// Same for M=64 (Prefill!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_q4_fast_64x64(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half2* W_sb_T [[buffer(2)]],
    device const float* a_gsum_T [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    constant Args& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup float2 smSB[64];
    threadgroup float  smGS[64];

    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 6;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 64>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto accTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile   = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i)
        if (accTile.is_valid_element(i)) accTile[i] = 0.0f;

    for (uint g = 0u; g < G; ++g) {
        if (tid < 64u) smSB[tid] = float2(W_sb_T[ulong(g) * a.N + uint(n0) + tid]);
        else           smGS[tid - 64u] = a_gsum_T[ulong(g) * a.M + uint(m0) + (tid - 64u)];
        auto sA = tA.slice<64, 64>(int(g << 6), m0);
        auto sB = tB.slice<64, 64>(int(g << 6), n0);
        op.run(sA, sB, gTile);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accTile.get_capacity(); ++i) {
            if (accTile.is_valid_element(i)) {
                auto idx = accTile.get_multidimensional_index(i);
                const float2 sb = smSB[idx[0]];
                accTile[i] = fma(gTile[i], sb.x, fma(smGS[idx[1]], sb.y, accTile[i]));
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < accTile.get_capacity(); ++i) {
        if (accTile.is_valid_element(i)) {
            auto idx = accTile.get_multidimensional_index(i);
            C[ulong(m0 + idx[1]) * a.N + (n0 + idx[0])] = bfloat(accTile[i]);
        }
    }
}
)METAL";

struct Args { uint32_t M, N, K, SK; };

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> p16 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hw_q4_fast_sk"] error:&err];
        id<MTLComputePipelineState> p64 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"hw_q4_fast_64x64"] error:&err];

        const uint32_t N = 19968, K = 6656, G = K / 64;
        size_t q4_b = (size_t)N * (K / 2), sb_b = (size_t)N * G * 4;
        id<MTLBuffer> bA  = [dev newBufferWithLength:256 * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ4 = [dev newBufferWithLength:q4_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSB = [dev newBufferWithLength:sb_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bGS = [dev newBufferWithLength:256 * G * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bP  = [dev newBufferWithLength:(size_t)8 * 256 * N * 4 options:MTLResourceStorageModePrivate];
        memset(bA.contents, 0x3C, 256 * K * 2); memset(bQ4.contents, 0x55, q4_b); memset(bSB.contents, 0x3C, sb_b);

        for (uint32_t sk : {1u, 2u, 4u, 8u}) {
            Args a{16, N, K, sk};
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p16];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ4 offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
                [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bP offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(N/64, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 40;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p16];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ4 offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
            [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bP offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
            for (int i = 0; i < iters; ++i) [e dispatchThreadgroups:MTLSizeMake(N/64, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            printf("  HW uint4b Q4_G64 [G,N] M= 16 SK=%u: %6.3f ms | eff BW = %6.1f GB/s | %5.2f TFLOPS\n",
                   sk, ms, (q4_b + sb_b) / 1e9 / (ms * 1e-3), (2.0 * 16.0 * N * K) / (ms * 1e-3) / 1e12);
        }

        for (uint32_t M : {64u, 256u}) {
            Args a{M, N, K, 1};
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:p64];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ4 offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
                [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bP offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(N/64, M/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 25;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p64];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ4 offset:0 atIndex:1]; [e setBuffer:bSB offset:0 atIndex:2];
            [e setBuffer:bGS offset:0 atIndex:3]; [e setBuffer:bP offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
            for (int i = 0; i < iters; ++i) [e dispatchThreadgroups:MTLSizeMake(N/64, M/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            printf("  HW uint4b Q4_G64 [G,N] M=%3u SK=1: %6.3f ms | eff BW = %6.1f GB/s | %5.2f TFLOPS\n",
                   M, ms, (q4_b + sb_b) / 1e9 / (ms * 1e-3), (2.0 * M * N * K) / (ms * 1e-3) / 1e12);
        }
    }
    return 0;
}
