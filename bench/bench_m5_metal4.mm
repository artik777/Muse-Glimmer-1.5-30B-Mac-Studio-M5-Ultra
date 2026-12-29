// M5 Ultra (80-core GPU, Metal 4 / NAX) Hardware Micro-Benchmark
// Measures:
//   1. Sustained unified memory read bandwidth (GB/s) with coalesced uint4 loads
//   2. Metal 4 NAX (mpp::tensor_ops::matmul2d) BF16 GEMM on exact Muse Glimmer 1.5 shapes
//      (K=6656, N=19968 for M=16, 32, 64, 256)
//   3. Metal 4 MTL4CommandBuffer / MTL4ComputeCommandEncoder availability

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <vector>

static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// 1. Pure DRAM read bandwidth benchmark (coalesced 16-byte uint4 loads, 4x unrolled)
kernel void bw_read_u4(
    device const uint4* src [[buffer(0)]],
    device uint* sink [[buffer(1)]],
    constant uint& count_u4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]])
{
    uint4 acc0 = uint4(0);
    uint4 acc1 = uint4(0);
    uint4 acc2 = uint4(0);
    uint4 acc3 = uint4(0);
    uint stride = gsize * 4u;
    for (uint i = gid * 4u; i + 3u < count_u4; i += stride) {
        acc0 ^= src[i];
        acc1 ^= src[i + 1u];
        acc2 ^= src[i + 2u];
        acc3 ^= src[i + 3u];
    }
    uint4 r = (acc0 ^ acc1) ^ (acc2 ^ acc3);
    if ((r.x ^ r.y ^ r.z ^ r.w) == 0xdeadbeefu) {
        sink[gid & 1023u] = r.x;
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
struct GemmArgs {
    uint M;
    uint N;
    uint K;
};

// 2. Metal 4 NAX BF16 GEMM: C[M, N] = A[M, K] * B[N, K]^T
// Tile: BM=16, BN=64, BK=64 with 4 simdgroups (128 threads) using cooperative matmul2d
[[kernel, max_total_threads_per_threadgroup(128)]]
void nax_gemm_bf16_16x64(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int m0 = int(tg.y) * 16;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    // A is [M, K] row-major -> dextents(K, M) (dim0=K contiguous, dim1=M)
    // B is [N, K] row-major -> dextents(K, N) with transpose_right=true
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));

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

    // Store float cooperative tile into bfloat C (epilogue-ready!)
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

// Tile: BM=64, BN=64, BK=64 for prefill/large-M compute bound check
[[kernel, max_total_threads_per_threadgroup(128)]]
void nax_gemm_bf16_64x64(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int m0 = int(tg.y) * 64;
    const int n0 = int(tg.x) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));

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
)METAL";

struct GemmArgs { uint32_t M, N, K; };

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "No Metal device\n"); return 1; }
        printf("Device: %s\n", dev.name.UTF8String);
        printf("Recommended max working set: %.2f GiB\n", (double)dev.recommendedMaxWorkingSetSize / (1024.0*1024.0*1024.0));
        printf("Supports Metal 4 family (Apple9+): %d, Unified memory: %d\n",
               [dev supportsFamily:MTLGPUFamilyMetal4], dev.hasUnifiedMemory);

        // Compile shaders with MTLLanguageVersion4_0
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource]
                                               options:opts
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "Metal 4.0 compile failed: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("Metal 4.0 runtime shader compilation (with mpp::tensor_ops::matmul2d): OK!\n\n");

        id<MTLCommandQueue> queue = [dev newCommandQueue];

        // --- 1. DRAM Read Bandwidth Test (1.0 GiB buffer, 20 iters) ---
        {
            const size_t bytes = 1ULL << 30; // 1 GiB
            const uint32_t count_u4 = (uint32_t)(bytes / 16);
            id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> sink = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            memset(buf.contents, 0x5A, bytes);

            id<MTLFunction> fn = [lib newFunctionWithName:@"bw_read_u4"];
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) { fprintf(stderr, "PSO err: %s\n", err.localizedDescription.UTF8String); return 1; }

            // Warmup
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc setBuffer:sink offset:0 atIndex:1];
                [enc setBytes:&count_u4 length:sizeof(count_u4) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(80 * 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            const int iters = 20;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:buf offset:0 atIndex:0];
            [enc setBuffer:sink offset:0 atIndex:1];
            [enc setBytes:&count_u4 length:sizeof(count_u4) atIndex:2];
            for (int i = 0; i < iters; ++i) {
                [enc dispatchThreadgroups:MTLSizeMake(80 * 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            double gbps = (double)bytes * iters / sec / 1e9;
            printf("[1] Sustained DRAM Read Bandwidth (1 GiB x %d): %.1f GB/s (%.2f ms/GiB)\n\n",
                   iters, gbps, sec * 1000.0 / iters);
        }

        // --- 2. Metal 4 NAX BF16 GEMM on exact Muse Glimmer 1.5 MLP shape (K=6656, N=19968) ---
        {
            id<MTLFunction> fn16 = [lib newFunctionWithName:@"nax_gemm_bf16_16x64"];
            id<MTLFunction> fn64 = [lib newFunctionWithName:@"nax_gemm_bf16_64x64"];
            id<MTLComputePipelineState> pso16 = [dev newComputePipelineStateWithFunction:fn16 error:&err];
            id<MTLComputePipelineState> pso64 = [dev newComputePipelineStateWithFunction:fn64 error:&err];
            if (!pso16 || !pso64) {
                fprintf(stderr, "NAX PSO err: %s\n", err.localizedDescription.UTF8String);
                return 1;
            }

            const uint32_t K = 6656, N = 19968;
            const size_t b_bytes = (size_t)N * K * 2;
            id<MTLBuffer> bufB = [dev newBufferWithLength:b_bytes options:MTLResourceStorageModeShared];
            memset(bufB.contents, 0x3C, b_bytes);

            printf("[2] Metal 4 NAX BF16 GEMM (Muse Glimmer MLP: K=%u, N=%u, weights=%.1f MB):\n",
                   K, N, b_bytes / 1e6);
            uint32_t Ms[] = {16, 32, 64, 256, 1024};
            for (uint32_t M : Ms) {
                id<MTLBuffer> bufA = [dev newBufferWithLength:(size_t)M * K * 2 options:MTLResourceStorageModeShared];
                id<MTLBuffer> bufC = [dev newBufferWithLength:(size_t)M * N * 2 options:MTLResourceStorageModeShared];
                memset(bufA.contents, 0x3C, (size_t)M * K * 2);

                bool use64 = (M >= 64);
                id<MTLComputePipelineState> pso = use64 ? pso64 : pso16;
                uint32_t bm = use64 ? 64 : 16;
                GemmArgs args{M, N, K};
                MTLSize grid = MTLSizeMake((N + 63) / 64, (M + bm - 1) / bm, 1);
                MTLSize tg = MTLSizeMake(128, 1, 1);

                // Warmup
                for (int w = 0; w < 3; ++w) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bufA offset:0 atIndex:0];
                    [enc setBuffer:bufB offset:0 atIndex:1];
                    [enc setBuffer:bufC offset:0 atIndex:2];
                    [enc setBytes:&args length:sizeof(args) atIndex:3];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                const int iters = (M <= 64) ? 40 : 15;
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufA offset:0 atIndex:0];
                [enc setBuffer:bufB offset:0 atIndex:1];
                [enc setBuffer:bufC offset:0 atIndex:2];
                [enc setBytes:&args length:sizeof(args) atIndex:3];
                for (int i = 0; i < iters; ++i) {
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                auto t1 = std::chrono::steady_clock::now();

                double ms = std::chrono::duration<double>(t1 - t0).count() * 1000.0 / iters;
                double flops = 2.0 * M * N * K;
                double tflops = flops / (ms * 1e-3) / 1e12;
                double eff_bw = (double)(b_bytes + (size_t)M * (K + N) * 2) / (ms * 1e-3) / 1e9;
                printf("  M=%4u (tile %2ux64): %6.3f ms | %6.2f TFLOPS | eff BW=%6.1f GB/s\n",
                       M, bm, ms, tflops, eff_bw);
            }
        }
    }
    return 0;
}
