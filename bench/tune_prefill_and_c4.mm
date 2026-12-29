#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct Args { uint M, N, K, sk; };

#define MAKE_PREF(NAME, BM, BN, BK, NSG, RELAX) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device bfloat* A [[buffer(0)]], device uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], device bfloat* C [[buffer(3)]], constant Args& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    using namespace mpp::tensor_ops; \
    const int n0 = int(tg.x)*(BN), m0 = int(tg.y)*(BM); \
    if (m0 >= int(a.M) || n0 >= int(a.N)) return; \
    const uint G = a.K >> 7; \
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M))); \
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N))); \
    constexpr auto d0 = matmul2d_descriptor(BM, BN, BK, false, true, RELAX, matmul2d_descriptor::mode::multiply); \
    constexpr auto d1 = matmul2d_descriptor(BM, BN, BK, false, true, RELAX, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<d0, execution_simdgroups<NSG>> op0; \
    matmul2d<d1, execution_simdgroups<NSG>> op1; \
    auto sA0 = tA.slice<BK, BM>(0, m0); auto sB0 = tB.slice<BK, BN>(0, n0); \
    auto acc = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    auto gT  = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) acc[i]=0.0f; \
    for (uint g=0u; g<G; ++g) { \
        int k = int(g << 7); \
        auto sa0 = tA.slice<BK, BM>(k, m0); auto sb0 = tB.slice<BK, BN>(k, n0); op0.run(sa0, sb0, gT); \
        if (BK == 64) { \
            auto sa1 = tA.slice<BK, BM>(k+64, m0); auto sb1 = tB.slice<BK, BN>(k+64, n0); op1.run(sa1, sb1, gT); \
        } \
        device const half* sr = S + ulong(g)*a.N + uint(n0); \
        _Pragma("clang loop unroll(full)") \
        for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) { auto ix=acc.get_multidimensional_index(i); acc[i]=fma(gT[i], float(sr[ix[0]]), acc[i]); } \
    } \
    _Pragma("clang loop unroll(full)") \
    for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) { auto ix=acc.get_multidimensional_index(i); C[ulong(m0+ix[1])*a.N+(n0+ix[0])] = bfloat(acc[i]); } \
}

// Fast cooperative-store variant: stores via threadgroup bfloat tile? Or direct float -> bf16?
// Also test Split-K=2/4 on M=64 (for C=4 batched verify!)
#define MAKE_C4_SK(NAME, BM, BN, BK, NSG) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device bfloat* A [[buffer(0)]], device uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], device float* P [[buffer(3)]], constant Args& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    using namespace mpp::tensor_ops; \
    const int n0 = int(tg.x)*(BN), m0 = int(tg.y)*(BM), sp = int(tg.z); \
    if (m0 >= int(a.M) || n0 >= int(a.N)) return; \
    const uint G = a.K >> 7, gps = (G + a.sk - 1u) / a.sk, g0 = uint(sp)*gps, g1 = min(G, g0+gps); \
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M))); \
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N))); \
    constexpr auto d0 = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply); \
    constexpr auto d1 = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate); \
    matmul2d<d0, execution_simdgroups<NSG>> op0; \
    matmul2d<d1, execution_simdgroups<NSG>> op1; \
    auto sA0 = tA.slice<BK, BM>(0, m0); auto sB0 = tB.slice<BK, BN>(0, n0); \
    auto acc = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    auto gT  = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) acc[i]=0.0f; \
    for (uint g=g0; g<g1; ++g) { \
        int k = int(g << 7); \
        auto sa0 = tA.slice<BK, BM>(k, m0); auto sb0 = tB.slice<BK, BN>(k, n0); op0.run(sa0, sb0, gT); \
        if (BK == 64) { \
            auto sa1 = tA.slice<BK, BM>(k+64, m0); auto sb1 = tB.slice<BK, BN>(k+64, n0); op1.run(sa1, sb1, gT); \
        } \
        device const half* sr = S + ulong(g)*a.N + uint(n0); \
        _Pragma("clang loop unroll(full)") \
        for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) { auto ix=acc.get_multidimensional_index(i); acc[i]=fma(gT[i], float(sr[ix[0]]), acc[i]); } \
    } \
    device float* dst = P + ulong(sp)*a.M*a.N; \
    auto tO = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M))); \
    acc.store(tO.slice<BN, BM>(n0, m0)); \
}

MAKE_PREF(p_32x64x64_sg4,   32,  64,  64, 4, false)
MAKE_PREF(p_32x64x128_sg4,  32,  64, 128, 4, false)
MAKE_PREF(p_32x64x128_sg2,  32,  64, 128, 2, false)
MAKE_PREF(p_64x64x128_sg4,  64,  64, 128, 4, false)
MAKE_PREF(p_64x32x128_sg4,  64,  32, 128, 4, false)
MAKE_PREF(p_32x32x128_sg2,  32,  32, 128, 2, false)
MAKE_PREF(p_16x64x64_sg4,   16,  64,  64, 4, false)
MAKE_PREF(p_16x64x128_sg2,  16,  64, 128, 2, false)
MAKE_C4_SK(c4_16x64x64_sg4, 16,  64,  64, 4)
MAKE_C4_SK(c4_32x64x64_sg4, 32,  64,  64, 4)
)METAL";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_0; o.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:o error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLBuffer> W = [dev newBufferWithLength:8ULL*72ULL*1024*1024 options:MTLResourceStorageModeShared];
        memset(W.contents, 0x35, W.length);
        id<MTLBuffer> S = [dev newBufferWithLength:8ULL*2ULL*1024*1024 options:MTLResourceStorageModeShared];
        memset(S.contents, 0x3C, S.length);
        id<MTLBuffer> A = [dev newBufferWithLength:512*6656*2 options:MTLResourceStorageModeShared];
        memset(A.contents, 0x3C, A.length);
        id<MTLBuffer> C = [dev newBufferWithLength:512*19968*4 options:MTLResourceStorageModePrivate];

        auto bench = [&](const char* name, uint32_t M, uint32_t bm, uint32_t bn, uint32_t nsg, uint32_t sk) {
            auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(name)] error:&err];
            struct Args { uint32_t M, N, K, sk; } a{M, 19968, 6656, sk};
            // warmup
            {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:0 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:C offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(19968/bn, M/bm, sk) threadsPerThreadgroup:MTLSizeMake(nsg*32,1,1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int it = 0; it < 8; ++it) {
                [enc setComputePipelineState:pso];
                [enc setBuffer:A offset:0 atIndex:0];
                [enc setBuffer:W offset:(size_t)it*72ULL*1024*1024 atIndex:1];
                [enc setBuffer:S offset:(size_t)it*2ULL*1024*1024 atIndex:2];
                [enc setBuffer:C offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(19968/bn, M/bm, sk) threadsPerThreadgroup:MTLSizeMake(nsg*32,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8.0;
            printf("M=%3u %-17s SK=%u : %6.3f ms (%5.1f GB/s | %5.1f TFLOPS)\n",
                   M, name, sk, ms, 0.0685/(ms*1e-3), (2.0*M*19968*6656)/(ms*1e9));
        };

        printf("=== PREFILL M=512 (19968 x 6656 I4_G128) ===\n");
        bench("p_32x64x64_sg4",  512, 32, 64, 4, 1);
        bench("p_32x64x128_sg4", 512, 32, 64, 4, 1);
        bench("p_32x64x128_sg2", 512, 32, 64, 2, 1);
        bench("p_64x64x128_sg4", 512, 64, 64, 4, 1);
        bench("p_64x32x128_sg4", 512, 64, 32, 4, 1);
        bench("p_32x32x128_sg2", 512, 32, 32, 2, 1);
        bench("p_16x64x64_sg4",  512, 16, 64, 4, 1);
        bench("p_16x64x128_sg2", 512, 16, 64, 2, 1);

        printf("\n=== C=4 BATCHED VERIFY M=64 (19968 x 6656 I4_G128) ===\n");
        bench("p_16x64x64_sg4",   64, 16, 64, 4, 1);
        bench("p_32x64x64_sg4",   64, 32, 64, 4, 1);
        bench("p_32x64x128_sg2",  64, 32, 64, 2, 1);
        bench("p_64x64x128_sg4",  64, 64, 64, 4, 1);
        bench("c4_16x64x64_sg4",  64, 16, 64, 4, 2);
        bench("c4_16x64x64_sg4",  64, 16, 64, 4, 4);
        bench("c4_32x64x64_sg4",  64, 32, 64, 4, 2);
    }
    return 0;
}
