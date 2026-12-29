#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct Args { uint M; uint N; uint K; uint SK; };

// ZERO-SRAM, ZERO-BARRIER hardware int4b_format NAX Group-64 Symmetric GEMM!
// W_q4: packed signed 4-bit [-8..+7] as metal::int4b_format, [N, K]
// W_sc: half scales [G, N] (contiguous across N for each group g!) -> 4.25 bpw total!
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_int4_g64_nobarrier_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], // [G, N]
    device float* partial [[buffer(3)]],     // [SK, M, N]
    constant Args& a [[buffer(4)]],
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
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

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
        auto sA = tA.slice<64, 16>(int(g << 6), m0);
        auto sB = tB.slice<64, 64>(int(g << 6), n0);
        op.run(sA, sB, gTile);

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

// Same but group_size=128 (2x K=64 NAX tiles per scale -> HALF the scale multiplies, 4.125 bpw!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_int4_g128_nobarrier_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]], // [K/128, N]
    device float* partial [[buffer(3)]],
    constant Args& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 7; // K/128
    const uint g_per_sp = (G + a.SK - 1u) / a.SK;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);
    if (g0 >= g1) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc1 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    matmul2d<desc1, execution_simdgroups<4>> op1;

    auto sA0 = tA.slice<64, 16>(int(g0 << 7), m0);
    auto sB0 = tB.slice<64, 64>(int(g0 << 7), n0);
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

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    accTile.store(tOut.slice<64, 16>(n0, m0));
}

// Same G64 with tile 16x64x128? No, also test G64 M=64 (Prefill!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void hw_int4_g64_64x64(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device const half* W_sc_T [[buffer(2)]],
    device bfloat* C [[buffer(3)]],
    constant Args& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 6;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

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
        auto sA = tA.slice<64, 64>(int(g << 6), m0);
        auto sB = tB.slice<64, 64>(int(g << 6), n0);
        op.run(sA, sB, gTile);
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
        auto make = [&](const char* f){ NSError* e=nil; return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:f]] error:&e]; };
        id<MTLComputePipelineState> p64g = make("hw_int4_g64_nobarrier_sk");
        id<MTLComputePipelineState> p128 = make("hw_int4_g128_nobarrier_sk");
        id<MTLComputePipelineState> ppre = make("hw_int4_g64_64x64");

        const uint32_t N = 19968, K = 6656;
        size_t q4_b = (size_t)N * (K / 2);
        size_t sc64_b = (size_t)N * (K / 64) * 2;
        size_t sc128_b = (size_t)N * (K / 128) * 2;
        id<MTLBuffer> bA = [dev newBufferWithLength:256 * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ = [dev newBufferWithLength:q4_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS = [dev newBufferWithLength:sc64_b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bP = [dev newBufferWithLength:(size_t)8 * 256 * N * 4 options:MTLResourceStorageModePrivate];
        memset(bA.contents, 0x3C, 256 * K * 2); memset(bQ.contents, 0x22, q4_b); memset(bS.contents, 0x3C, sc64_b);

        auto bench = [&](const char* name, id<MTLComputePipelineState> pso, uint32_t M, uint32_t sk, double gb) {
            Args a{M, N, K, sk};
            MTLSize grid = (M == 16) ? MTLSizeMake(N/64, 1, sk) : MTLSizeMake(N/64, M/64, 1);
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ offset:0 atIndex:1];
                [e setBuffer:bS offset:0 atIndex:2]; [e setBuffer:bP offset:0 atIndex:3];
                [e setBytes:&a length:sizeof(a) atIndex:4];
                [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 40;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ offset:0 atIndex:1];
            [e setBuffer:bS offset:0 atIndex:2]; [e setBuffer:bP offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            for (int i = 0; i < iters; ++i) [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            printf("  %-30s M=%3u SK=%u: %6.3f ms | eff BW = %6.1f GB/s | %5.2f TFLOPS\n",
                   name, M, sk, ms, gb / (ms * 1e-3), (2.0 * M * N * K) / (ms * 1e-3) / 1e12);
        };

        printf("=== ZERO-SRAM ZERO-BARRIER HW int4b_format NAX (N=19968, K=6656) ===\n");
        for (uint32_t sk : {2u, 4u, 8u}) bench("HW int4b G64  (70.6 MB)", p64g, 16, sk, (q4_b + sc64_b)/1e9);
        for (uint32_t sk : {2u, 4u, 8u}) bench("HW int4b G128 (68.5 MB)", p128, 16, sk, (q4_b + sc128_b)/1e9);
        bench("HW int4b G64 Prefill", ppre, 64,  1, (q4_b + sc64_b)/1e9);
        bench("HW int4b G64 Prefill", ppre, 256, 1, (q4_b + sc64_b)/1e9);
    }
    return 0;
}
