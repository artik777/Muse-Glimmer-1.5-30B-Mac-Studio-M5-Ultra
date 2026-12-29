#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct Args { uint M, N, K, sk; };

inline float silu(float x) { return x / (1.0f + precise::exp(-x)); }

// Fused Gate + Up + SwiGLU (SK=1, reads A ONCE, ZERO buf_sk_part, ZERO reduce!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void fused_gate_up_swiglu_sk1(
    device bfloat* A [[buffer(0)]],
    device uchar* Wg [[buffer(1)]],
    device const half* Sg [[buffer(2)]],
    device uchar* Wu [[buffer(3)]],
    device const half* Su [[buffer(4)]],
    device bfloat* Out [[buffer(5)]],
    constant Args& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A,  dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tBg = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(Wg, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    auto tBu = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(Wu, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc1 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    matmul2d<desc1, execution_simdgroups<4>> op1;

    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tBg.slice<64, 64>(0, n0);
    auto accG = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto accU = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accG.get_capacity(); ++i)
        if (accG.is_valid_element(i)) { accG[i] = 0.0f; accU[i] = 0.0f; }

    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<64, 16>(k, m0);
        auto sA_b = tA.slice<64, 16>(k + 64, m0);

        auto sBg_a = tBg.slice<64, 64>(k, n0);
        auto sBg_b = tBg.slice<64, 64>(k + 64, n0);
        op0.run(sA_a, sBg_a, gTile);
        op1.run(sA_b, sBg_b, gTile);
        device const half* sg_row = Sg + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accG.get_capacity(); ++i) {
            if (accG.is_valid_element(i)) {
                auto idx = accG.get_multidimensional_index(i);
                accG[i] = fma(gTile[i], float(sg_row[idx[0]]), accG[i]);
            }
        }

        auto sBu_a = tBu.slice<64, 64>(k, n0);
        auto sBu_b = tBu.slice<64, 64>(k + 64, n0);
        op0.run(sA_a, sBu_a, gTile);
        op1.run(sA_b, sBu_b, gTile);
        device const half* su_row = Su + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accU.get_capacity(); ++i) {
            if (accU.is_valid_element(i)) {
                auto idx = accU.get_multidimensional_index(i);
                accU[i] = fma(gTile[i], float(su_row[idx[0]]), accU[i]);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < accG.get_capacity(); ++i) {
        if (accG.is_valid_element(i)) {
            auto idx = accG.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N))
                Out[ulong(cm) * a.N + cn] = bfloat(silu(float(bfloat(accG[i]))) * float(bfloat(accU[i])));
        }
    }
}

// Also test Split-K=2/4/8 with BFLOAT partial (2x smaller DRAM write/read!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void i4_sk_bf16_part(
    device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device bfloat* partial [[buffer(3)]],
    constant Args& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;
    const uint gps = (G + a.sk - 1u) / a.sk;
    const uint g0 = uint(sp) * gps;
    const uint g1 = min(G, g0 + gps);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc1 = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    matmul2d<desc1, execution_simdgroups<4>> op1;

    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto acc = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;

    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<64, 16>(k, m0);
        auto sB_a = tB.slice<64, 64>(k, n0);
        op0.run(sA_a, sB_a, gTile);
        auto sA_b = tA.slice<64, 16>(k + 64, m0);
        auto sB_b = tB.slice<64, 64>(k + 64, n0);
        op1.run(sA_b, sB_b, gTile);
        device const half* sc_row = S + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(gTile[i], float(sc_row[idx[0]]), acc[i]); }
    }
    device bfloat* dst = partial + ulong(sp) * a.M * a.N;
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); dst[ulong(m0 + idx[1]) * a.N + (n0 + idx[0])] = bfloat(acc[i]); }
}

// Fused Gate+Up+SwiGLU with 16x128 tile (2x fewer TGs? Or 16x32 tile -> 624 TGs, 2x higher parallelism on 80 cores!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void fused_gate_up_swiglu_16x32_sk1(
    device bfloat* A [[buffer(0)]],
    device uchar* Wg [[buffer(1)]],
    device const half* Sg [[buffer(2)]],
    device uchar* Wu [[buffer(3)]],
    device const half* Su [[buffer(4)]],
    device bfloat* Out [[buffer(5)]],
    constant Args& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32;
    const int m0 = int(tg.y) * 16;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7;

    auto tA  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A,  dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tBg = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(Wg, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    auto tBu = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(Wu, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc0 = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc1 = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc0, execution_simdgroups<4>> op0;
    matmul2d<desc1, execution_simdgroups<4>> op1;

    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tBg.slice<64, 32>(0, n0);
    auto accG = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto accU = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gTile = op0.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();

    #pragma clang loop unroll(full)
    for (int i = 0; i < accG.get_capacity(); ++i)
        if (accG.is_valid_element(i)) { accG[i] = 0.0f; accU[i] = 0.0f; }

    for (uint g = 0u; g < G; ++g) {
        int k = int(g << 7);
        auto sA_a = tA.slice<64, 16>(k, m0);
        auto sA_b = tA.slice<64, 16>(k + 64, m0);

        auto sBg_a = tBg.slice<64, 32>(k, n0);
        auto sBg_b = tBg.slice<64, 32>(k + 64, n0);
        op0.run(sA_a, sBg_a, gTile);
        op1.run(sA_b, sBg_b, gTile);
        device const half* sg_row = Sg + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accG.get_capacity(); ++i)
            if (accG.is_valid_element(i)) { auto idx = accG.get_multidimensional_index(i); accG[i] = fma(gTile[i], float(sg_row[idx[0]]), accG[i]); }

        auto sBu_a = tBu.slice<64, 32>(k, n0);
        auto sBu_b = tBu.slice<64, 32>(k + 64, n0);
        op0.run(sA_a, sBu_a, gTile);
        op1.run(sA_b, sBu_b, gTile);
        device const half* su_row = Su + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < accU.get_capacity(); ++i)
            if (accU.is_valid_element(i)) { auto idx = accU.get_multidimensional_index(i); accU[i] = fma(gTile[i], float(su_row[idx[0]]), accU[i]); }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < accG.get_capacity(); ++i) {
        if (accG.is_valid_element(i)) {
            auto idx = accG.get_multidimensional_index(i);
            const int cn = n0 + idx[0];
            const int cm = m0 + idx[1];
            if (cm < int(a.M) && cn < int(a.N))
                Out[ulong(cm) * a.N + cn] = bfloat(silu(float(bfloat(accG[i]))) * float(bfloat(accU[i])));
        }
    }
}
)METAL";

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion4_0;
        o.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:o error:&err];
        if (!lib) { fprintf(stderr, "Compile: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto p_f64 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fused_gate_up_swiglu_sk1"] error:&err];
        auto p_f32 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fused_gate_up_swiglu_16x32_sk1"] error:&err];

        auto priv = [&](size_t sz){ return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> bx = priv(16*6656*2), W = priv(2ULL*1024*1024*1024), S = priv(256ULL*1024*1024), bout = priv(16*19968*2);

        // Warmup
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            struct Args { uint32_t M,N,K,sk; } a{16,19968,6656,1};
            [enc setComputePipelineState:p_f64];
            [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:W offset:0 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2];
            [enc setBuffer:W offset:70*1024*1024 atIndex:3]; [enc setBuffer:S offset:2*1024*1024 atIndex:4];
            [enc setBuffer:bout offset:0 atIndex:5]; [enc setBytes:&a length:sizeof(a) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(312,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }

        auto run = [&](const char* name, id<MTLComputePipelineState> pso, uint32_t ntg) {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            struct Args { uint32_t M,N,K,sk; } a{16,19968,6656,1};
            for (int it = 0; it < 32; ++it) {
                NSUInteger w = (size_t)(it % 12) * 144ULL * 1024 * 1024;
                [enc setComputePipelineState:pso];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2];
                [enc setBuffer:W offset:w + 70*1024*1024 atIndex:3]; [enc setBuffer:S offset:2*1024*1024 atIndex:4];
                [enc setBuffer:bout offset:0 atIndex:5]; [enc setBytes:&a length:sizeof(a) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ntg,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 32.0;
            printf("%-38s : %.3f ms/layer | x52 = %5.2f ms (%.1f GB/s)\n", name, ms, ms * 52.0, 0.137 / (ms * 1e-3));
        };
        run("Fused Gate+Up+SwiGLU 16x64 SK=1", p_f64, 312);
        run("Fused Gate+Up+SwiGLU 16x32 SK=1", p_f32, 624);
    }
    return 0;
}
