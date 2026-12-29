#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../shaders/mg_common.h"
#include <chrono>
#include <cstdio>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct Args { uint M; uint N; uint K; uint SK; };

// Kernel A: Vectorized uint4 smB stores + Split-K NAX 16x64 (each split writes partial [SK, M, N] f32)
[[kernel, max_total_threads_per_threadgroup(128)]]
void q4_nax_16x64_vec_sk(
    device bfloat* A [[buffer(0)]],
    device const uint4* W_q [[buffer(1)]],
    device const half2* W_sb [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant Args& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    threadgroup uint4 smB_u4[64 * 8]; // 64 rows x 64 bf16 = 64 x 8 uint4 = 8 KB!
    threadgroup bfloat* smB = reinterpret_cast<threadgroup bfloat*>(smB_u4);

    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const uint G = a.K >> 6;
    const uint K32 = a.K >> 5;
    const uint g_per_sp = (G + a.SK - 1u) / a.SK;
    const uint g0 = uint(sp) * g_per_sp;
    const uint g1 = min(G, g0 + g_per_sp);
    if (g0 >= g1) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smB, dextents<int32_t, 2>(64, 64));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(int(g0 << 6), m0);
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
            bfloat2 b0 = bfloat2(bfloat(half(u & 0xFu) * sc + bi), bfloat(half((u >> 4) & 0xFu) * sc + bi));
            bfloat2 b1 = bfloat2(bfloat(half((u >> 8) & 0xFu) * sc + bi), bfloat(half((u >> 12) & 0xFu) * sc + bi));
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

// Kernel B: Pure 128-bit uint4 Multi-Row Q4 GEMM for M=16 (NO NAX, NO barriers, 8 rows/TG, 256 threads/TG!)
// Each simdgroup handles 1 output row n across ALL 16 rows of A (loaded from L1/shared cache!)
// Weight W_q[n, :] is read ONCE with 128-bit uint4 loads -> ~800 GB/s!!
[[kernel, max_total_threads_per_threadgroup(256)]]
void q4_gemm_m16_reg(
    device const bfloat* A [[buffer(0)]],      // [16, K]
    device const uint4* W_q [[buffer(1)]],     // [N, K/32]
    device const half2* W_sb [[buffer(2)]],    // [N, K/64]
    device bfloat* C [[buffer(3)]],            // [16, N]
    constant Args& a [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tg_id * 8u + sg;
    if (n >= a.N) return;

    const uint K32 = a.K >> 5;
    const uint K8  = a.K >> 3;
    const uint G   = a.K >> 6;
    device const uint4* qr = W_q  + ulong(n) * K32;
    device const half2* sr = W_sb + ulong(n) * G;
    device const uint4* A8 = reinterpret_cast<device const uint4*>(A);

    float acc[16];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 16u; ++m) acc[m] = 0.0f;

    for (uint c = lane; c < K32; c += 32u) {
        const uint g = c >> 1;
        const uint4 w = qr[c];
        const float2 sb = float2(sr[g]);
        const float sc = sb.x;
        const float bi = sb.y;

        // Dequant 32 weights into 8 x float4 ONCE in registers!
        float4 wv[8];
        const uint ws[4] = {w.x, w.y, w.z, w.w};
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            uint u = ws[i];
            wv[2*i + 0] = float4(float(u & 0xFu), float((u>>4)&0xFu), float((u>>8)&0xFu), float((u>>12)&0xFu)) * sc + bi;
            wv[2*i + 1] = float4(float((u>>16)&0xFu), float((u>>20)&0xFu), float((u>>24)&0xFu), float((u>>28)&0xFu)) * sc + bi;
        }

        const uint xb = c << 2;
        #pragma clang loop unroll(full)
        for (uint m = 0u; m < 16u; ++m) {
            device const uint4* am = A8 + ulong(m) * K8 + xb;
            uint4 u0 = am[0], u1 = am[1], u2 = am[2], u3 = am[3];
            acc[m] += dot(wv[0], float4(float2(as_type<bfloat2>(u0.x)), float2(as_type<bfloat2>(u0.y))))
                    + dot(wv[1], float4(float2(as_type<bfloat2>(u0.z)), float2(as_type<bfloat2>(u0.w))))
                    + dot(wv[2], float4(float2(as_type<bfloat2>(u1.x)), float2(as_type<bfloat2>(u1.y))))
                    + dot(wv[3], float4(float2(as_type<bfloat2>(u1.z)), float2(as_type<bfloat2>(u1.w))))
                    + dot(wv[4], float4(float2(as_type<bfloat2>(u2.x)), float2(as_type<bfloat2>(u2.y))))
                    + dot(wv[5], float4(float2(as_type<bfloat2>(u2.z)), float2(as_type<bfloat2>(u2.w))))
                    + dot(wv[6], float4(float2(as_type<bfloat2>(u3.x)), float2(as_type<bfloat2>(u3.y))))
                    + dot(wv[7], float4(float2(as_type<bfloat2>(u3.z)), float2(as_type<bfloat2>(u3.w))));
        }
    }

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 16u; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) C[ulong(m) * a.N + n] = bfloat(s);
    }
}

// Kernel C: Hardware-native uint4b_format -> NAX matmul2d (ZERO dequant to bfloat, ZERO SRAM!)
// Note: group scales applied after? Just test raw hardware uint4b_format NAX speed ceiling!
[[kernel, max_total_threads_per_threadgroup(128)]]
void q4_native_nax_16x64(
    device bfloat* A [[buffer(0)]],
    device uchar* W_q4 [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant Args& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline>(W_q4, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<64, 16>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (int k = 0; k < int(a.K); k += 64) {
        auto sA = tA.slice<64, 16>(k, m0);
        auto sB = tB.slice<64, 64>(k, n0);
        op.run(sA, sB, cTile);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i) {
        if (cTile.is_valid_element(i)) {
            auto idx = cTile.get_multidimensional_index(i);
            C[ulong(m0 + idx[1]) * a.N + (n0 + idx[0])] = bfloat(cTile[i]);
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
        if (!lib) { fprintf(stderr, "compile err:\n%s\n", err.localizedDescription.UTF8String); return 1; }

        const uint32_t N = 19968, K = 6656, M = 16;
        size_t q_bytes = (size_t)N * (K / 2);
        size_t sb_bytes = (size_t)N * (K / 64) * 4;
        id<MTLBuffer> bA = [dev newBufferWithLength:(size_t)M * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSB = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bP = [dev newBufferWithLength:(size_t)8 * M * N * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bC = [dev newBufferWithLength:(size_t)M * N * 2 options:MTLResourceStorageModePrivate];
        memset(bA.contents, 0x3C, (size_t)M * K * 2);
        memset(bQ.contents, 0x55, q_bytes);
        memset(bSB.contents, 0x3C, sb_bytes);

        auto bench = [&](const char* name, const char* fn, uint32_t sk, MTLSize grid, MTLSize tg, bool has_sb) {
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:fn]] error:&e];
            if (!pso) { printf("  %s: PSO err %s\n", name, e.localizedDescription.UTF8String); return; }
            Args a{M, N, K, sk};
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bQ offset:0 atIndex:1];
                if (has_sb) {
                    [enc setBuffer:bSB offset:0 atIndex:2];
                    [enc setBuffer:(sk > 1 ? bP : bC) offset:0 atIndex:3];
                    [enc setBytes:&a length:sizeof(a) atIndex:4];
                } else {
                    [enc setBuffer:bC offset:0 atIndex:2];
                    [enc setBytes:&a length:sizeof(a) atIndex:3];
                }
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 40;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bQ offset:0 atIndex:1];
            if (has_sb) {
                [enc setBuffer:bSB offset:0 atIndex:2];
                [enc setBuffer:(sk > 1 ? bP : bC) offset:0 atIndex:3];
                [enc setBytes:&a length:sizeof(a) atIndex:4];
            } else {
                [enc setBuffer:bC offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
            }
            for (int i = 0; i < iters; ++i) [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            double gb = (q_bytes + (has_sb ? sb_bytes : 0)) / 1e9;
            printf("  %-30s: %6.3f ms | eff BW = %6.1f GB/s | %5.2f TFLOPS\n",
                   name, ms, gb / (ms * 1e-3), (2.0 * M * N * K) / (ms * 1e-3) / 1e12);
        };

        printf("=== M=16 Q4_G64 Kernel Shootout (N=19968, K=6656, 74.7 MB weights) ===\n");
        bench("A1: vec-smB NAX 16x64 SK=1",  "q4_nax_16x64_vec_sk", 1, MTLSizeMake(N/64, 1, 1), MTLSizeMake(128, 1, 1), true);
        bench("A2: vec-smB NAX 16x64 SK=2",  "q4_nax_16x64_vec_sk", 2, MTLSizeMake(N/64, 1, 2), MTLSizeMake(128, 1, 1), true);
        bench("A3: vec-smB NAX 16x64 SK=4",  "q4_nax_16x64_vec_sk", 4, MTLSizeMake(N/64, 1, 4), MTLSizeMake(128, 1, 1), true);
        bench("B:  reg-tiled M=16 (NO NAX)", "q4_gemm_m16_reg",     1, MTLSizeMake(N/8,  1, 1), MTLSizeMake(256, 1, 1), true);
        bench("C:  hardware uint4b NAX",     "q4_native_nax_16x64", 1, MTLSizeMake(N/64, 1, 1), MTLSizeMake(128, 1, 1), false);
    }
    return 0;
}
