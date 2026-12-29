#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct Args { uint M, N, K, sk; };

[[kernel, max_total_threads_per_threadgroup(128)]]
void i8_g128_hw_nax_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device int8_t* W [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]],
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
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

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

        device const half* sc_row = S + ulong(g) * a.N + uint(n0);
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
void i4_g128_hw_nax_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device uchar* W [[buffer(1)]],
    device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]],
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

        device const half* sc_row = S + ulong(g) * a.N + uint(n0);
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
        auto p8 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"i8_g128_hw_nax_16x64_sk"] error:&err];
        auto p4 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"i4_g128_hw_nax_16x64_sk"] error:&err];

        // 1. Verify exact numerical accuracy of int8_t HW NAX on 16x64x256
        {
            const uint32_t M=16, N=64, K=256;
            id<MTLBuffer> bA = [dev newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:N*K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS = [dev newBufferWithLength:(K/128)*N*2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bC = [dev newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
            uint16_t* a = (uint16_t*)bA.contents;
            int8_t* w = (int8_t*)bW.contents;
            __fp16* s = (__fp16*)bS.contents;
            for (uint32_t i=0;i<M*K;++i) { float v = ((int)(i%17)-8)*0.125f; uint32_t u; memcpy(&u,&v,4); a[i]=u>>16; }
            for (uint32_t i=0;i<N*K;++i) w[i] = (int8_t)((int)((i*37+13)%255)-127);
            for (uint32_t i=0;i<(K/128)*N;++i) s[i] = (__fp16)(0.01f * (1 + (i % 7)));
            struct Args { uint32_t M,N,K,sk; } args{M,N,K,1};
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p8];
            [enc setBuffer:bA offset:0 atIndex:0]; [enc setBuffer:bW offset:0 atIndex:1];
            [enc setBuffer:bS offset:0 atIndex:2]; [enc setBuffer:bC offset:0 atIndex:3];
            [enc setBytes:&args length:sizeof(args) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            float* c = (float*)bC.contents;
            float max_err = 0.0f;
            for (uint32_t m=0;m<M;++m) for (uint32_t n=0;n<N;++n) {
                float ref = 0.0f;
                for (uint32_t g=0;g<K/128;++g) {
                    float acc = 0.0f;
                    for (uint32_t k=0;k<128;++k) {
                        uint32_t u = uint32_t(a[m*K+g*128+k])<<16; float af; memcpy(&af,&u,4);
                        acc += af * float(w[n*K+g*128+k]);
                    }
                    ref += acc * float(s[g*N+n]);
                }
                max_err = fmaxf(max_err, fabsf(c[m*N+n] - ref));
            }
            printf("HW int8_t NAX accuracy max_err = %.6f\n", max_err);
        }

        // 2. Cold-DRAM benchmarks
        auto priv = [&](size_t sz){ return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> bx = priv(16*19968*2), W = priv(2ULL*1024*1024*1024), S = priv(256ULL*1024*1024), bsk = priv(128ULL*1024*1024);

        // K+V (256x6656) HW I8 SK=4,8,16 + Q+Gate (4096x6656) I4 SK=4 concurrently!
        for (uint32_t kv_sk : {4u, 8u, 16u}) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto t0 = std::chrono::steady_clock::now();
            for (int it=0; it<52; ++it) {
                NSUInteger w = (size_t)(it % 32) * 32ULL * 1024 * 1024;
                struct Args { uint32_t M,N,K,sk; };
                Args qa{16,4096,6656,4}, ka{16,256,6656,kv_sk};
                [enc setComputePipelineState:p4];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:bsk offset:0 atIndex:3]; [enc setBytes:&qa length:sizeof(qa) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc setBuffer:W offset:w+14*1024*1024 atIndex:1]; [enc setBuffer:bsk offset:1*1024*1024 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc setComputePipelineState:p8];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:W offset:w+28*1024*1024 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:bsk offset:2*1024*1024 atIndex:3]; [enc setBytes:&ka length:sizeof(ka) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4,1,kv_sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc setBuffer:W offset:w+30*1024*1024 atIndex:1]; [enc setBuffer:bsk offset:3*1024*1024 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(4,1,kv_sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count();
            printf("Q+Gate(I4 SK=4) + K+V(HW I8 SK=%2u) x52 = %5.2f ms (%.3f ms/layer)\n", kv_sk, ms, ms/52.0);
        }

        // LM_head (202048x6656) HW I8 SK=1 vs SK=2
        for (uint32_t sk : {1u, 2u}) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto t0 = std::chrono::steady_clock::now();
            for (int r=0; r<5; ++r) {
                struct Args { uint32_t M,N,K,sk; } la{16,202048,6656,sk};
                [enc setComputePipelineState:p8];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:W offset:0 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:bsk offset:0 atIndex:3]; [enc setBytes:&la length:sizeof(la) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((202048+63)/64,1,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count()/5.0;
            printf("LM_head(HW I8 202048x6656, SK=%u) = %5.3f ms (%.1f GB/s)\n", sk, ms, 1.365 / (ms*1e-3));
        }

        // MLP Down (6656x19968) HW I4 SK=8,12,16
        for (uint32_t sk : {8u, 12u, 16u}) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            auto t0 = std::chrono::steady_clock::now();
            for (int it=0; it<32; ++it) {
                NSUInteger w = (size_t)(it % 24) * 72ULL * 1024 * 1024;
                struct Args { uint32_t M,N,K,sk; } da{16,6656,19968,sk};
                [enc setComputePipelineState:p4];
                [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:bsk offset:0 atIndex:3]; [enc setBytes:&da length:sizeof(da) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(104,1,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count() / 32.0 * 52.0;
            printf("MLP Down(HW I4 6656x19968, SK=%2u) x52 = %5.2f ms (%.3f ms/layer)\n", sk, ms, ms/52.0);
        }
    }
    return 0;
}
