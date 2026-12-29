#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "shaders/mg_common.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const char* SRC = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct Args { uint M, N, K, split_k; };

// 1. W4A8_G128: int8_t [M, K] (per-128 group half scale Asc[G, M] or [M, G]) x int4b_format [N, K] -> float partial
#define DEF_W4A8_G128(NAME, BM, BN, BK, NSG) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device int8_t* A [[buffer(0)]], device const half* Asc [[buffer(1)]], \
          device uchar* W [[buffer(2)]], device const half* Wsc [[buffer(3)]], \
          device float* P [[buffer(4)]], constant Args& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    using namespace mpp::tensor_ops; \
    const int n0 = int(tg.x) * (BN), m0 = int(tg.y) * (BM), sp = int(tg.z); \
    if (m0 >= int(a.M) || n0 >= int(a.N)) return; \
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp); \
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M))); \
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N))); \
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply); \
    matmul2d<desc, execution_simdgroups<NSG>> op; \
    auto sA0 = tA.slice<BK, BM>(0, m0); auto sB0 = tB.slice<BK, BN>(0, n0); \
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>(); \
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f; \
    for (uint g = g0; g < g1; ++g) { \
        int k = int(g << 7); \
        auto sA = tA.slice<BK, BM>(k, m0); auto sB = tB.slice<BK, BN>(k, n0); \
        op.run(sA, sB, gT); \
        device const half* sr = Wsc + ulong(g) * a.N + uint(n0); \
        device const half* ar = Asc + ulong(g) * a.M + uint(m0); \
        _Pragma("clang loop unroll(full)") \
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { \
            auto idx = acc.get_multidimensional_index(i); \
            acc[i] = fma(float(gT[i]), float(sr[idx[0]]) * float(ar[idx[1]]), acc[i]); \
        } \
    } \
    device float* dst = P + ulong(sp) * a.M * a.N; \
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M))); \
    acc.store(tOut.slice<BN, BM>(n0, m0)); \
}

// 2. W8A8_G128: int8_t x int8_t -> int32_t NAX!
#define DEF_W8A8_G128(NAME, BM, BN, BK, NSG) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device int8_t* A [[buffer(0)]], device const half* Asc [[buffer(1)]], \
          device int8_t* W [[buffer(2)]], device const half* Wsc [[buffer(3)]], \
          device float* P [[buffer(4)]], constant Args& a [[buffer(5)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    using namespace mpp::tensor_ops; \
    const int n0 = int(tg.x) * (BN), m0 = int(tg.y) * (BM), sp = int(tg.z); \
    if (m0 >= int(a.M) || n0 >= int(a.N)) return; \
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp); \
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M))); \
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N))); \
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply); \
    matmul2d<desc, execution_simdgroups<NSG>> op; \
    auto sA0 = tA.slice<BK, BM>(0, m0); auto sB0 = tB.slice<BK, BN>(0, n0); \
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>(); \
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f; \
    for (uint g = g0; g < g1; ++g) { \
        int k = int(g << 7); \
        auto sA = tA.slice<BK, BM>(k, m0); auto sB = tB.slice<BK, BN>(k, n0); \
        op.run(sA, sB, gT); \
        device const half* sr = Wsc + ulong(g) * a.N + uint(n0); \
        device const half* ar = Asc + ulong(g) * a.M + uint(m0); \
        _Pragma("clang loop unroll(full)") \
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { \
            auto idx = acc.get_multidimensional_index(i); \
            acc[i] = fma(float(gT[i]), float(sr[idx[0]]) * float(ar[idx[1]]), acc[i]); \
        } \
    } \
    device float* dst = P + ulong(sp) * a.M * a.N; \
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M))); \
    acc.store(tOut.slice<BN, BM>(n0, m0)); \
}

// 3. Baseline W4A16 & W8A16 for apples-to-apples comparison
#define DEF_W4A16(NAME, BM, BN, BK, NSG) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device bfloat* A [[buffer(0)]], device uchar* W [[buffer(1)]], device const half* Wsc [[buffer(2)]], \
          device float* P [[buffer(3)]], constant Args& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    using namespace mpp::tensor_ops; \
    const int n0 = int(tg.x) * (BN), m0 = int(tg.y) * (BM), sp = int(tg.z); \
    if (m0 >= int(a.M) || n0 >= int(a.N)) return; \
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp); \
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M))); \
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N))); \
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply); \
    matmul2d<desc, execution_simdgroups<NSG>> op; \
    auto sA0 = tA.slice<BK, BM>(0, m0); auto sB0 = tB.slice<BK, BN>(0, n0); \
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f; \
    for (uint g = g0; g < g1; ++g) { \
        int k = int(g << 7); \
        auto sA = tA.slice<BK, BM>(k, m0); auto sB = tB.slice<BK, BN>(k, n0); \
        op.run(sA, sB, gT); \
        device const half* sr = Wsc + ulong(g) * a.N + uint(n0); \
        _Pragma("clang loop unroll(full)") \
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(gT[i], float(sr[idx[0]]), acc[i]); } \
    } \
    device float* dst = P + ulong(sp) * a.M * a.N; \
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M))); \
    acc.store(tOut.slice<BN, BM>(n0, m0)); \
}

#define DEF_W8A16(NAME, BM, BN, BK, NSG) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device bfloat* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* Wsc [[buffer(2)]], \
          device float* P [[buffer(3)]], constant Args& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]]) { \
    using namespace mpp::tensor_ops; \
    const int n0 = int(tg.x) * (BN), m0 = int(tg.y) * (BM), sp = int(tg.z); \
    if (m0 >= int(a.M) || n0 >= int(a.N)) return; \
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp); \
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M))); \
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N))); \
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply); \
    matmul2d<desc, execution_simdgroups<NSG>> op; \
    auto sA0 = tA.slice<BK, BM>(0, m0); auto sB0 = tB.slice<BK, BN>(0, n0); \
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>(); \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f; \
    for (uint g = g0; g < g1; ++g) { \
        int k = int(g << 7); \
        auto sA = tA.slice<BK, BM>(k, m0); auto sB = tB.slice<BK, BN>(k, n0); \
        op.run(sA, sB, gT); \
        device const half* sr = Wsc + ulong(g) * a.N + uint(n0); \
        _Pragma("clang loop unroll(full)") \
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(gT[i], float(sr[idx[0]]), acc[i]); } \
    } \
    device float* dst = P + ulong(sp) * a.M * a.N; \
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M))); \
    acc.store(tOut.slice<BN, BM>(n0, m0)); \
}

// 4. Fused Split-K Reduce + SwiGLU + Zero-Barrier Simdgroup-Local I8_G128 Quant!
//    Grid: (N/128 = 156, M = 16, 1) -> 2,496 TGs? Or 8 groups/TG: Grid(20, M, 1) TG(256)!
//    Each simdgroup (32 threads) handles 1 group of 128 elements (4 elements/thread)!
[[kernel, max_total_threads_per_threadgroup(256)]]
void swiglu_i8_g128(
    device const float4* pg [[buffer(0)]],
    device const float4* pu [[buffer(1)]],
    device char4* out_i8 [[buffer(2)]],
    device half*  out_sc [[buffer(3)]], // [G, M] transposed so Asc + g*M + m0 is contiguous!
    constant Args& a [[buffer(4)]],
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
    float4 gv = pg[idx4], uv = pu[idx4];
    for (uint sp = 1u; sp < a.split_k; ++sp) {
        gv += pg[ulong(sp) * stride4 + idx4];
        uv += pu[ulong(sp) * stride4 + idx4];
    }
    float4 v = float4(
        (gv.x / (1.0f + exp(-gv.x))) * uv.x,
        (gv.y / (1.0f + exp(-gv.y))) * uv.y,
        (gv.z / (1.0f + exp(-gv.z))) * uv.z,
        (gv.w / (1.0f + exp(-gv.w))) * uv.w);
    float am = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    am = simd_max(am);
    float sc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    out_i8[idx4] = char4(
        int8_t(rint(clamp(v.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(v.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) out_sc[ulong(g) * a.M + m] = half(sc);
}

DEF_W4A8_G128(w4a8_16x64_sg4, 16, 64, 128, 4)
DEF_W4A8_G128(w4a8_16x64_sg2, 16, 64, 128, 2)
DEF_W4A8_G128(w4a8_32x64_sg4, 32, 64, 128, 4)
DEF_W8A8_G128(w8a8_16x64_sg4, 16, 64, 128, 4)
DEF_W4A16(w4a16_16x64_sg4, 16, 64, 128, 4)
DEF_W4A16(w4a16_16x32_sg2, 16, 32, 128, 2)
DEF_W8A16(w8a16_16x64_sg4, 16, 64, 128, 4)
)METAL";

int main(){
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLCompileOptions* o=[MTLCompileOptions new]; o.languageVersion=MTLLanguageVersion4_0; o.mathMode=MTLMathModeFast;
    NSError* err=nil; id<MTLLibrary> lib=[dev newLibraryWithSource:@(SRC) options:o error:&err];
    if(!lib){ fprintf(stderr, "COMPILE ERR:\n%s\n", err.localizedDescription.UTF8String); return 1; }
    auto pso=[&](const char* n){ return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:&err]; };
    auto p_w4a8_64s4=pso("w4a8_16x64_sg4"), p_w4a8_64s2=pso("w4a8_16x64_sg2"), p_w4a8_3264=pso("w4a8_32x64_sg4");
    auto p_w8a8_64s4=pso("w8a8_16x64_sg4");
    auto p_w4a16_64s4=pso("w4a16_16x64_sg4"), p_w4a16_32s2=pso("w4a16_16x32_sg2"), p_w8a16_64s4=pso("w8a16_16x64_sg4");
    auto p_swi_i8=pso("swiglu_i8_g128");

    // Numerical check for W8A8_G128 (int8_t x int8_t -> int32_t)!
    {
      const uint32_t M=16, N=64, K=256;
      id<MTLBuffer> bA=[dev newBufferWithLength:M*K options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAs=[dev newBufferWithLength:(K/128)*M*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW=[dev newBufferWithLength:N*K options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWs=[dev newBufferWithLength:(K/128)*N*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bP=[dev newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
      auto* Ap=(int8_t*)bA.contents; auto* Asp=(__fp16*)bAs.contents; auto* Wp=(int8_t*)bW.contents; auto* Wsp=(__fp16*)bWs.contents;
      for(uint32_t i=0;i<M*K;++i) Ap[i]=(int8_t)(((i*37)%251)-125);
      for(uint32_t i=0;i<(K/128)*M;++i) Asp[i]=(__fp16)(0.01f*(1+(i%7)));
      for(uint32_t i=0;i<N*K;++i) Wp[i]=(int8_t)(((i*73+19)%251)-125);
      for(uint32_t i=0;i<(K/128)*N;++i) Wsp[i]=(__fp16)(0.02f*(1+(i%5)));
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      MgGemmArgs a{M,N,K,1};
      [e setComputePipelineState:p_w8a8_64s4]; [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bAs offset:0 atIndex:1]; [e setBuffer:bW offset:0 atIndex:2]; [e setBuffer:bWs offset:0 atIndex:3]; [e setBuffer:bP offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      float max_err=0.f; auto* Pp=(float*)bP.contents;
      for(uint32_t m=0;m<M;++m) for(uint32_t n=0;n<N;++n){
        float ref=0.f;
        for(uint32_t g=0;g<K/128;++g){
          int32_t acc=0;
          for(uint32_t k=g*128;k<(g+1)*128;++k) acc+=(int32_t)Ap[m*K+k]*(int32_t)Wp[n*K+k];
          ref += (float)acc * (float)Wsp[g*N+n] * (float)Asp[g*M+m];
        }
        max_err=fmaxf(max_err, fabsf(Pp[m*N+n]-ref));
      }
      printf("W8A8_G128 (int8_t x int8_t -> int32_t) NUMERICAL CHECK: max_abs_err = %.6f\n\n", max_err);
    }

    const size_t ARENA = 2ULL*1024*1024*1024;
    id<MTLBuffer> W=[dev newBufferWithLength:ARENA options:MTLResourceStorageModeShared];
    id<MTLBuffer> S=[dev newBufferWithLength:128ULL*1024*1024 options:MTLResourceStorageModeShared];
    std::memset(W.contents, 0x33, ARENA); std::memset(S.contents, 0x3C, 128ULL*1024*1024);
    id<MTLBuffer> A16=[dev newBufferWithLength:64*19968*2 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> A8 =[dev newBufferWithLength:64*19968   options:MTLResourceStorageModePrivate];
    id<MTLBuffer> As =[dev newBufferWithLength:64*256*2   options:MTLResourceStorageModePrivate];
    id<MTLBuffer> P  =[dev newBufferWithLength:96ULL*1024*1024 options:MTLResourceStorageModePrivate];

    // Pre-warm clock
    {
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p_w4a16_64s4]; [e setBuffer:A16 offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      for(int k=0;k<8;++k) [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }

    auto bench=[&](const char* lbl, int reps, double mult, void (^fn)(id<MTLComputeCommandEncoder> e, int i)){
      for(int w=0;w<2;++w){
        id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for(int i=0;i<reps;++i){ fn(e,i); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      }
      auto t0=std::chrono::steady_clock::now();
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      for(int i=0;i<reps;++i){ fn(e,i); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count()/reps;
      printf("  %-46s : %6.3f ms | x%.0f = %6.2f ms\n", lbl, ms, mult, ms*mult);
    };

    printf("=== M=16 MLP Gate+Up (2x 19968x6656) ===\n");
    bench("W4A16 16x64 sg4 SK=8", 14, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p_w4a16_64s4]; [e setBuffer:A16 offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:1]; [e setBuffer:P offset:8*16*19968*4 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W4A8_G128 16x64 sg4 SK=8", 14, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p_w4a8_64s4]; [e setBuffer:A8 offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:8*16*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W4A8_G128 16x64 sg2 SK=8", 14, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p_w4a8_64s2]; [e setBuffer:A8 offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:8*16*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    });
    bench("Fused swiglu_i8_g128 (SK=8, 16x19968)", 32, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p_swi_i8]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:P offset:8*16*19968*4 atIndex:1]; [e setBuffer:A8 offset:0 atIndex:2]; [e setBuffer:As offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(20,16,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    });

    printf("\n=== M=16 MLP Down (6656x19968) ===\n");
    bench("W4A16 16x64 sg4 SK=16", 28, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,6656,19968,16};
      [e setComputePipelineState:p_w4a16_64s4]; [e setBuffer:A16 offset:0 atIndex:0]; [e setBuffer:W offset:(NSUInteger)(i%28)*70ULL*1024*1024 atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(104,1,16) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W4A8_G128 16x64 sg4 SK=16", 28, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,6656,19968,16};
      [e setComputePipelineState:p_w4a8_64s4]; [e setBuffer:A8 offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:(NSUInteger)(i%28)*70ULL*1024*1024 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(104,1,16) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });

    printf("\n=== M=16 Q+Gate (2x 4096x6656) & O_proj (6656x4096) ===\n");
    bench("W4A16 Q+Gate 16x64 sg4 SK=4", 24, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%24)*32ULL*1024*1024; MgGemmArgs a{16,4096,6656,4};
      [e setComputePipelineState:p_w4a16_64s4]; [e setBuffer:A16 offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(64,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+16*1024*1024 atIndex:1]; [e setBuffer:P offset:4*16*4096*4 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(64,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W4A8_G128 Q+Gate 16x64 sg4 SK=4", 24, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%24)*32ULL*1024*1024; MgGemmArgs a{16,4096,6656,4};
      [e setComputePipelineState:p_w4a8_64s4]; [e setBuffer:A8 offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(64,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+16*1024*1024 atIndex:2]; [e setBuffer:P offset:4*16*4096*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(64,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W4A16 O_proj 16x64 sg4 SK=4", 24, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,6656,4096,4};
      [e setComputePipelineState:p_w4a16_64s4]; [e setBuffer:A16 offset:0 atIndex:0]; [e setBuffer:W offset:(NSUInteger)(i%24)*16ULL*1024*1024 atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(104,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W4A8_G128 O_proj 16x64 sg4 SK=4", 24, 52, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,6656,4096,4};
      [e setComputePipelineState:p_w4a8_64s4]; [e setBuffer:A8 offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:(NSUInteger)(i%24)*16ULL*1024*1024 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(104,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });

    printf("\n=== M=16 LM_head (I8, 202048x6656) ===\n");
    bench("W8A16 LM_head 16x64 sg4 SK=2", 4, 1, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,202048,6656,2};
      [e setComputePipelineState:p_w8a16_64s4]; [e setBuffer:A16 offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(3157,1,2) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("W8A8_G128 LM_head 16x64 sg4 SK=2", 4, 1, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,202048,6656,2};
      [e setComputePipelineState:p_w8a8_64s4]; [e setBuffer:A8 offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:0 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(3157,1,2) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
  }
  return 0;
}
