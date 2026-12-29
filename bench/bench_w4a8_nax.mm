#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../shaders/mg_common.h"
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

#define DEF_W4A8(NAME, BM, BN, BK, NSG) \
[[kernel, max_total_threads_per_threadgroup((NSG)*32)]] \
void NAME(device int8_t* A [[buffer(0)]], device const float* Asc [[buffer(1)]], \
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
        _Pragma("clang loop unroll(full)") \
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(float(gT[i]), float(sr[idx[0]]), acc[i]); } \
    } \
    _Pragma("clang loop unroll(full)") \
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] *= Asc[m0 + idx[1]]; } \
    device float* dst = P + ulong(sp) * a.M * a.N; \
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M))); \
    acc.store(tOut.slice<BN, BM>(n0, m0)); \
}

DEF_W4A8(w4a8_16x32_sg2, 16, 32, 128, 2)
DEF_W4A8(w4a8_16x64_sg4, 16, 64, 128, 4)
DEF_W4A8(w4a8_32x32_sg2, 32, 32, 128, 2)
DEF_W4A8(w4a8_32x64_sg4, 32, 64, 128, 4)
DEF_W4A8(w4a8_64x64_sg4, 64, 64, 128, 4)
)METAL";

int main(){
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLCompileOptions* o=[MTLCompileOptions new]; o.languageVersion=MTLLanguageVersion4_0; o.mathMode=MTLMathModeFast;
    NSError* err=nil; id<MTLLibrary> lib=[dev newLibraryWithSource:@(SRC) options:o error:&err];
    if(!lib){ fprintf(stderr, "COMPILE ERR:\n%s\n", err.localizedDescription.UTF8String); return 1; }
    auto pso=[&](const char* n){ return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:&err]; };
    auto p1632=pso("w4a8_16x32_sg2"), p1664=pso("w4a8_16x64_sg4"), p3232=pso("w4a8_32x32_sg2"), p3264=pso("w4a8_32x64_sg4"), p6464=pso("w4a8_64x64_sg4");

    // 1. Exact numerical verification of int8_t x int4b_format -> int32_t!
    {
      const uint32_t M=32, N=64, K=256;
      id<MTLBuffer> bA=[dev newBufferWithLength:M*K options:MTLResourceStorageModeShared];
      id<MTLBuffer> bAs=[dev newBufferWithLength:M*4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bW=[dev newBufferWithLength:N*K/2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bWs=[dev newBufferWithLength:(K/128)*N*2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bP=[dev newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
      auto* Ap=(int8_t*)bA.contents; auto* Asp=(float*)bAs.contents; auto* Wp=(uint8_t*)bW.contents; auto* Wsp=(uint16_t*)bWs.contents;
      for(uint32_t i=0;i<M*K;++i) Ap[i]=(int8_t)(((i*37)%251)-125);
      for(uint32_t m=0;m<M;++m) Asp[m]=0.01f*(1+m%7);
      for(uint32_t i=0;i<N*K/2;++i) Wp[i]=(uint8_t)((i*73+19)&0xff);
      for(uint32_t i=0;i<(K/128)*N;++i) Wsp[i]=0x3C00; // half 1.0
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      MgGemmArgs a{M,N,K,1};
      [e setComputePipelineState:p3264]; [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bAs offset:0 atIndex:1]; [e setBuffer:bW offset:0 atIndex:2]; [e setBuffer:bWs offset:0 atIndex:3]; [e setBuffer:bP offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      float max_err=0.f; auto* Pp=(float*)bP.contents;
      for(uint32_t m=0;m<M;++m) for(uint32_t n=0;n<N;++n){
        int32_t acc=0;
        for(uint32_t k=0;k<K;++k){
          uint8_t b=Wp[n*(K/2)+(k>>1)];
          int nib=(k&1)?(b>>4):(b&0xf);
          if(nib>=8) nib-=16;
          acc += (int32_t)Ap[m*K+k] * nib;
        }
        float ref = (float)acc * Asp[m];
        max_err = fmaxf(max_err, fabsf(Pp[m*N+n] - ref));
      }
      printf("W4A8 (int8_t x int4b_format -> int32_t) NUMERICAL CHECK: max_abs_err = %.6f\n\n", max_err);
    }

    const size_t ARENA = 2ULL*1024*1024*1024;
    id<MTLBuffer> W = [dev newBufferWithLength:ARENA options:MTLResourceStorageModeShared];
    id<MTLBuffer> S = [dev newBufferWithLength:128ULL*1024*1024 options:MTLResourceStorageModeShared];
    std::memset(W.contents, 0x33, ARENA); std::memset(S.contents, 0x3C, 128ULL*1024*1024);
    id<MTLBuffer> A = [dev newBufferWithLength:512*19968 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> As= [dev newBufferWithLength:512*4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> P = [dev newBufferWithLength:128ULL*1024*1024 options:MTLResourceStorageModePrivate];

    auto bench=[&](const char* lbl, int reps, double mult, double flops, void (^fn)(id<MTLComputeCommandEncoder> e, int i)){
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
      printf("  %-44s : %6.3f ms | %5.1f TOPS | x%.0f = %6.2f ms\n", lbl, ms, (flops/1e12)/(ms/1e3), mult, ms*mult);
    };

    printf("=== MLP Gate+Up (2x 19968x6656): W4A8 Tiles ===\n");
    bench("M= 16 16x32 sg2 SK=8", 14, 52, 2.0*2*16*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p1632]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(624,1,8) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:8*16*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(624,1,8) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    });
    bench("M= 16 16x64 sg4 SK=8", 14, 52, 2.0*2*16*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{16,19968,6656,8};
      [e setComputePipelineState:p1664]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:8*16*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M= 32 32x32 sg2 SK=4", 14, 52, 2.0*2*32*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{32,19968,6656,4};
      [e setComputePipelineState:p3232]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(624,1,4) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:4*32*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(624,1,4) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    });
    bench("M= 32 32x64 sg4 SK=4", 14, 52, 2.0*2*32*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{32,19968,6656,4};
      [e setComputePipelineState:p3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:4*32*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M= 64 32x64 sg4 SK=4", 14, 52, 2.0*2*64*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{64,19968,6656,4};
      [e setComputePipelineState:p3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,2,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:4*64*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,2,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M= 64 64x64 sg4 SK=4", 14, 52, 2.0*2*64*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{64,19968,6656,4};
      [e setComputePipelineState:p6464]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:4*64*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,1,4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M=512 64x64 sg4 SK=1 (Prefill!)", 14, 52, 2.0*2*512*19968*6656, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024; MgGemmArgs a{512,19968,6656,1};
      [e setComputePipelineState:p6464]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:off atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(312,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:2]; [e setBuffer:P offset:512*19968*4 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(312,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });

    printf("\n=== MLP Down (6656x19968): W4A8 Tiles ===\n");
    bench("M= 16 16x64 sg4 SK=16", 28, 52, 2.0*16*6656*19968, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{16,6656,19968,16};
      [e setComputePipelineState:p1664]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:(NSUInteger)(i%28)*70ULL*1024*1024 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(104,1,16) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M= 32 32x64 sg4 SK=8", 28, 52, 2.0*32*6656*19968, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{32,6656,19968,8};
      [e setComputePipelineState:p3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:(NSUInteger)(i%28)*70ULL*1024*1024 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(104,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M= 64 64x64 sg4 SK=8", 28, 52, 2.0*64*6656*19968, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{64,6656,19968,8};
      [e setComputePipelineState:p6464]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:(NSUInteger)(i%28)*70ULL*1024*1024 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(104,1,8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
    bench("M=512 64x64 sg4 SK=1 (Prefill!)", 28, 52, 2.0*512*6656*19968, ^(id<MTLComputeCommandEncoder> e, int i){
      MgGemmArgs a{512,6656,19968,1};
      [e setComputePipelineState:p6464]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:As offset:0 atIndex:1]; [e setBuffer:W offset:(NSUInteger)(i%28)*70ULL*1024*1024 atIndex:2]; [e setBuffer:S offset:0 atIndex:3]; [e setBuffer:P offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(104,8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    });
  }
  return 0;
}
