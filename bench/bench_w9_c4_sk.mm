#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../shaders/mg_common.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

static std::string rd(const std::string& p){ std::ifstream f(p); std::ostringstream s; s<<f.rdbuf(); return s.str(); }
static std::string si(std::string s){ auto p=s.find("#include \"mg_common.h\""); if(p!=std::string::npos) s.replace(p,22,""); return s; }

static const char* EXTRA = R"METAL(
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_i4_32x32x128_sk(
    device bfloat* A [[buffer(0)]], device uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MgGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 32, m0 = int(tg.y) * 32, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<2>> op;
    auto sA0 = tA.slice<128, 32>(0, m0); auto sB0 = tB.slice<128, 32>(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA = tA.slice<128, 32>(k, m0); auto sB = tB.slice<128, 32>(k, n0);
        op.run(sA, sB, gT);
        device const half* sr = S + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(gT[i], float(sr[idx[0]]), acc[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    acc.store(tOut.slice<32, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i4_32x64x128_sk(
    device bfloat* A [[buffer(0)]], device uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MgGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 32, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<128, 32>(0, m0); auto sB0 = tB.slice<128, 64>(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA = tA.slice<128, 32>(k, m0); auto sB = tB.slice<128, 64>(k, n0);
        op.run(sA, sB, gT);
        device const half* sr = S + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(gT[i], float(sr[idx[0]]), acc[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    acc.store(tOut.slice<64, 32>(n0, m0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_i4_16x64x128_sk(
    device bfloat* A [[buffer(0)]], device uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MgGemmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64, m0 = int(tg.y) * 16, sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;
    const uint G = a.K >> 7, gp = (G + a.split_k - 1u) / a.split_k, g0 = uint(sp) * gp, g1 = min(G, g0 + gp);
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    constexpr auto desc = matmul2d_descriptor(16, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA0 = tA.slice<128, 16>(0, m0); auto sB0 = tB.slice<128, 64>(0, n0);
    auto acc = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    auto gT  = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        int k = int(g << 7);
        auto sA = tA.slice<128, 16>(k, m0); auto sB = tB.slice<128, 64>(k, n0);
        op.run(sA, sB, gT);
        device const half* sr = S + ulong(g) * a.N + uint(n0);
        #pragma clang loop unroll(full)
        for (int i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) { auto idx = acc.get_multidimensional_index(i); acc[i] = fma(gT[i], float(sr[idx[0]]), acc[i]); }
    }
    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    acc.store(tOut.slice<64, 16>(n0, m0));
}
)METAL";

int main(){
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    std::string src = rd("shaders/mg_common.h")+"\n"+si(rd("shaders/mg_quant_nax.metal"))+"\n"+EXTRA;
    MTLCompileOptions* o=[MTLCompileOptions new]; o.languageVersion=MTLLanguageVersion4_0; o.mathMode=MTLMathModeFast;
    NSError* err=nil; id<MTLLibrary> lib=[dev newLibraryWithSource:@(src.c_str()) options:o error:&err];
    if(!lib){ fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
    auto pso=[&](const char* n){ return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:&err]; };

    auto p_cur  = pso("mg_i4_g128_hw_nax_64x64"); // current 32x32x128 sg2 SK=1
    auto p_32sk = pso("mg_i4_32x32x128_sk");
    auto p_3264 = pso("mg_i4_32x64x128_sk");
    auto p_1664 = pso("mg_i4_16x64x128_sk");
    auto p_red  = pso("mg_splitk_reduce_bf16");
    auto p_rswi = pso("mg_splitk_reduce_swiglu");

    auto priv=[&](size_t s){ return [dev newBufferWithLength:s options:MTLResourceStorageModePrivate]; };
    auto shrd=[&](size_t s){ id<MTLBuffer> b=[dev newBufferWithLength:s options:MTLResourceStorageModeShared]; std::memset(b.contents, 0x22, s); return b; };
    id<MTLBuffer> W=shrd(2ULL*1024*1024*1024), S=shrd(128ULL*1024*1024);
    id<MTLBuffer> A=priv(128*19968*2), Y=priv(128*19968*2), Y2=priv(128*19968*2), P=priv(128ULL*1024*1024);

    auto bench=[&](const char* lbl, int reps, void (^fn)(id<MTLComputeCommandEncoder> e, int i)){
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
      printf("  %-52s : %6.3f ms | x52 = %6.2f ms\n", lbl, ms, ms*52.0);
    };

    printf("=== C=4 (M=64) Q+Gate (2x 4096x6656) ===\n");
    bench("Current 32x32x128 SK=1", 40, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%40)*32ULL*1024*1024;
      MgGemmArgs a{64,4096,6656,1};
      [e setComputePipelineState:p_cur]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:Y offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(128,2,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      [e setBuffer:W offset:off+14*1024*1024 atIndex:1]; [e setBuffer:Y2 offset:0 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(128,2,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    });
    for (uint32_t sk : {2u, 4u}) {
      char buf[96];
      snprintf(buf, sizeof(buf), "32x32x128 sg2 SK=%u (+reduce)", sk);
      bench(buf, 40, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%40)*32ULL*1024*1024, ps=(NSUInteger)sk*64*4096*4;
        MgGemmArgs a{64,4096,6656,sk};
        [e setComputePipelineState:p_32sk]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(128,2,sk) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e setBuffer:W offset:off+14*1024*1024 atIndex:1]; [e setBuffer:P offset:ps atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(128,2,sk) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e setBuffer:P offset:ps atIndex:0]; [e setBuffer:Y2 offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
      snprintf(buf, sizeof(buf), "32x64x128 sg4 SK=%u (+reduce)", sk);
      bench(buf, 40, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%40)*32ULL*1024*1024, ps=(NSUInteger)sk*64*4096*4;
        MgGemmArgs a{64,4096,6656,sk};
        [e setComputePipelineState:p_3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(64,2,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e setBuffer:W offset:off+14*1024*1024 atIndex:1]; [e setBuffer:P offset:ps atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(64,2,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e setBuffer:P offset:ps atIndex:0]; [e setBuffer:Y2 offset:0 atIndex:1];
        [e dispatchThreadgroups:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
    }

    printf("\n=== C=4 (M=64) O_proj (6656x4096) ===\n");
    bench("Current 32x32x128 SK=1", 40, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%40)*16ULL*1024*1024;
      MgGemmArgs a{64,6656,4096,1};
      [e setComputePipelineState:p_cur]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:Y offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(208,2,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    });
    for (uint32_t sk : {2u, 4u}) {
      char buf[96];
      snprintf(buf, sizeof(buf), "32x32x128 sg2 SK=%u (+reduce)", sk);
      bench(buf, 40, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%40)*16ULL*1024*1024;
        MgGemmArgs a{64,6656,4096,sk};
        [e setComputePipelineState:p_32sk]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(208,2,sk) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(416,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
      snprintf(buf, sizeof(buf), "32x64x128 sg4 SK=%u (+reduce)", sk);
      bench(buf, 40, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%40)*16ULL*1024*1024;
        MgGemmArgs a{64,6656,4096,sk};
        [e setComputePipelineState:p_3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(104,2,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(416,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
    }

    printf("\n=== C=4 (M=64) MLP Gate+Up (2x 19968x6656) ===\n");
    bench("Current 32x32x128 SK=1", 14, ^(id<MTLComputeCommandEncoder> e, int i){
      NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024;
      MgGemmArgs a{64,19968,6656,1};
      [e setComputePipelineState:p_cur]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:Y offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(624,2,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
      [e setBuffer:W offset:off+70*1024*1024 atIndex:1]; [e setBuffer:Y2 offset:0 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(624,2,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    });
    for (uint32_t sk : {2u, 4u}) {
      char buf[96];
      snprintf(buf, sizeof(buf), "32x32x128 sg2 SK=%u (+fused swiglu)", sk);
      bench(buf, 14, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024, ps=(NSUInteger)sk*64*19968*4;
        MgGemmArgs a{64,19968,6656,sk};
        [e setComputePipelineState:p_32sk]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(624,2,sk) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e setBuffer:W offset:off+70*1024*1024 atIndex:1]; [e setBuffer:P offset:ps atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(624,2,sk) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_rswi]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:P offset:ps atIndex:1]; [e setBuffer:Y offset:0 atIndex:2]; [e setBytes:&a length:sizeof(a) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1248,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
      snprintf(buf, sizeof(buf), "32x64x128 sg4 SK=%u (+fused swiglu)", sk);
      bench(buf, 14, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%14)*140ULL*1024*1024, ps=(NSUInteger)sk*64*19968*4;
        MgGemmArgs a{64,19968,6656,sk};
        [e setComputePipelineState:p_3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(312,2,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e setBuffer:W offset:off+70*1024*1024 atIndex:1]; [e setBuffer:P offset:ps atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(312,2,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_rswi]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:P offset:ps atIndex:1]; [e setBuffer:Y offset:0 atIndex:2]; [e setBytes:&a length:sizeof(a) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(1248,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
    }

    printf("\n=== C=4 (M=64) MLP Down (6656x19968) ===\n");
    for (uint32_t sk : {4u, 6u, 8u}) {
      char buf[96];
      snprintf(buf, sizeof(buf), "32x32x128 sg2 SK=%u (+reduce)", sk);
      bench(buf, 28, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%28)*70ULL*1024*1024;
        MgGemmArgs a{64,6656,19968,sk};
        [e setComputePipelineState:p_32sk]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(208,2,sk) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(416,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
      snprintf(buf, sizeof(buf), "32x64x128 sg4 SK=%u (+reduce)", sk);
      bench(buf, 28, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%28)*70ULL*1024*1024;
        MgGemmArgs a{64,6656,19968,sk};
        [e setComputePipelineState:p_3264]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(104,2,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(416,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
      snprintf(buf, sizeof(buf), "16x64x128 sg4 SK=%u (+reduce)", sk);
      bench(buf, 28, ^(id<MTLComputeCommandEncoder> e, int i){
        NSUInteger off=(NSUInteger)(i%28)*70ULL*1024*1024;
        MgGemmArgs a{64,6656,19968,sk};
        [e setComputePipelineState:p_1664]; [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:W offset:off atIndex:1]; [e setBuffer:S offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3]; [e setBytes:&a length:sizeof(a) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(104,4,sk) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [e setComputePipelineState:p_red]; [e setBuffer:P offset:0 atIndex:0]; [e setBuffer:Y offset:0 atIndex:1]; [e setBytes:&a length:sizeof(a) atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(416,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      });
    }
  }
  return 0;
}
