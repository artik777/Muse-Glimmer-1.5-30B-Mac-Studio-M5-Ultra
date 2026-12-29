#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

[[kernel, max_total_threads_per_threadgroup(128)]]
void check_i4(device bfloat* A [[buffer(0)]], device uchar* B [[buffer(1)]], device float* C [[buffer(2)]]) {
    using namespace mpp::tensor_ops;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(64, 16));
    auto tB = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(64, 64));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(64, 16));
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cTile = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cTile);
    cTile.store(tC);
}
)METAL";

static inline uint16_t f2bf(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16); }

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new]; opts.languageVersion = MTLLanguageVersion4_0;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:opts error:&err];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check_i4"] error:&err];
        id<MTLBuffer> bA = [dev newBufferWithLength:16*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bB = [dev newBufferWithLength:64*32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:16*64*4 options:MTLResourceStorageModeShared];
        memset(bA.contents, 0, 16*64*2); memset(bB.contents, 0, 64*32);
        uint16_t* pA = (uint16_t*)bA.contents;
        uint8_t* pB = (uint8_t*)bB.contents;
        // Row 0 of A: A[0, 0] = 1.0, A[0, 1] = 10.0; all other cols 0
        pA[0] = f2bf(1.0f); pA[1] = f2bf(10.0f);
        // For rows n=0..15 of B: put nibble n in low nibble (col 0) and (15-n) in high nibble (col 1)
        for (int n = 0; n < 16; ++n) pB[n * 32 + 0] = (uint8_t)((n & 0xF) | (((15 - n) & 0xF) << 4));
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bB offset:0 atIndex:1]; [e setBuffer:bC offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const float* pC = (const float*)bC.contents;
        for (int n = 0; n < 16; ++n) {
            int lo_signed = (n >= 8) ? (n - 16) : n;
            int hi_raw = 15 - n;
            int hi_signed = (hi_raw >= 8) ? (hi_raw - 16) : hi_raw;
            printf("n=%2d (lo=0x%x hi=0x%x): GPU=%.1f | expected(2s-comp)=%.1f\n",
                   n, n, hi_raw, pC[n], lo_signed * 1.0f + hi_signed * 10.0f);
        }
    }
    return 0;
}
