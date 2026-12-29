#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/mgq_format.hpp"
#include "../shaders/mg_common.h"
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

static std::string read_text(const std::string& p) {
    std::ifstream ifs(p); std::ostringstream oss; oss << ifs.rdbuf(); return oss.str();
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::string sdir = "shaders";
        auto strip = [](std::string s) { size_t p = s.find("#include \"mg_common.h\""); if (p != std::string::npos) s.replace(p, 22, ""); return s; };
        std::string src = read_text(sdir + "/mg_common.h") + "\n" + strip(read_text(sdir + "/mg_quant_nax.metal"));
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
        id<MTLComputePipelineState> p_q4_gemv = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_q4_g64_gemv"] error:&err];
        id<MTLComputePipelineState> p_q4_nax16 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_q4_g64_nax_16x64"] error:&err];
        id<MTLComputePipelineState> p_q4_nax64 = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_q4_g64_nax_64x64"] error:&err];

        // Allocate synthetic Q4_G64 matrix matching Down/Gate (N=19968, K=6656 -> 74.7 MB)
        const uint32_t N = 19968, K = 6656;
        size_t q_bytes = (size_t)N * (K / 2);
        size_t sb_bytes = (size_t)N * (K / 64) * 4;
        id<MTLBuffer> bA = [dev newBufferWithLength:(size_t)256 * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQ = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSB = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:(size_t)256 * N * 2 options:MTLResourceStorageModePrivate];
        memset(bA.contents, 0x3C, (size_t)256 * K * 2);
        memset(bQ.contents, 0x55, q_bytes);
        memset(bSB.contents, 0x3C, sb_bytes);

        auto bench = [&](const char* name, id<MTLComputePipelineState> pso, uint32_t M, MTLSize grid, MTLSize tg) {
            MgGemmArgs a{M, N, K, 1};
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ offset:0 atIndex:1];
                [e setBuffer:bSB offset:0 atIndex:2]; [e setBuffer:bC offset:0 atIndex:3];
                [e setBytes:&a length:sizeof(a) atIndex:4];
                [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 40;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:bA offset:0 atIndex:0]; [e setBuffer:bQ offset:0 atIndex:1];
            [e setBuffer:bSB offset:0 atIndex:2]; [e setBuffer:bC offset:0 atIndex:3];
            [e setBytes:&a length:sizeof(a) atIndex:4];
            for (int i = 0; i < iters; ++i) [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            double gb = (q_bytes + sb_bytes) / 1e9;
            printf("  %-24s M=%3u: %6.3f ms | eff BW = %6.1f GB/s | %5.2f TFLOPS\n",
                   name, M, ms, gb / (ms * 1e-3), (2.0 * M * N * K) / (ms * 1e-3) / 1e12);
        };

        printf("=== Q4_G64 Kernel Speed (N=19968, K=6656, 74.7 MB weights) ===\n");
        bench("mg_q4_g64_gemv",      p_q4_gemv,  1,   MTLSizeMake(N/16, 1, 1), MTLSizeMake(256, 1, 1));
        bench("mg_q4_g64_nax_16x64", p_q4_nax16, 16,  MTLSizeMake(N/64, 1, 1), MTLSizeMake(128, 1, 1));
        bench("mg_q4_g64_nax_64x64", p_q4_nax64, 64,  MTLSizeMake(N/64, 1, 1), MTLSizeMake(128, 1, 1));
        bench("mg_q4_g64_nax_64x64", p_q4_nax64, 256, MTLSizeMake(N/64, 4, 1), MTLSizeMake(128, 1, 1));
    }
    return 0;
}
