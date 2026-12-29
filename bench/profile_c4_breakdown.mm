#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../shaders/mg_common.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

static std::string read_text(const std::string& p) { std::ifstream f(p); std::ostringstream s; s << f.rdbuf(); return s.str(); }
static std::string strip_inc(std::string s) { size_t p = s.find("#include \"mg_common.h\""); if (p!=std::string::npos) s.replace(p,22,""); return s; }

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::string src = read_text("shaders/mg_common.h") + "\n"
                        + strip_inc(read_text("shaders/mg_ops.metal")) + "\n"
                        + strip_inc(read_text("shaders/mg_attn.metal")) + "\n"
                        + strip_inc(read_text("shaders/mg_quant_nax.metal"));
        MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_0; o.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:o error:&err];
        if (!lib) { fprintf(stderr, "%s\n", err.localizedDescription.UTF8String); return 1; }
        auto pso = [&](const char* n){ return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@(n)] error:&err]; };

        auto p_i4_32 = pso("mg_i4_g128_hw_nax_64x64"); // 32x32x128 sg2
        auto p_i8_32 = pso("mg_i8_g128_hw_nax_64x64"); // 32x32x128 sg2
        auto p_i8_f32= pso("mg_i8_g128_hw_nax_32x32_f32");
        auto p_i4_sk = pso("mg_i4_g128_hw_nax_16x64_sk");
        auto p_i8_sk = pso("mg_i8_g128_hw_nax_16x64_sk");
        auto p_red   = pso("mg_splitk_reduce_bf16");
        auto p_swi   = pso("mg_swiglu");
        auto p_arg   = pso("mg_softcap_argmax");

        auto priv = [&](size_t sz){ return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> W = priv(1024ULL*1024*1024), S = priv(64ULL*1024*1024);
        id<MTLBuffer> A = priv(64*19968*2), Y1 = priv(64*19968*2), Y2 = priv(64*19968*2), P = priv(128ULL*1024*1024);
        id<MTLBuffer> blog_sh = [dev newBufferWithLength:64ULL*202048*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> blog_pr = priv(64ULL*202048*4);
        id<MTLBuffer> bout = priv(256);

        auto bench = [&](const char* lbl, int reps, double mult, void (^fn)(id<MTLComputeCommandEncoder> enc, int it)) {
            {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(enc, 0); [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int i = 0; i < reps; ++i) { fn(enc, i); [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            printf("  %-46s : %6.3f ms | x%.0f = %6.2f ms\n", lbl, ms, mult, ms * mult);
        };

        printf("\n=== C=4 (M=64) Component Breakdown ===\n");
        bench("1a. Q+Gate(I4 32x32) + K+V(I8 32x32) [CUR]", 26, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 16) * 32ULL * 1024 * 1024;
            MgGemmArgs qa{64, 4096, 6656, 1}, ka{64, 256, 6656, 1};
            [enc setComputePipelineState:p_i4_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4096/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc setBuffer:W offset:w+14*1024*1024 atIndex:1]; [enc setBuffer:Y2 offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4096/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc setComputePipelineState:p_i8_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w+28*1024*1024 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&ka length:sizeof(ka) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(256/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc setBuffer:W offset:w+30*1024*1024 atIndex:1]; [enc setBuffer:Y2 offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        });
        bench("1b. Q+Gate(I4 32x32) ONLY (no 16-TG K/V)", 26, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 16) * 32ULL * 1024 * 1024;
            MgGemmArgs qa{64, 4096, 6656, 1};
            [enc setComputePipelineState:p_i4_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&qa length:sizeof(qa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4096/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc setBuffer:W offset:w+14*1024*1024 atIndex:1]; [enc setBuffer:Y2 offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4096/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        });
        bench("1c. K+V ONLY (I8 32x32 SK=1, 16 TG) [CUR]", 26, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 32) * 4ULL * 1024 * 1024;
            MgGemmArgs ka{64, 256, 6656, 1};
            [enc setComputePipelineState:p_i8_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&ka length:sizeof(ka) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(256/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc setBuffer:W offset:w+2*1024*1024 atIndex:1]; [enc setBuffer:Y2 offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(256/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        });
        bench("1d. K+V ONLY (I8 16x64 SK=4, 64 TG!)", 26, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 32) * 4ULL * 1024 * 1024;
            MgGemmArgs ka{64, 256, 6656, 4};
            [enc setComputePipelineState:p_i8_sk];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:P offset:0 atIndex:3]; [enc setBytes:&ka length:sizeof(ka) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4, 4, 4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc setBuffer:W offset:w+2*1024*1024 atIndex:1]; [enc setBuffer:P offset:256*1024 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, 4, 4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t t4 = (64*256)>>2;
            [enc setComputePipelineState:p_red];
            [enc setBuffer:P offset:0 atIndex:0]; [enc setBuffer:Y1 offset:0 atIndex:1]; [enc setBytes:&ka length:sizeof(ka) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((t4+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc setBuffer:P offset:256*1024 atIndex:0]; [enc setBuffer:Y2 offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake((t4+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        });
        bench("2.  O_proj (I4 6656x4096 32x32 SK=1) [CUR]", 26, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 32) * 16ULL * 1024 * 1024;
            MgGemmArgs a{64, 6656, 4096, 1};
            [enc setComputePipelineState:p_i4_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(6656/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        });
        bench("3.  MLP Gate+Up (I4 32x32 SK=1) + SwiGLU [CUR]", 16, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 6) * 144ULL * 1024 * 1024;
            MgGemmArgs a{64, 19968, 6656, 1};
            [enc setComputePipelineState:p_i4_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(19968/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc setBuffer:W offset:w+70*1024*1024 atIndex:1]; [enc setBuffer:Y2 offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(19968/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t c4 = (64*19968)>>2;
            [enc setComputePipelineState:p_swi];
            [enc setBuffer:Y1 offset:0 atIndex:0]; [enc setBuffer:Y2 offset:0 atIndex:1]; [enc setBuffer:A offset:0 atIndex:2]; [enc setBytes:&c4 length:sizeof(c4) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((c4+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        });
        bench("4a. MLP Down (I4 6656x19968 32x32 SK=1) [CUR]", 16, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 12) * 72ULL * 1024 * 1024;
            MgGemmArgs a{64, 6656, 19968, 1};
            [enc setComputePipelineState:p_i4_32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:Y1 offset:0 atIndex:3]; [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(6656/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        });
        bench("4b. MLP Down (I4 6656x19968 16x64 SK=4)", 16, 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = (size_t)(it % 12) * 72ULL * 1024 * 1024;
            MgGemmArgs a{64, 6656, 19968, 4};
            [enc setComputePipelineState:p_i4_sk];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:w atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:P offset:0 atIndex:3]; [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(104, 4, 4) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t t4 = (64*6656)>>2;
            [enc setComputePipelineState:p_red];
            [enc setBuffer:P offset:0 atIndex:0]; [enc setBuffer:Y1 offset:0 atIndex:1]; [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((t4+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        });
        bench("5a. LM_head(I8 32x32 SHARED buf) + argmax [CUR]", 4, 1, ^(id<MTLComputeCommandEncoder> enc, int it) {
            MgGemmArgs a{64, 202048, 6656, 1};
            [enc setComputePipelineState:p_i8_f32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:0 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:blog_sh offset:0 atIndex:3]; [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(202048/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            MgSoftcapArgs sa{202048, 64, MG_OUT_MULT, MG_SOFTCAP};
            [enc setComputePipelineState:p_arg];
            [enc setBuffer:blog_sh offset:0 atIndex:0]; [enc setBuffer:bout offset:0 atIndex:1]; [enc setBytes:&sa length:sizeof(sa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        });
        bench("5b. LM_head(I8 32x32 PRIVATE buf) + argmax", 4, 1, ^(id<MTLComputeCommandEncoder> enc, int it) {
            MgGemmArgs a{64, 202048, 6656, 1};
            [enc setComputePipelineState:p_i8_f32];
            [enc setBuffer:A offset:0 atIndex:0]; [enc setBuffer:W offset:0 atIndex:1]; [enc setBuffer:S offset:0 atIndex:2]; [enc setBuffer:blog_pr offset:0 atIndex:3]; [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(202048/32, 2, 1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            MgSoftcapArgs sa{202048, 64, MG_OUT_MULT, MG_SOFTCAP};
            [enc setComputePipelineState:p_arg];
            [enc setBuffer:blog_pr offset:0 atIndex:0]; [enc setBuffer:bout offset:0 atIndex:1]; [enc setBytes:&sa length:sizeof(sa) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        });
    }
    return 0;
}
