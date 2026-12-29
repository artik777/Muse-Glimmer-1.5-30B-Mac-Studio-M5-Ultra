// Per-component GPU latency breakdown of Muse-Glimmer-1.5-30B MGQ4v2 M=16 Verify CB
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/mgq_format.hpp"
#include "../shaders/mg_common.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unordered_map>
#include <vector>

static std::string read_text(const std::string& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::string strip_inc(std::string s) {
    size_t p = s.find("#include \"mg_common.h\"");
    if (p != std::string::npos) s.replace(p, 22, "");
    return s;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        printf("GPU: %s\n", dev.name.UTF8String);

        std::string sdir = "shaders";
        std::string src = read_text(sdir + "/mg_common.h") + "\n"
                        + strip_inc(read_text(sdir + "/mg_ops.metal")) + "\n"
                        + strip_inc(read_text(sdir + "/mg_attn.metal")) + "\n"
                        + strip_inc(read_text(sdir + "/mg_quant_nax.metal"));

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Compile err: %s\n", err.localizedDescription.UTF8String); return 1; }
        auto pso = [&](const char* n) {
            id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:n]];
            return [dev newComputePipelineStateWithFunction:f error:&err];
        };

        auto p_i4_sk    = pso("mg_i4_g128_hw_nax_16x64_sk");
        auto p_q8_sk    = pso("mg_q8_g64_nax_16x64_sk");
        auto p_q8_16    = pso("mg_q8_g64_nax_16x64");
        auto p_red_bf16 = pso("mg_splitk_reduce_bf16");
        auto p_red_f32  = pso("mg_splitk_reduce_f32");
        auto p_red_swi  = pso("mg_splitk_reduce_swiglu");
        auto p_swiglu   = pso("mg_swiglu");
        auto p_sigmul   = pso("mg_sigmoid_mul");
        auto p_norm     = pso("mg_post_norm_add_pre_norm");
        auto p_qkrope   = pso("mg_qk_norm_rope_kv");
        auto p_attn_sp  = pso("mg_attn_gqa16_split");
        auto p_attn_rd  = pso("mg_attn_reduce");
        auto p_argmax   = pso("mg_softcap_argmax");

        // Allocate realistic private buffers for 1-layer and 52-layer sweeps
        auto priv = [&](size_t sz) { return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate]; };
        id<MTLBuffer> bx = priv(16 * 19968 * 2);
        id<MTLBuffer> bh = priv(16 * 6656 * 2);
        id<MTLBuffer> bu = priv(16 * 6656 * 2);
        id<MTLBuffer> bq = priv(16 * 4096 * 2);
        id<MTLBuffer> bg = priv(16 * 4096 * 2);
        id<MTLBuffer> bk = priv(16 * 256 * 2);
        id<MTLBuffer> bv = priv(16 * 256 * 2);
        id<MTLBuffer> ba = priv(16 * 4096 * 2);
        id<MTLBuffer> bm = priv(16 * 19968 * 2);
        id<MTLBuffer> bsk = priv(128ULL * 1024 * 1024);
        id<MTLBuffer> blog = priv(16ULL * 202048 * 4);
        id<MTLBuffer> bout = priv(64);
        id<MTLBuffer> bln  = priv(6656 * 2);
        id<MTLBuffer> bkc  = priv(2048 * 256 * 2);
        id<MTLBuffer> bvc  = priv(2048 * 256 * 2);
        id<MTLBuffer> bpo  = priv(16 * 16 * 4096 * 4);
        id<MTLBuffer> bpm  = priv(16 * 16 * 32 * 4);
        id<MTLBuffer> bpl  = priv(16 * 16 * 32 * 4);

        // Large weight arena (2 GiB) so every single dispatch hits cold DRAM, not SLC!
        const size_t ARENA = 2ULL * 1024 * 1024 * 1024;
        id<MTLBuffer> W = priv(ARENA);
        id<MTLBuffer> S = priv(256ULL * 1024 * 1024);

        auto bench = [&](const char* label, int reps, void (^fn)(id<MTLComputeCommandEncoder> enc, int iter)) {
            // Warmup
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(enc, 0);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int i = 0; i < reps; ++i) {
                fn(enc, i);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            printf("  %-46s : %6.3f ms/call | x52 = %6.2f ms\n", label, ms / reps, (ms / reps) * 52.0);
        };

        constexpr uint32_t M = 16;
        auto run_i4 = [&](id<MTLComputeCommandEncoder> enc, uint32_t N, uint32_t K, uint32_t sk, NSUInteger woff, NSUInteger skoff) {
            MgGemmArgs a{M, N, K, sk};
            [enc setComputePipelineState:p_i4_sk];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:W offset:woff atIndex:1];
            [enc setBuffer:S offset:(woff / 64) atIndex:2];
            [enc setBuffer:bsk offset:skoff atIndex:3];
            [enc setBytes:&a length:sizeof(a) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, 1, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        auto red_bf16 = [&](id<MTLComputeCommandEncoder> enc, uint32_t N, uint32_t K, uint32_t sk, NSUInteger skoff, id<MTLBuffer> out) {
            MgGemmArgs a{M, N, K, sk};
            uint32_t t4 = (M * N) >> 2;
            [enc setComputePipelineState:p_red_bf16];
            [enc setBuffer:bsk offset:skoff atIndex:0];
            [enc setBuffer:out offset:0 atIndex:1];
            [enc setBytes:&a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((t4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

        printf("\n=== Cold-DRAM Per-Component Breakdown (M=16) ===\n");
        // 1. Q + Gate + K + V (current Wave 4: Q/Gate I4 SK=8 + K/V Q8 SK=1)
        bench("1a. Q+Gate(I4 SK=8) + K+V(Q8 SK=1) [CURRENT]", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 32) * 32ULL * 1024 * 1024);
            run_i4(enc, 4096, 6656, 8, w, 0);
            run_i4(enc, 4096, 6656, 8, w + 14*1024*1024, 2*1024*1024);
            MgGemmArgs ka{M, 256, 6656, 1};
            [enc setComputePipelineState:p_q8_16];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:W offset:w + 28*1024*1024 atIndex:1];
            [enc setBuffer:S offset:0 atIndex:2];
            [enc setBuffer:bk offset:0 atIndex:3];
            [enc setBytes:&ka length:sizeof(ka) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setBuffer:W offset:w + 30*1024*1024 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            red_bf16(enc, 4096, 6656, 8, 0, bq);
            red_bf16(enc, 4096, 6656, 8, 2*1024*1024, bg);
        });

        // 1b. Q + Gate ONLY (without slow Q8 K+V!)
        bench("1b. Q+Gate(I4 SK=8) ONLY (no Q8 K/V)", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 32) * 32ULL * 1024 * 1024);
            run_i4(enc, 4096, 6656, 8, w, 0);
            run_i4(enc, 4096, 6656, 8, w + 14*1024*1024, 2*1024*1024);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            red_bf16(enc, 4096, 6656, 8, 0, bq);
            red_bf16(enc, 4096, 6656, 8, 2*1024*1024, bg);
        });

        // 1c. Q + Gate (I4 SK=4)
        bench("1c. Q+Gate(I4 SK=4) ONLY", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 32) * 32ULL * 1024 * 1024);
            run_i4(enc, 4096, 6656, 4, w, 0);
            run_i4(enc, 4096, 6656, 4, w + 14*1024*1024, 2*1024*1024);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            red_bf16(enc, 4096, 6656, 4, 0, bq);
            red_bf16(enc, 4096, 6656, 4, 2*1024*1024, bg);
        });

        // 1d. K + V Q8_G64 SK=1 vs SK=8
        bench("1d. K+V ONLY (Q8_G64 SK=1, 4 TG!) [CURRENT]", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 64) * 4ULL * 1024 * 1024);
            MgGemmArgs ka{M, 256, 6656, 1};
            [enc setComputePipelineState:p_q8_16];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:W offset:w atIndex:1];
            [enc setBuffer:S offset:0 atIndex:2];
            [enc setBuffer:bk offset:0 atIndex:3];
            [enc setBytes:&ka length:sizeof(ka) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setBuffer:W offset:w + 2*1024*1024 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });

        // 2. QK+RoPE + Attn(len=256, sp=4) + Reduce + Sigmoid
        bench("2.  QK+RoPE + Attn(256) + Reduce + Sigmoid", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            MgQkRopeArgs qa{M, 240, 2048, 2047, 500000.0f};
            [enc setComputePipelineState:p_qkrope];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bk offset:0 atIndex:1];
            [enc setBuffer:bv offset:0 atIndex:2];
            [enc setBuffer:bkc offset:0 atIndex:3];
            [enc setBuffer:bvc offset:0 atIndex:4];
            [enc setBytes:&qa length:sizeof(qa) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(34, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            MgAttnArgs aa{M, 240, 2048, 2047, 2048, 4, 1.0f / sqrtf(128.0f)};
            [enc setComputePipelineState:p_attn_sp];
            [enc setBuffer:bq offset:0 atIndex:0];
            [enc setBuffer:bkc offset:0 atIndex:1];
            [enc setBuffer:bvc offset:0 atIndex:2];
            [enc setBuffer:bpo offset:0 atIndex:3];
            [enc setBuffer:bpm offset:0 atIndex:4];
            [enc setBuffer:bpl offset:0 atIndex:5];
            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(2, M, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_attn_rd];
            [enc setBuffer:bpo offset:0 atIndex:0];
            [enc setBuffer:bpm offset:0 atIndex:1];
            [enc setBuffer:bpl offset:0 atIndex:2];
            [enc setBuffer:ba offset:0 atIndex:3];
            [enc setBytes:&aa length:sizeof(aa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t c4 = (M * 4096) >> 2;
            [enc setComputePipelineState:p_sigmul];
            [enc setBuffer:bg offset:0 atIndex:0];
            [enc setBuffer:ba offset:0 atIndex:1];
            [enc setBytes:&c4 length:sizeof(c4) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((c4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        // 3. O_proj SK=8 vs SK=4
        bench("3a. O_proj (I4 6656x4096, SK=8) [CURRENT]", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 64) * 16ULL * 1024 * 1024);
            run_i4(enc, 6656, 4096, 8, w, 0);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            red_bf16(enc, 6656, 4096, 8, 0, bu);
        });
        bench("3b. O_proj (I4 6656x4096, SK=4)", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 64) * 16ULL * 1024 * 1024);
            run_i4(enc, 6656, 4096, 4, w, 0);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            red_bf16(enc, 6656, 4096, 4, 0, bu);
        });
        bench("3c. O_proj (I4 6656x4096, SK=2)", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            NSUInteger w = ((size_t)(it % 64) * 16ULL * 1024 * 1024);
            run_i4(enc, 6656, 4096, 2, w, 0);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            red_bf16(enc, 6656, 4096, 2, 0, bu);
        });

        // 4. MLP Gate+Up+SwiGLU: SK=8 vs SK=4 vs SK=2 vs SK=1
        for (uint32_t sk : {8u, 4u, 2u, 1u}) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "4.  MLP Gate+Up+SwiGLU (I4, SK=%u)%s", sk, sk == 8 ? " [CURRENT]" : "");
            bench(lbl, 32, ^(id<MTLComputeCommandEncoder> enc, int it) {
                NSUInteger w = ((size_t)(it % 12) * 144ULL * 1024 * 1024);
                NSUInteger mlp_part = (NSUInteger)sk * 16ULL * 19968ULL * 4ULL;
                run_i4(enc, 19968, 6656, sk, w, 0);
                run_i4(enc, 19968, 6656, sk, w + 70*1024*1024, mlp_part);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MgGemmArgs ga{M, 19968, 6656, sk};
                uint32_t t4 = (M * 19968) >> 2;
                [enc setComputePipelineState:p_red_swi];
                [enc setBuffer:bsk offset:0 atIndex:0];
                [enc setBuffer:bsk offset:mlp_part atIndex:1];
                [enc setBuffer:bm offset:0 atIndex:2];
                [enc setBytes:&ga length:sizeof(ga) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((t4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
        }

        // 5. MLP Down: SK=8 vs SK=4 vs SK=2
        for (uint32_t sk : {8u, 4u, 2u}) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "5.  MLP Down (I4 6656x19968, SK=%u)%s", sk, sk == 8 ? " [CURRENT]" : "");
            bench(lbl, 32, ^(id<MTLComputeCommandEncoder> enc, int it) {
                NSUInteger w = ((size_t)(it % 24) * 72ULL * 1024 * 1024);
                run_i4(enc, 6656, 19968, sk, w, 0);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                red_bf16(enc, 6656, 19968, sk, 0, bu);
            });
        }

        // 6. Norms (2 per layer)
        bench("6.  2x Fused post_norm_add_pre_norm", 52, ^(id<MTLComputeCommandEncoder> enc, int it) {
            MgNormArgs na{6656, M, 1e-5f, 1e-8f, 1};
            [enc setComputePipelineState:p_norm];
            [enc setBuffer:bh offset:0 atIndex:0];
            [enc setBuffer:bu offset:0 atIndex:1];
            [enc setBuffer:bln offset:0 atIndex:2];
            [enc setBuffer:bln offset:0 atIndex:3];
            [enc setBuffer:bx offset:0 atIndex:4];
            [enc setBytes:&na length:sizeof(na) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });

        // 7. LM Head Q8_G64 SK=2 + reduce_f32 + argmax (1x per verify!)
        {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int r = 0; r < 5; ++r) {
                MgGemmArgs la{M, 202048, 6656, 2};
                [enc setComputePipelineState:p_q8_sk];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:S offset:0 atIndex:2];
                [enc setBuffer:bsk offset:0 atIndex:3];
                [enc setBytes:&la length:sizeof(la) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((202048 + 63) / 64, 1, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                uint32_t t4 = (M * 202048) >> 2;
                [enc setComputePipelineState:p_red_f32];
                [enc setBuffer:bsk offset:0 atIndex:0];
                [enc setBuffer:blog offset:0 atIndex:1];
                [enc setBytes:&la length:sizeof(la) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((t4 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MgSoftcapArgs sa{202048, M, MG_OUT_MULT, MG_SOFTCAP};
                [enc setComputePipelineState:p_argmax];
                [enc setBuffer:blog offset:0 atIndex:0];
                [enc setBuffer:bout offset:0 atIndex:1];
                [enc setBytes:&sa length:sizeof(sa) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
            printf("  %-46s : %6.3f ms/step (1x)\n", "7a. LM_head(Q8 SK=2) + red_f32 + argmax [CUR]", ms);
        }

        // 7b. LM Head I4_G128 SK=1 vs SK=2 for comparison
        {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (int r = 0; r < 5; ++r) {
                MgGemmArgs la{M, 202048, 6656, 1};
                [enc setComputePipelineState:p_i4_sk];
                [enc setBuffer:bx offset:0 atIndex:0];
                [enc setBuffer:W offset:0 atIndex:1];
                [enc setBuffer:S offset:0 atIndex:2];
                [enc setBuffer:blog offset:0 atIndex:3];
                [enc setBytes:&la length:sizeof(la) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((202048 + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                MgSoftcapArgs sa{202048, M, MG_OUT_MULT, MG_SOFTCAP};
                [enc setComputePipelineState:p_argmax];
                [enc setBuffer:blog offset:0 atIndex:0];
                [enc setBuffer:bout offset:0 atIndex:1];
                [enc setBytes:&sa length:sizeof(sa) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
            printf("  %-46s : %6.3f ms/step (1x)\n", "7b. LM_head(I4 SK=1 direct->f32) + argmax", ms);
        }
    }
    return 0;
}
