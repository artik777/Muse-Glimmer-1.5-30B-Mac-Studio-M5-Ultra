#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/safetensors.hpp"
#include "../shaders/mg_common.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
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
        std::string src = read_text(sdir + "/mg_common.h") + "\n" + strip(read_text(sdir + "/mg_gemm_nax.metal"));
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
        id<MTLComputePipelineState> p_gemv = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_bf16_gemv"] error:&err];
        id<MTLComputePipelineState> p_swiglu = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_bf16_gemv_swiglu"] error:&err];
        id<MTLComputePipelineState> p_lm = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_bf16_lm_head_gemv"] error:&err];

        mg::SafetensorsStore st;
        st.load_dir(std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/Muse-Glimmer-1.5-30B-DERISKED");
        size_t pg = sysconf(_SC_PAGESIZE);
        std::vector<id<MTLBuffer>> sbufs;
        for (auto& sh : st.shards) {
            size_t al = ((sh.file_size + pg - 1) / pg) * pg;
            sbufs.push_back([dev newBufferWithBytesNoCopy:sh.base length:al options:MTLResourceStorageModeShared deallocator:nil]);
        }

        id<MTLBuffer> bx = [dev newBufferWithLength:MG_INTERMEDIATE * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:MG_VOCAB * 4 options:MTLResourceStorageModePrivate];
        memset(bx.contents, 0x3C, MG_INTERMEDIATE * 2);

        // Sweep ALL 52 layers of Down_proj (52 * 265.8 MB = 13.82 GB — guaranteed 0% cache hit!)
        auto bench_all_layers = [&](const char* label, const char* suffix, uint32_t N, uint32_t K, bool is_swiglu) {
            std::vector<std::pair<id<MTLBuffer>, NSUInteger>> ws, ws2;
            for (int l = 0; l < 52; ++l) {
                std::string p = "model.language_model.layers." + std::to_string(l) + ".";
                if (is_swiglu) {
                    auto& t1 = st.get(p + "mlp.gate_proj.weight");
                    auto& t2 = st.get(p + "mlp.up_proj.weight");
                    ws.push_back({sbufs[t1.shard_idx], (NSUInteger)t1.data_offset});
                    ws2.push_back({sbufs[t2.shard_idx], (NSUInteger)t2.data_offset});
                } else {
                    auto& t = st.get(p + suffix);
                    ws.push_back({sbufs[t.shard_idx], (NSUInteger)t.data_offset});
                }
            }
            MgGemmArgs ga{1, N, K, 1};
            for (int r = 0; r < 3; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                for (int l = 0; l < 52; ++l) {
                    if (is_swiglu) {
                        [e setComputePipelineState:p_swiglu];
                        [e setBuffer:bx offset:0 atIndex:0];
                        [e setBuffer:ws[l].first offset:ws[l].second atIndex:1];
                        [e setBuffer:ws2[l].first offset:ws2[l].second atIndex:2];
                        [e setBuffer:by offset:0 atIndex:3];
                        [e setBytes:&ga length:sizeof(ga) atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [e setComputePipelineState:p_gemv];
                        [e setBuffer:bx offset:0 atIndex:0];
                        [e setBuffer:ws[l].first offset:ws[l].second atIndex:1];
                        [e setBuffer:by offset:0 atIndex:2];
                        [e setBytes:&ga length:sizeof(ga) atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake((N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
                double gb = 52.0 * (double)N * K * 2.0 * (is_swiglu ? 2.0 : 1.0) / 1e9;
                if (r == 2) printf("  %-22s (52 layers = %5.2f GB): %6.2f ms | %6.1f GB/s\n", label, gb, ms, gb / (ms * 1e-3));
            }
        };

        bench_all_layers("Q_proj (4096x6656)", "self_attn.q_proj.weight", 4096, 6656, false);
        bench_all_layers("O_proj (6656x4096)", "self_attn.o_proj.weight", 6656, 4096, false);
        bench_all_layers("Gate+Up SwiGLU",     "",                        19968, 6656, true);
        bench_all_layers("Down_proj (6656x19968)", "mlp.down_proj.weight", 6656, 19968, false);

        // LM head
        auto& lm = st.get("lm_head.weight");
        MgGemmArgs la{1, MG_VOCAB, MG_HIDDEN, 1};
        for (int r = 0; r < 3; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p_lm];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:sbufs[lm.shard_idx] offset:(NSUInteger)lm.data_offset atIndex:1];
            [e setBuffer:by offset:0 atIndex:2];
            [e setBytes:&la length:sizeof(la) atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake((MG_VOCAB + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
            double gb = (double)MG_VOCAB * MG_HIDDEN * 2.0 / 1e9;
            if (r == 2) printf("  %-22s (1 layer  = %5.2f GB): %6.2f ms | %6.1f GB/s\n", "LM_head", gb, ms, gb / (ms * 1e-3));
        }
    }
    return 0;
}
