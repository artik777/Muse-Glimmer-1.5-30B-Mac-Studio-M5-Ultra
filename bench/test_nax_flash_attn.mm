#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../shaders/mg_common.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const char* kNaxAttn = R"METAL(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Metal 4 NAX FlashAttention Split-K for GQA=16, M<=16 (Tree Verify & Prefill chunks of 16 rows!)
// Grid: (MG_KV_HEADS=2, 8 /* 8 groups of 2 Q-heads = 16 */, splits), TG: (128, 1, 1)
// Shares every K/V block across 2 Q-heads x 16 rows = 32 queries (32x less DRAM KV traffic!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_attn_nax_gqa16_split(
    device const bfloat* q [[buffer(0)]],      // [rows, 32, 128]
    device const bfloat* k_cache [[buffer(1)]],// [stride, 2, 128]
    device const bfloat* v_cache [[buffer(2)]],// [stride, 2, 128]
    device float* part_o [[buffer(3)]],        // [rows, 32, splits, 128]
    device float* part_m [[buffer(4)]],        // [rows, 32, splits]
    device float* part_l [[buffer(5)]],        // [rows, 32, splits]
    constant MgAttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x;
    const uint qg  = tg.y; // 0..7 -> 2 Q-heads: h0 = kvh*16 + qg*2, h1 = h0 + 1
    const uint sp  = tg.z;
    if (kvh >= MG_KV_HEADS || qg >= 8u || sp >= a.splits) return;

    const uint h0 = kvh * MG_GQA_RATIO + qg * 2u;
    const uint M = min(a.rows, 16u);
    const bool is_sliding = (a.ring_mask != 0u);
    const uint max_qpos = a.is_tree ? (a.start_pos + 15u) : (a.start_pos + M - 1u);
    const uint k_min_all = (is_sliding && (a.start_pos + 1u) > a.window) ? (a.start_pos + 1u - a.window) : 0u;
    const uint k_end_all = a.is_tree ? (a.start_pos + M) : (max_qpos + 1u);
    const uint total_k = (k_end_all > k_min_all) ? (k_end_all - k_min_all) : 0u;

    const uint chunk = (total_k + a.splits - 1u) / a.splits;
    const uint sp_start = k_min_all + sp * chunk;
    const uint sp_end   = min(sp_start + chunk, k_end_all);

    if (sp_start >= sp_end) {
        if (tid < 32u) {
            const uint r = tid & 15u;
            const uint hi = tid >> 4;
            if (r < M) {
                const ulong idx = (ulong(r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    // 20 KiB total threadgroup memory:
    //   smQ [32, 128] bf16 = 8 KiB (rows 0..15 = h0, rows 16..31 = h1)
    //   smKV[32, 128] bf16 = 8 KiB (reused for K then V!)
    //   smS [32, 32]  f32  = 4 KiB
    //   smP [32, 32]  bf16 = 2 KiB
    threadgroup bfloat smQ[32 * 128];
    threadgroup bfloat smKV[32 * 128];
    threadgroup float  smS[32 * 32];
    threadgroup bfloat smP[32 * 32];
    threadgroup float  row_m[32];
    threadgroup float  row_l[32];
    threadgroup float  row_alpha[32];

    // 1. Load Q[32, 128] scaled by sm_scale * log2(e) for ultra-fast exp2!
    //    Wait: use sm_scale directly with fast::exp2(x * 1.44269504f) so part_m is in natural log units (compatible with mg_attn_reduce_gated!)
    for (uint i = tid; i < 32u * 32u; i += 128u) {
        const uint qr = i >> 5;       // 0..31
        const uint d4 = i & 31u;      // 0..31 (x4 = 128)
        const uint r  = qr & 15u;
        const uint hi = qr >> 4;
        float4 qv = float4(0.0f);
        if (r < M) {
            qv = mg_load_bf16x4(q + (ulong(r) * MG_HEADS + (h0 + hi)) * MG_HEAD_DIM + (d4 << 2)) * a.sm_scale;
        }
        smQ[qr * 128u + (d4 << 2) + 0u] = bfloat(qv.x);
        smQ[qr * 128u + (d4 << 2) + 1u] = bfloat(qv.y);
        smQ[qr * 128u + (d4 << 2) + 2u] = bfloat(qv.z);
        smQ[qr * 128u + (d4 << 2) + 3u] = bfloat(qv.w);
    }
    if (tid < 32u) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smQ,  dextents<int32_t, 2>(128, 32));
    auto tKV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smKV, dextents<int32_t, 2>(128, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(smP,  dextents<int32_t, 2>(32,  32));
    auto tS  = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(smS,  dextents<int32_t, 2>(32,  32));

    constexpr auto dQK = matmul2d_descriptor(32, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dPV = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dQK, execution_simdgroups<4>> opQK;
    matmul2d<dPV, execution_simdgroups<4>> opPV;

    auto sP0 = tP.slice<32, 32>(0, 0);
    auto sV0 = tKV.slice<128, 32>(0, 0);
    auto accO = opPV.get_destination_cooperative_tensor<decltype(sP0), decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i)
        if (accO.is_valid_element(i)) accO[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;

    for (uint kb = sp_start; kb < sp_end; kb += 32u) {
        const uint klen = min(32u, sp_end - kb);

        // 2. Load K[klen, 128] into smKV
        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j  = i >> 5;
            const uint d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const uint kp = kb + j;
                const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
                const ulong koff = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (d4 << 2);
                v = *reinterpret_cast<device const uint2*>(k_cache + koff);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. NAX S[32, 32] = Q[32, 128] @ K[32, 128]^T -> smS
        auto sQ = tQ.slice<128, 32>(0, 0);
        auto sK = tKV.slice<128, 32>(0, 0);
        auto sS = tS.slice<32, 32>(0, 0);
        opQK.run(sQ, sK, sS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Mask + Online Softmax (threads 0..31 each handle 1 row of 32 scores!) + Load V concurrently?
        //    First compute smP & row_alpha using threads 0..31 while threads 0..127 load V next!
        if (tid < 32u) {
            const uint qr = tid;
            const uint r  = qr & 15u;
            const uint q_pos = a.is_tree ? (a.start_pos + a.tree_depth[r]) : (a.start_pos + r);
            const uint k_min_r = (is_sliding && (q_pos + 1u) > a.window) ? (q_pos + 1u - a.window) : 0u;
            const uint r_mask = a.is_tree ? a.tree_mask[r] : 0xffffffffu;

            float vals[32];
            float bm = -INFINITY;
            for (uint j = 0u; j < 32u; ++j) {
                float sc = -INFINITY;
                if (j < klen && r < M) {
                    const uint kp = kb + j;
                    bool ok = (kp >= k_min_r);
                    if (ok) {
                        if (a.is_tree) {
                            if (kp >= a.start_pos) ok = (((r_mask >> (kp - a.start_pos)) & 1u) != 0u);
                        } else {
                            ok = (kp <= q_pos);
                        }
                    }
                    if (ok) sc = smS[qr * 32u + j];
                }
                vals[j] = sc;
                bm = max(bm, sc);
            }

            const float m_old = row_m[qr];
            const float m_new = max(m_old, bm);
            const float alpha = (m_old == -INFINITY) ? 0.0f : fast::exp2((m_old - m_new) * LOG2E);
            float bl = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                float p = (vals[j] > -1e30f) ? fast::exp2((vals[j] - m_new) * LOG2E) : 0.0f;
                smP[qr * 32u + j] = bfloat(p);
                bl += p;
            }
            row_m[qr] = m_new;
            row_l[qr] = row_l[qr] * alpha + bl;
            row_alpha[qr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Load V[klen, 128] into smKV
        for (uint i = tid; i < 32u * 32u; i += 128u) {
            const uint j  = i >> 5;
            const uint d4 = i & 31u;
            uint2 v = uint2(0u);
            if (j < klen) {
                const uint kp = kb + j;
                const uint cpos = is_sliding ? (kp & a.ring_mask) : kp;
                const ulong voff = (ulong(cpos) * MG_KV_HEADS + kvh) * MG_HEAD_DIM + (d4 << 2);
                v = *reinterpret_cast<device const uint2*>(v_cache + voff);
            }
            *reinterpret_cast<threadgroup uint2*>(smKV + j * 128u + (d4 << 2)) = v;
        }
        // Rescale accO in registers BEFORE opPV accumulates into it!
        #pragma clang loop unroll(full)
        for (int i = 0; i < accO.get_capacity(); ++i) {
            if (accO.is_valid_element(i)) {
                auto idx = accO.get_multidimensional_index(i);
                accO[i] *= row_alpha[idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 6. NAX accO[32, 128] += P[32, 32] @ V[32, 128]
        auto sP = tP.slice<32, 32>(0, 0);
        auto sV = tKV.slice<128, 32>(0, 0);
        opPV.run(sP, sV, accO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 7. Store partial (o, m, l)
    if (tid < 32u) {
        const uint r  = tid & 15u;
        const uint hi = tid >> 4;
        if (r < M) {
            const ulong idx = (ulong(r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
            part_m[idx] = row_m[tid];
            part_l[idx] = row_l[tid];
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < accO.get_capacity(); ++i) {
        if (accO.is_valid_element(i)) {
            auto idx = accO.get_multidimensional_index(i);
            const uint d  = uint(idx[0]);
            const uint qr = uint(idx[1]);
            const uint r  = qr & 15u;
            const uint hi = qr >> 4;
            if (r < M) {
                const ulong oidx = (ulong(r) * MG_HEADS + (h0 + hi)) * a.splits + sp;
                part_o[oidx * MG_HEAD_DIM + d] = accO[i];
            }
        }
    }
}
)METAL";

static std::string read_text(const std::string& p) { std::ifstream f(p); std::ostringstream s; s << f.rdbuf(); return s.str(); }
static std::string strip_inc(std::string s) { size_t p = s.find("#include \"mg_common.h\""); if (p!=std::string::npos) s.replace(p,22,""); return s; }

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::string src = read_text("shaders/mg_common.h") + "\n" + strip_inc(read_text("shaders/mg_attn.metal")) + "\n" + kNaxAttn;
        MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_0; o.mathMode = MTLMathModeFast;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(src.c_str()) options:o error:&err];
        if (!lib) { fprintf(stderr, "Compile err:\n%s\n", err.localizedDescription.UTF8String); return 1; }
        auto p_ref = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_attn_gqa16_split"] error:&err];
        auto p_nax = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_attn_nax_gqa16_split"] error:&err];
        auto p_red = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mg_attn_reduce"] error:&err];

        // 1. Accuracy check on M=16 tree at pos0=640!
        const uint32_t MAXK = 16384;
        id<MTLBuffer> bQ = [dev newBufferWithLength:16*32*128*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bK = [dev newBufferWithLength:MAXK*2*128*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bV = [dev newBufferWithLength:MAXK*2*128*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bpo = [dev newBufferWithLength:16*32*16*128*4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bpm = [dev newBufferWithLength:16*32*16*4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bpl = [dev newBufferWithLength:16*32*16*4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bo1 = [dev newBufferWithLength:16*32*128*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo2 = [dev newBufferWithLength:16*32*128*2 options:MTLResourceStorageModeShared];

        auto fill_bf16 = [](id<MTLBuffer> b, int seed) {
            uint16_t* p = (uint16_t*)b.contents;
            size_t n = b.length / 2;
            uint32_t s = seed;
            for (size_t i = 0; i < n; ++i) {
                s = s * 1664525u + 1013904223u;
                float f = ((int)(s >> 16) / 32768.0f - 1.0f) * 0.5f;
                uint32_t u; memcpy(&u, &f, 4); p[i] = u >> 16;
            }
        };
        fill_bf16(bQ, 1); fill_bf16(bK, 2); fill_bf16(bV, 3);

        MgAttnArgs aa{};
        aa.rows = 16; aa.start_pos = 640; aa.kv_stride = MAXK; aa.ring_mask = 0; aa.window = 0;
        aa.splits = 8; aa.sm_scale = 1.0f / sqrtf(128.0f); aa.is_tree = 1;
        for (int i = 0; i < 16; ++i) { aa.tree_depth[i] = i / 2; aa.tree_mask[i] = (1u << (i + 1)) - 1u; }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_ref];
            [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bpo offset:0 atIndex:3]; [enc setBuffer:bpm offset:0 atIndex:4]; [enc setBuffer:bpl offset:0 atIndex:5];
            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(2, 16, 8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc setComputePipelineState:p_red];
            [enc setBuffer:bpo offset:0 atIndex:0]; [enc setBuffer:bpm offset:0 atIndex:1]; [enc setBuffer:bpl offset:0 atIndex:2];
            [enc setBuffer:bo1 offset:0 atIndex:3]; [enc setBytes:&aa length:sizeof(aa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];

            [enc setComputePipelineState:p_nax];
            [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bpo offset:0 atIndex:3]; [enc setBuffer:bpm offset:0 atIndex:4]; [enc setBuffer:bpl offset:0 atIndex:5];
            [enc setBytes:&aa length:sizeof(aa) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(2, 8, 8) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc setComputePipelineState:p_red];
            [enc setBuffer:bpo offset:0 atIndex:0]; [enc setBuffer:bpm offset:0 atIndex:1]; [enc setBuffer:bpl offset:0 atIndex:2];
            [enc setBuffer:bo2 offset:0 atIndex:3]; [enc setBytes:&aa length:sizeof(aa) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, 16, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        uint16_t* o1 = (uint16_t*)bo1.contents; uint16_t* o2 = (uint16_t*)bo2.contents;
        float max_err = 0.0f;
        for (size_t i = 0; i < 16*32*128; ++i) {
            uint32_t u1 = uint32_t(o1[i])<<16, u2 = uint32_t(o2[i])<<16;
            float f1, f2; memcpy(&f1,&u1,4); memcpy(&f2,&u2,4);
            max_err = fmaxf(max_err, fabsf(f1 - f2));
        }
        printf("NAX FlashAttention max_err vs scalar = %.6f\n", max_err);

        // 2. Speed benchmark across context lengths (x52 layers!)
        for (uint32_t pos : {256u, 640u, 2048u, 4096u, 16000u}) {
            uint32_t sp = (pos >= 4096) ? 16u : ((pos >= 512) ? 8u : 4u);
            aa.start_pos = pos; aa.splits = sp;
            auto bench = [&](id<MTLComputePipelineState> p, MTLSize grid) {
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int l = 0; l < 52; ++l) {
                    [enc setComputePipelineState:p];
                    [enc setBuffer:bQ offset:0 atIndex:0]; [enc setBuffer:bK offset:0 atIndex:1]; [enc setBuffer:bV offset:0 atIndex:2];
                    [enc setBuffer:bpo offset:0 atIndex:3]; [enc setBuffer:bpm offset:0 atIndex:4]; [enc setBuffer:bpl offset:0 atIndex:5];
                    [enc setBytes:&aa length:sizeof(aa) atIndex:6];
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            };
            double ms_ref = bench(p_ref, MTLSizeMake(2, 16, sp));
            double ms_nax = bench(p_nax, MTLSizeMake(2, 8, sp));
            printf("pos=%5u (sp=%2u) x52: scalar = %6.2f ms | NAX FlashAttn = %5.2f ms (%.2fx speedup!)\n",
                   pos, sp, ms_ref, ms_nax, ms_ref / ms_nax);
        }
    }
    return 0;
}
