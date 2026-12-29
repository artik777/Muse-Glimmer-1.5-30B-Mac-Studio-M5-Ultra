#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/safetensors.hpp"
#include "../shaders/mg_common.h"
#include <chrono>
#include <cstdio>
#include <unistd.h>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct A { uint N; uint K; };

inline float dot_u4(uint4 x, uint4 w) {
    float4 x0 = float4(float2(as_type<bfloat2>(x.x)), float2(as_type<bfloat2>(x.y)));
    float4 x1 = float4(float2(as_type<bfloat2>(x.z)), float2(as_type<bfloat2>(x.w)));
    float4 w0 = float4(float2(as_type<bfloat2>(w.x)), float2(as_type<bfloat2>(w.y)));
    float4 w1 = float4(float2(as_type<bfloat2>(w.z)), float2(as_type<bfloat2>(w.w)));
    return dot(x0, w0) + dot(x1, w1);
}

// V2: uint4 (16B/load), 2 rows/sg, 4x unrolled K (256 threads/TG = 8 sg = 16 rows/TG)
[[kernel, max_total_threads_per_threadgroup(256)]]
void gemv_v2_u4_2r(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                   device float* y [[buffer(2)]], constant A& a [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tg * 16u + sg * 2u;
    if (n0 >= a.N) return;
    const uint K8 = a.K >> 3; // 832 for K=6656
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(W + ulong(n0) * a.K);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(W + ulong(n0 + 1u) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    uint k = lane;
    for (; k + 96u < K8; k += 128u) {
        uint4 x0 = x8[k], x1 = x8[k+32u], x2 = x8[k+64u], x3 = x8[k+96u];
        uint4 p0 = w0[k], p1 = w0[k+32u], p2 = w0[k+64u], p3 = w0[k+96u];
        uint4 q0 = w1[k], q1 = w1[k+32u], q2 = w1[k+64u], q3 = w1[k+96u];
        a0 += dot_u4(x0,p0) + dot_u4(x1,p1) + dot_u4(x2,p2) + dot_u4(x3,p3);
        a1 += dot_u4(x0,q0) + dot_u4(x1,q1) + dot_u4(x2,q2) + dot_u4(x3,q3);
    }
    for (; k < K8; k += 32u) {
        uint4 xv = x8[k];
        a0 += dot_u4(xv, w0[k]);
        a1 += dot_u4(xv, w1[k]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0u) { y[n0] = a0; y[n0+1u] = a1; }
}

// V3: uint4 (16B/load), 4 rows/sg, 2x unrolled K (128 threads/TG = 4 sg = 16 rows/TG)
[[kernel, max_total_threads_per_threadgroup(128)]]
void gemv_v3_u4_4r(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                   device float* y [[buffer(2)]], constant A& a [[buffer(3)]],
                   uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tg * 16u + sg * 4u;
    if (n0 >= a.N) return;
    const uint K8 = a.K >> 3;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(W + ulong(n0 + 0u) * a.K);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(W + ulong(n0 + 1u) * a.K);
    device const uint4* w2 = reinterpret_cast<device const uint4*>(W + ulong(n0 + 2u) * a.K);
    device const uint4* w3 = reinterpret_cast<device const uint4*>(W + ulong(n0 + 3u) * a.K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane; k < K8; k += 32u) {
        uint4 xv = x8[k];
        a0 += dot_u4(xv, w0[k]);
        a1 += dot_u4(xv, w1[k]);
        a2 += dot_u4(xv, w2[k]);
        a3 += dot_u4(xv, w3[k]);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) { y[n0]=a0; y[n0+1]=a1; y[n0+2]=a2; y[n0+3]=a3; }
}

// V4: Pure uint4 bandwidth read of the SAME 2.69 GB LM_head buffer (control ceiling!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void gemv_v4_bw_ctrl(device const uint4* W [[buffer(1)]], device uint* sink [[buffer(2)]],
                     constant uint& count_u4 [[buffer(3)]],
                     uint gid [[thread_position_in_grid]], uint gsize [[threads_per_grid]]) {
    uint4 a0=0, a1=0, a2=0, a3=0;
    for (uint i = gid*4u; i+3u < count_u4; i += gsize*4u) {
        a0 ^= W[i]; a1 ^= W[i+1u]; a2 ^= W[i+2u]; a3 ^= W[i+3u];
    }
    uint4 r = (a0^a1)^(a2^a3);
    if ((r.x^r.y^r.z^r.w) == 0xdeadbeefu) sink[gid & 1023u] = r.x;
}
)METAL";

struct A { uint32_t N, K; };

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
        if (!lib) { fprintf(stderr, "compile: %s\n", err.localizedDescription.UTF8String); return 1; }

        mg::SafetensorsStore st;
        st.load_dir(std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/Muse-Glimmer-1.5-30B-DERISKED");
        auto& lm = st.get("lm_head.weight");
        auto& sh = st.shards[lm.shard_idx];
        size_t pg = sysconf(_SC_PAGESIZE);
        size_t al = ((sh.file_size + pg - 1) / pg) * pg;
        id<MTLBuffer> b_mmap = [dev newBufferWithBytesNoCopy:sh.base length:al options:MTLResourceStorageModeShared deallocator:nil];

        // Also allocate a 2.69 GB native MTLBuffer (StorageModeShared) to compare mmap vs native alloc on >1GB!
        id<MTLBuffer> b_nat = [dev newBufferWithLength:lm.byte_length options:MTLResourceStorageModeShared];
        memcpy(b_nat.contents, lm.ptr, lm.byte_length);

        id<MTLBuffer> bx = [dev newBufferWithLength:MG_HIDDEN * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:MG_VOCAB * 4 options:MTLResourceStorageModePrivate];
        memset(bx.contents, 0x3C, MG_HIDDEN * 2);

        auto run = [&](const char* name, const char* fn, id<MTLBuffer> bw, NSUInteger off, uint32_t tgs, uint32_t tptg, bool ctrl) {
            NSError* e = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:fn]] error:&e];
            A a{MG_VOCAB, MG_HIDDEN};
            uint32_t cnt = (uint32_t)(lm.byte_length / 16);
            for (int r = 0; r < 5; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                if (ctrl) {
                    [enc setBuffer:bw offset:off atIndex:1];
                    [enc setBuffer:by offset:0 atIndex:2];
                    [enc setBytes:&cnt length:sizeof(cnt) atIndex:3];
                } else {
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bw offset:off atIndex:1];
                    [enc setBuffer:by offset:0 atIndex:2];
                    [enc setBytes:&a length:sizeof(a) atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tptg, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0;
                if (r == 4) printf("  %-36s: %6.2f ms | %6.1f GB/s\n", name, ms, (lm.byte_length / 1e9) / (ms * 1e-3));
            }
        };

        printf("=== 2.69 GB LM_head (ZERO SLC cache hit!) ===\n");
        run("V4 BW-control (mmap NoCopy)", "gemv_v4_bw_ctrl", b_mmap, (NSUInteger)lm.data_offset, 80*16, 256, true);
        run("V4 BW-control (native MTLBuffer)", "gemv_v4_bw_ctrl", b_nat, 0, 80*16, 256, true);
        run("V2 uint4 2r/sg 4xK (mmap)", "gemv_v2_u4_2r", b_mmap, (NSUInteger)lm.data_offset, (MG_VOCAB+15)/16, 256, false);
        run("V2 uint4 2r/sg 4xK (native)", "gemv_v2_u4_2r", b_nat, 0, (MG_VOCAB+15)/16, 256, false);
        run("V3 uint4 4r/sg (mmap)", "gemv_v3_u4_4r", b_mmap, (NSUInteger)lm.data_offset, (MG_VOCAB+15)/16, 128, false);
        run("V3 uint4 4r/sg (native)", "gemv_v3_u4_4r", b_nat, 0, (MG_VOCAB+15)/16, 128, false);
    }
    return 0;
}
