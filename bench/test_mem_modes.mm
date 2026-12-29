#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const char* kSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
struct A { uint N; uint K; };
[[kernel, max_total_threads_per_threadgroup(128)]]
void gemv_u2(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
             device bfloat* y [[buffer(2)]], constant A& a [[buffer(3)]],
             uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n0 = tg * 8u + sg * 2u;
    if (n0 >= a.N) return;
    const uint K4 = a.K >> 2;
    device const uint2* x4 = reinterpret_cast<device const uint2*>(x);
    device const uint2* w0 = reinterpret_cast<device const uint2*>(W + ulong(n0) * a.K);
    device const uint2* w1 = reinterpret_cast<device const uint2*>(W + ulong(n0 + 1u) * a.K);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane; k < K4; k += 32u) {
        uint2 xu = x4[k];
        float4 xv = float4(float2(as_type<bfloat2>(xu.x)), float2(as_type<bfloat2>(xu.y)));
        uint2 u0 = w0[k]; uint2 u1 = w1[k];
        acc0 += dot(xv, float4(float2(as_type<bfloat2>(u0.x)), float2(as_type<bfloat2>(u0.y))));
        acc1 += dot(xv, float4(float2(as_type<bfloat2>(u1.x)), float2(as_type<bfloat2>(u1.y))));
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1);
    if (lane == 0u) { y[n0] = bfloat(acc0); y[n0+1u] = bfloat(acc1); }
}
)METAL";

struct A { uint32_t N, K; };

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gemv_u2"] error:&err];

        const uint32_t K = 6656, N = 19968;
        const size_t bytes = (size_t)N * K * 2; // 265.8 MB
        id<MTLBuffer> bx = [dev newBufferWithLength:K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:N * 2 options:MTLResourceStorageModePrivate];
        memset(bx.contents, 0x3C, K * 2);

        auto run_bench = [&](const char* name, id<MTLBuffer> bw, NSUInteger off) {
            A a{N, K};
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso];
                [e setBuffer:bx offset:0 atIndex:0];
                [e setBuffer:bw offset:off atIndex:1];
                [e setBuffer:by offset:0 atIndex:2];
                [e setBytes:&a length:sizeof(a) atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(N/8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 30;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:bw offset:off atIndex:1];
            [e setBuffer:by offset:0 atIndex:2];
            [e setBytes:&a length:sizeof(a) atIndex:3];
            for (int i = 0; i < iters; ++i)
                [e dispatchThreadgroups:MTLSizeMake(N/8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            printf("  %-34s: %.3f ms | %.1f GB/s\n", name, ms, bytes / (ms * 1e-3) / 1e9);
        };

        // 1. StorageModeShared fresh buffer
        id<MTLBuffer> b_shared = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        memset(b_shared.contents, 0x3C, bytes);
        run_bench("StorageModeShared (newBuffer)", b_shared, 0);

        // 2. StorageModePrivate via blit
        id<MTLBuffer> b_priv = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            [be copyFromBuffer:b_shared sourceOffset:0 toBuffer:b_priv destinationOffset:0 size:bytes];
            [be endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        run_bench("StorageModePrivate (blit)", b_priv, 0);

        // 3. mmap(MAP_PRIVATE) on real Blackfrost shard 1
        std::string shard_path = std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/Muse-Glimmer-1.5-30B-DERISKED/model-00001-of-00012.safetensors";
        int fd = open(shard_path.c_str(), O_RDONLY);
        struct stat st{}; fstat(fd, &st);
        void* p = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        size_t pg = sysconf(_SC_PAGESIZE);
        size_t al = ((st.st_size + pg - 1) / pg) * pg;
        id<MTLBuffer> b_mmap = [dev newBufferWithBytesNoCopy:p length:al options:MTLResourceStorageModeShared deallocator:nil];
        run_bench("mmap MAP_PRIVATE NoCopy (shard1)", b_mmap, 128);
        munmap(p, st.st_size); close(fd);
    }
    return 0;
}
