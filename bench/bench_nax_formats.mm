// Benchmark Metal 4 NAX Split-K (M=16) + hardware INT8 / INT4 cooperative matmul2d
// + dry-run compilation check of all engine shaders (mg_ops, mg_gemm_nax, mg_attn)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

static const char* kBenchSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct Args { uint M; uint N; uint K; uint SK; };

// 1. Split-K BF16 NAX GEMM for M=16 (DFlash-2 verify): each split writes FP32 partial [SK, M, N]
[[kernel, max_total_threads_per_threadgroup(128)]]
void nax_bf16_16x64_sk(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant Args& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const int k_tiles = int(a.K) / 64;
    const int tiles_per_sp = (k_tiles + int(a.SK) - 1) / int(a.SK);
    const int k_start = sp * tiles_per_sp * 64;
    const int k_end = min(int(a.K), (sp + 1) * tiles_per_sp * 64);
    if (k_start >= k_end) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 16>(k_start, m0);
    auto sB0 = tB.slice<64, 64>(k_start, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0.0f;

    for (int k = k_start; k < k_end; k += 64) {
        auto sA = tA.slice<64, 16>(k, m0);
        auto sB = tB.slice<64, 64>(k, n0);
        op.run(sA, sB, cTile);
    }

    device float* dst = partial + ulong(sp) * a.M * a.N;
    auto tP = tensor<device float, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    cTile.store(tP.slice<64, 16>(n0, m0));
}

// 2. Native INT8 x INT8 -> INT32 NAX GEMM (FITQ 2.0 direct-INT8 target!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void nax_int8_16x64_sk(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device int32_t* partial [[buffer(2)]],
    constant Args& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 16;
    const int sp = int(tg.z);
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    const int k_tiles = int(a.K) / 64;
    const int tiles_per_sp = (k_tiles + int(a.SK) - 1) / int(a.SK);
    const int k_start = sp * tiles_per_sp * 64;
    const int k_end = min(int(a.K), (sp + 1) * tiles_per_sp * 64);
    if (k_start >= k_end) return;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));

    constexpr auto desc = matmul2d_descriptor(
        16, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 16>(k_start, m0);
    auto sB0 = tB.slice<64, 64>(k_start, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0;

    for (int k = k_start; k < k_end; k += 64) {
        auto sA = tA.slice<64, 16>(k, m0);
        auto sB = tB.slice<64, 64>(k, n0);
        op.run(sA, sB, cTile);
    }

    device int32_t* dst = partial + ulong(sp) * a.M * a.N;
    auto tP = tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>(dst, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));
    cTile.store(tP.slice<64, 16>(n0, m0));
}

// 3. Native INT8 64x64 NAX GEMM (prefill peak TOPS check!)
[[kernel, max_total_threads_per_threadgroup(128)]]
void nax_int8_64x64(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device int32_t* C [[buffer(2)]],
    constant Args& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    using namespace mpp::tensor_ops;
    const int n0 = int(tg.x) * 64;
    const int m0 = int(tg.y) * 64;
    if (m0 >= int(a.M) || n0 >= int(a.N)) return;

    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.M)));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(int32_t(a.K), int32_t(a.N)));
    auto tC = tensor<device int32_t, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(int32_t(a.N), int32_t(a.M)));

    constexpr auto desc = matmul2d_descriptor(
        64, 64, 64,
        false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto sA0 = tA.slice<64, 64>(0, m0);
    auto sB0 = tB.slice<64, 64>(0, n0);
    auto cTile = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cTile.get_capacity(); ++i)
        if (cTile.is_valid_element(i)) cTile[i] = 0;

    for (int k = 0; k < int(a.K); k += 64) {
        auto sA = tA.slice<64, 64>(k, m0);
        auto sB = tB.slice<64, 64>(k, n0);
        op.run(sA, sB, cTile);
    }
    cTile.store(tC.slice<64, 64>(n0, m0));
}
)METAL";

struct Args { uint32_t M, N, K, SK; };

static std::string read_text(const std::string& p) {
    std::ifstream ifs(p);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeFast;
        NSError* err = nil;

        // First: verify all engine shaders compile cleanly!
        std::string sdir = "shaders";
        auto strip = [](std::string s) {
            size_t p = s.find("#include \"mg_common.h\"");
            if (p != std::string::npos) s.replace(p, 22, "");
            return s;
        };
        std::string eng_src = read_text(sdir + "/mg_common.h") + "\n"
            + strip(read_text(sdir + "/mg_ops.metal")) + "\n"
            + strip(read_text(sdir + "/mg_gemm_nax.metal")) + "\n"
            + strip(read_text(sdir + "/mg_attn.metal")) + "\n";
        id<MTLLibrary> eng_lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:eng_src.c_str()]
                                                   options:opts error:&err];
        if (!eng_lib) {
            fprintf(stderr, "ENGINE SHADER COMPILE FAILED:\n%s\n", err.localizedDescription.UTF8String);
            return 1;
        }
        printf("[OK] All engine shaders (mg_ops + mg_gemm_nax + mg_attn) compiled cleanly for Metal 4.0!\n\n");

        // Second: benchmark Split-K BF16 & INT8 NAX on K=6656, N=19968
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kBenchSrc] options:opts error:&err];
        if (!lib) { fprintf(stderr, "Bench compile err: %s\n", err.localizedDescription.UTF8String); return 1; }

        auto make_pso = [&](const char* name) {
            NSError* e = nil;
            return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithUTF8String:name]] error:&e];
        };
        id<MTLComputePipelineState> pso_bf16_sk = make_pso("nax_bf16_16x64_sk");
        id<MTLComputePipelineState> pso_i8_sk   = make_pso("nax_int8_16x64_sk");
        id<MTLComputePipelineState> pso_i8_64   = make_pso("nax_int8_64x64");

        const uint32_t K = 6656, N = 19968;
        id<MTLBuffer> bufA_bf = [dev newBufferWithLength:(size_t)64 * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB_bf = [dev newBufferWithLength:(size_t)N * K * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufP    = [dev newBufferWithLength:(size_t)8 * 64 * N * 4 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bufA_i8 = [dev newBufferWithLength:(size_t)1024 * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB_i8 = [dev newBufferWithLength:(size_t)N * K options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC_i32 = [dev newBufferWithLength:(size_t)1024 * N * 4 options:MTLResourceStorageModePrivate];
        memset(bufA_bf.contents, 0x3C, (size_t)64 * K * 2);
        memset(bufB_bf.contents, 0x3C, (size_t)N * K * 2);
        memset(bufA_i8.contents, 1, (size_t)1024 * K);
        memset(bufB_i8.contents, 1, (size_t)N * K);

        auto bench_sk = [&](const char* label, id<MTLComputePipelineState> pso, id<MTLBuffer> bA, id<MTLBuffer> bB,
                            double w_bytes, uint32_t M, uint32_t SK) {
            Args a{M, N, K, SK};
            MTLSize grid = MTLSizeMake((N + 63) / 64, (M + 15) / 16, SK);
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:bA offset:0 atIndex:0];
                [enc setBuffer:bB offset:0 atIndex:1];
                [enc setBuffer:bufP offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 40;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bA offset:0 atIndex:0];
            [enc setBuffer:bB offset:0 atIndex:1];
            [enc setBuffer:bufP offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            for (int i = 0; i < iters; ++i)
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            double tflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12;
            double bw = w_bytes / (ms * 1e-3) / 1e9;
            printf("  %-18s M=%2u SK=%u: %6.3f ms | %6.2f TFLOPS/TOPS | eff W-BW = %6.1f GB/s\n",
                   label, M, SK, ms, tflops, bw);
        };

        printf("=== BF16 NAX Split-K Sweep (265.8 MB weights, M=16 DFlash-2 verify) ===\n");
        for (uint32_t sk : {1u, 2u, 4u, 8u})
            bench_sk("BF16 NAX 16x64", pso_bf16_sk, bufA_bf, bufB_bf, (double)N * K * 2, 16, sk);

        printf("\n=== INT8 NAX Split-K Sweep (132.9 MB weights, FITQ 2.0 direct-INT8 target!) ===\n");
        for (uint32_t sk : {1u, 2u, 4u, 8u})
            bench_sk("INT8 NAX 16x64", pso_i8_sk, bufA_i8, bufB_i8, (double)N * K, 16, sk);

        // Peak INT8 TOPS at M=1024
        {
            Args a{1024, N, K, 1};
            MTLSize grid = MTLSizeMake((N + 63) / 64, 1024 / 64, 1);
            for (int w = 0; w < 3; ++w) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_i8_64];
                [enc setBuffer:bufA_i8 offset:0 atIndex:0];
                [enc setBuffer:bufB_i8 offset:0 atIndex:1];
                [enc setBuffer:bufC_i32 offset:0 atIndex:2];
                [enc setBytes:&a length:sizeof(a) atIndex:3];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            const int iters = 15;
            auto t0 = std::chrono::steady_clock::now();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_i8_64];
            [enc setBuffer:bufA_i8 offset:0 atIndex:0];
            [enc setBuffer:bufB_i8 offset:0 atIndex:1];
            [enc setBuffer:bufC_i32 offset:0 atIndex:2];
            [enc setBytes:&a length:sizeof(a) atIndex:3];
            for (int i = 0; i < iters; ++i)
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1000.0 / iters;
            double tops = (2.0 * 1024.0 * N * K) / (ms * 1e-3) / 1e12;
            printf("\n=== Peak INT8 NAX Prefill (M=1024, 64x64) ===\n");
            printf("  INT8 NAX 64x64     M=1024: %6.3f ms | %6.2f TOPS\n", ms, tops);
        }
    }
    return 0;
}
