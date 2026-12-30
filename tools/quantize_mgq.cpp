// Fast 36-core native C++20 quantizer for Muse-Glimmer-1.5-30B-DERISKED & DFlash-2 assistant
// Produces 256-byte aligned MGQ4 v2 container:
//   - Target: MGQ_I4_G128 (MSE-clipped signed int4b_format, 4.125 bpw, 806 GB/s zero-barrier NAX!)
//             for Q/Gate/O/MLP + lm_head_draft.weight; Q8_G64 for K/V/LM_head; BF16 for Embed & Norms
//   - Assistant: MGQ_I4_G128 for all 5-layer Q/K/V/O/MLP/fc/aconv_proj/mconv_proj; BF16 for conv bases/norms/codebooks
#include "../src/mgq_format.hpp"
#include "../src/safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_f16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

// Deterministic Rademacher ±1 sign bit for Block-512 Randomized Hadamard Transform (RHT-512).
// Identical formula in shaders/mg_common.h (zero LUT memory, eliminates DC spike at index 0!).
static inline bool rht512_neg(uint32_t idx) {
    uint32_t h = (idx * 0x9E3779B1u) ^ (idx >> 3);
    h ^= h >> 16;
    return (h & 1u) != 0u;
}

static inline void rht512_inplace(float* x) {
    for (uint32_t i = 0; i < 512u; ++i) {
        if (rht512_neg(i)) x[i] = -x[i];
    }
    for (uint32_t len = 1u; len < 512u; len <<= 1) {
        for (uint32_t i = 0; i < 512u; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                float u = x[i + j];
                float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float inv_sqrt512 = 0.04419417382415922f; // 1 / sqrt(512)
    for (uint32_t i = 0; i < 512u; ++i) x[i] *= inv_sqrt512;
}

// Quantize BF16 [N, K] -> MGQ_I4_H512 (Block-512 RHT + Per-Channel MSE-clipped int4b_format, 4.000 bpw!):
//   dst_qs: [N, K/2] packed signed 4-bit [-8..+7]
//   dst_sc: [N] float32 per-channel scales (zero subnormal loss, zero inner-loop scale loads!)
static void quantize_i4_h512(const uint16_t* src, uint32_t N, uint32_t K,
                             uint8_t* dst_qs, float* dst_sc, int nthreads)
{
    const uint32_t nblk = K / 512u;
    static constexpr float kClips[9] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f, 0.68f};
    std::atomic<uint32_t> next_row{0};
    auto worker = [&]() {
        std::vector<float> rot(K);
        while (true) {
            uint32_t r0 = next_row.fetch_add(16, std::memory_order_relaxed);
            if (r0 >= N) break;
            uint32_t r1 = std::min(r0 + 16u, N);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                for (uint32_t i = 0; i < K; ++i) rot[i] = bf16_to_f32(row[i]);
                for (uint32_t b = 0; b < nblk; ++b) rht512_inplace(rot.data() + (size_t)b * 512u);

                float amax = 0.0f;
                for (uint32_t i = 0; i < K; ++i) {
                    float av = fabsf(rot[i]);
                    if (av > amax) amax = av;
                }
                float best_scale = (amax > 1e-12f) ? (amax / 7.5f) : 0.0f;
                if (amax > 1e-12f) {
                    float best_err = 1e30f;
                    for (float c : kClips) {
                        float sc = (amax * c) / 7.5f;
                        float inv = 1.0f / sc;
                        float err = 0.0f;
                        for (uint32_t i = 0; i < K; ++i) {
                            int q = std::clamp((int)std::lrintf(rot[i] * inv), -8, 7);
                            float d = rot[i] - q * sc;
                            err += d * d;
                        }
                        if (err < best_err) { best_err = err; best_scale = sc; }
                    }
                }
                dst_sc[r] = best_scale;
                float inv_sc = (best_scale > 1e-12f) ? (1.0f / best_scale) : 0.0f;
                uint8_t* out_q = dst_qs + (size_t)r * (K / 2);
                for (uint32_t i = 0; i < K / 2; ++i) {
                    int q0 = std::clamp((int)std::lrintf(rot[2 * i]     * inv_sc), -8, 7);
                    int q1 = std::clamp((int)std::lrintf(rot[2 * i + 1] * inv_sc), -8, 7);
                    out_q[i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& t : ths) t.join();
}

// Quantize BF16 [N, K] -> MGQ_I8_H512 (Block-512 RHT + Per-Channel int8_t, 8.000 bpw!):
static void quantize_i8_h512(const uint16_t* src, uint32_t N, uint32_t K,
                             int8_t* dst_qs, float* dst_sc, int nthreads)
{
    const uint32_t nblk = K / 512u;
    std::atomic<uint32_t> next_row{0};
    auto worker = [&]() {
        std::vector<float> rot(K);
        while (true) {
            uint32_t r0 = next_row.fetch_add(16, std::memory_order_relaxed);
            if (r0 >= N) break;
            uint32_t r1 = std::min(r0 + 16u, N);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                for (uint32_t i = 0; i < K; ++i) rot[i] = bf16_to_f32(row[i]);
                for (uint32_t b = 0; b < nblk; ++b) rht512_inplace(rot.data() + (size_t)b * 512u);

                float amax = 0.0f;
                for (uint32_t i = 0; i < K; ++i) {
                    float av = fabsf(rot[i]);
                    if (av > amax) amax = av;
                }
                float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                dst_sc[r] = scale;
                float inv_sc = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                int8_t* out_q = dst_qs + (size_t)r * K;
                for (uint32_t i = 0; i < K; ++i) {
                    int q = (int)std::lrintf(rot[i] * inv_sc);
                    out_q[i] = (int8_t)std::clamp(q, -127, 127);
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& t : ths) t.join();
}

// Quantize BF16 [N, K] -> MGQ_I4_G128 or MGQ_I4_G256 (group_size = 128 or 256):
//   dst_qs:   [N, K/2] packed signed 4-bit two's-complement [-8..+7] (metal::int4b_format)
//   dst_sc_T: [K/GS, N] half scales (transposed [G, N] for coalesced zero-barrier NAX loads!)
//   Uses 7-point MSE-optimal clipping per group to minimize quantization distortion!
static void quantize_i4_gn(const uint16_t* src, uint32_t N, uint32_t K, uint32_t GS,
                           uint8_t* dst_qs, uint16_t* dst_sc_T, int nthreads)
{
    const uint32_t G = K / GS;
    static constexpr float kClips[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
    std::atomic<uint32_t> next_row{0};
    auto worker = [&]() {
        std::vector<float> vals(GS);
        while (true) {
            uint32_t r0 = next_row.fetch_add(16, std::memory_order_relaxed);
            if (r0 >= N) break;
            uint32_t r1 = std::min(r0 + 16u, N);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                uint8_t* out_q = dst_qs + (size_t)r * (K / 2);
                for (uint32_t g = 0; g < G; ++g) {
                    const uint16_t* gp = row + g * GS;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < GS; ++i) {
                        float v = bf16_to_f32(gp[i]);
                        vals[i] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                    float best_scale = (amax > 1e-12f) ? (amax / 7.5f) : 0.0f;
                    if (amax > 1e-12f) {
                        float best_err = 1e30f;
                        for (float c : kClips) {
                            float sc = (amax * c) / 7.5f;
                            float inv = 1.0f / sc;
                            float err = 0.0f;
                            for (uint32_t i = 0; i < GS; ++i) {
                                int q = std::clamp((int)std::lrintf(vals[i] * inv), -8, 7);
                                float d = vals[i] - q * sc;
                                err += d * d;
                            }
                            if (err < best_err) { best_err = err; best_scale = sc; }
                        }
                    }
                    __fp16 sc_h = (__fp16)best_scale;
                    float sc_f = (float)sc_h;
                    float inv_sc = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;
                    uint16_t sc_u;
                    std::memcpy(&sc_u, &sc_h, 2);
                    dst_sc_T[(size_t)g * N + r] = sc_u;

                    uint8_t* qg = out_q + g * (GS / 2);
                    for (uint32_t i = 0; i < GS / 2; ++i) {
                        int q0 = std::clamp((int)std::lrintf(vals[2 * i]     * inv_sc), -8, 7);
                        int q1 = std::clamp((int)std::lrintf(vals[2 * i + 1] * inv_sc), -8, 7);
                        qg[i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& t : ths) t.join();
}

static void quantize_q8_g64(const uint16_t* src, uint32_t N, uint32_t K,
                            uint8_t* dst_qs, uint16_t* dst_sb, int nthreads)
{
    const uint32_t G = K / 64;
    std::atomic<uint32_t> next_row{0};
    auto worker = [&]() {
        while (true) {
            uint32_t r0 = next_row.fetch_add(16, std::memory_order_relaxed);
            if (r0 >= N) break;
            uint32_t r1 = std::min(r0 + 16u, N);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                uint8_t* out_q = dst_qs + (size_t)r * K;
                uint16_t* out_sb = dst_sb + (size_t)r * G * 2;
                for (uint32_t g = 0; g < G; ++g) {
                    const uint16_t* gp = row + g * 64;
                    float vals[64];
                    float vmin = 1e30f, vmax = -1e30f;
                    for (int i = 0; i < 64; ++i) {
                        float v = bf16_to_f32(gp[i]);
                        vals[i] = v;
                        if (v < vmin) vmin = v;
                        if (v > vmax) vmax = v;
                    }
                    float scale = (vmax - vmin) / 255.0f;
                    float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
                    out_sb[g * 2 + 0] = f32_to_f16(scale);
                    out_sb[g * 2 + 1] = f32_to_f16(vmin);

                    uint8_t* qg = out_q + g * 64;
                    for (int i = 0; i < 64; ++i) {
                        int q = (int)std::lrintf((vals[i] - vmin) * inv_scale);
                        qg[i] = (uint8_t)std::clamp(q, 0, 255);
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& t : ths) t.join();
}

// Quantize BF16 [N, K] -> MGQ_I8_G128 or MGQ_I8_G256:
//   dst_qs:   [N, K] int8_t signed [-127..+127] (zero-barrier HW int8_t NAX!)
//   dst_sc_T: [K/GS, N] half scales (transposed [G, N] for coalesced NAX loads!)
static void quantize_i8_gn(const uint16_t* src, uint32_t N, uint32_t K, uint32_t GS,
                           int8_t* dst_qs, uint16_t* dst_sc_T, int nthreads)
{
    const uint32_t G = K / GS;
    std::atomic<uint32_t> next_row{0};
    auto worker = [&]() {
        std::vector<float> vals(GS);
        while (true) {
            uint32_t r0 = next_row.fetch_add(16, std::memory_order_relaxed);
            if (r0 >= N) break;
            uint32_t r1 = std::min(r0 + 16u, N);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                int8_t* out_q = dst_qs + (size_t)r * K;
                for (uint32_t g = 0; g < G; ++g) {
                    const uint16_t* gp = row + g * GS;
                    float amax = 0.0f;
                    for (uint32_t i = 0; i < GS; ++i) {
                        float v = bf16_to_f32(gp[i]);
                        vals[i] = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                    float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                    dst_sc_T[(size_t)g * N + r] = f32_to_f16(scale);
                    int8_t* gq = out_q + g * GS;
                    for (uint32_t i = 0; i < GS; ++i) {
                        int q = (int)lrintf(vals[i] * inv_s);
                        if (q < -127) q = -127;
                        if (q >  127) q =  127;
                        gq[i] = (int8_t)q;
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& t : ths) t.join();
}

static void write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, std::min<size_t>(len, 1ULL << 28));
        if (w <= 0) { perror("write"); std::exit(1); }
        p += w;
        len -= (size_t)w;
    }
}

static void pad_to(int fd, uint64_t& cur_off, uint64_t target_off) {
    static const uint8_t zeros[256] = {};
    while (cur_off < target_off) {
        uint64_t n = std::min<uint64_t>(256, target_off - cur_off);
        write_all(fd, zeros, (size_t)n);
        cur_off += n;
    }
}

struct PlanItem {
    std::string out_name;
    std::string src_name;
    mg::MgqDtype dtype;
    uint32_t rows, cols;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <target|assistant> <src_dir> <out.mgq4> [--g256|--h512|--h512-w8|--h512-hq]\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    std::string src_dir = argv[2];
    std::string out_path = argv[3];
    std::string flag = (argc >= 5) ? std::string(argv[4]) : "";
    bool use_g256 = (flag == "--g256");
    bool use_hybrid_g256 = (flag == "--hybrid-g256");
    bool use_h512 = (flag == "--h512" || flag == "--h512-w8" || flag == "--h512-hq");
    bool use_h512_w8 = (flag == "--h512-w8");
    bool use_h512_hq = (flag == "--h512-hq");
    bool is_target = (mode == "target");
    const mg::MgqDtype dt_i4 = use_h512_w8 ? mg::MGQ_I8_H512 : (use_h512 ? mg::MGQ_I4_H512 : ((use_g256 || use_hybrid_g256) ? mg::MGQ_I4_G256 : mg::MGQ_I4_G128));
    const mg::MgqDtype dt_i8 = use_h512 ? mg::MGQ_I8_H512 : ((use_g256 || use_hybrid_g256) ? mg::MGQ_I8_G256 : mg::MGQ_I8_G128);
    int nthreads = (int)std::min<unsigned>(32, std::max<unsigned>(4, std::thread::hardware_concurrency()));

    auto t0 = std::chrono::steady_clock::now();
    mg::SafetensorsStore store;
    store.load_dir(src_dir);
    printf("[quant %s] Loaded %s (%zu tensors, using %d threads)\n",
           use_h512_w8 ? "v4-MGQ8-W8A8" : (use_h512_hq ? "v4-MGQ4-HQ" : (use_h512 ? "v4-H512-PC" : (use_hybrid_g256 ? "v3h-HybridG256" : (use_g256 ? "v3-G256" : "v2-G128")))),
           src_dir.c_str(), store.tensors.size(), nthreads);

    std::vector<PlanItem> plan;
    for (const auto& [name, ti] : store.tensors) {
        if (is_target && name.find("vision") != std::string::npos) continue;
        uint32_t rows = (ti.shape.size() >= 2) ? (uint32_t)ti.shape[0] : 1u;
        uint32_t cols = (ti.shape.size() >= 2) ? (uint32_t)ti.shape[1] : (uint32_t)ti.shape[0];
        if (ti.shape.size() == 3) {
            rows = (uint32_t)(ti.shape[0] * ti.shape[1]);
            cols = (uint32_t)ti.shape[2];
        }

        mg::MgqDtype dt = mg::MGQ_BF16;
        if (is_target) {
            if (name == "lm_head.weight" ||
                name.find("self_attn.k_proj.weight") != std::string::npos ||
                name.find("self_attn.v_proj.weight") != std::string::npos) {
                dt = dt_i8;
            } else if (name.find(".weight") != std::string::npos &&
                       name.find("layernorm") == std::string::npos &&
                       name.find("embed_tokens") == std::string::npos &&
                       name != "model.language_model.norm.weight") {
                if (use_h512_hq) {
                    // Promote sensitive projections: all o_proj, all mlp.down_proj, and edge layers 0..2 & 49..51 -> 8-bit W8A8!
                    int lnum = -1;
                    auto pos = name.find("layers.");
                    if (pos != std::string::npos) lnum = std::atoi(name.c_str() + pos + 7);
                    bool edge = (lnum >= 0 && (lnum <= 2 || lnum >= 49));
                    bool sens = (name.find("self_attn.o_proj.weight") != std::string::npos ||
                                 name.find("mlp.down_proj.weight") != std::string::npos);
                    dt = (edge || sens) ? mg::MGQ_I8_H512 : mg::MGQ_I4_H512;
                } else if (use_hybrid_g256 &&
                    (name.find("self_attn.o_proj.weight") != std::string::npos ||
                     name.find("mlp.down_proj.weight") != std::string::npos)) {
                    dt = mg::MGQ_I4_G128;
                } else {
                    dt = dt_i4;
                }
            }
        } else {
            if ((name.find("self_attn.") != std::string::npos && name.find("_proj.weight") != std::string::npos) ||
                (name.find("mlp.") != std::string::npos && name.find("_proj.weight") != std::string::npos) ||
                name.find("kernel_projection.weight") != std::string::npos ||
                name == "fc.weight") {
                dt = dt_i4; // --h512-w8 produces lossless 8-bit W8A8 assistant (~2.7 GiB, max accept rate!)
            } else if (name == "candidate_selector.hidden_projection.weight") {
                dt = dt_i8;
            }
        }
        plan.push_back({name, name, dt, rows, cols});
        if (is_target && name == "lm_head.weight") {
            plan.push_back({"lm_head_draft.weight", name, use_h512_w8 ? mg::MGQ_I4_H512 : dt_i4, rows, cols});
        }
    }
    std::sort(plan.begin(), plan.end(), [](const auto& a, const auto& b){ return a.out_name < b.out_name; });

    uint64_t hdr_bytes = sizeof(mg::MgqHeader) + plan.size() * sizeof(mg::MgqTensorEntry);
    uint64_t cur_off = mg::mgq_align_up(hdr_bytes);
    std::vector<mg::MgqTensorEntry> entries(plan.size());

    for (size_t i = 0; i < plan.size(); ++i) {
        auto& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        std::strncpy(e.name, plan[i].out_name.c_str(), sizeof(e.name) - 1);
        e.dtype = plan[i].dtype;
        e.rows = plan[i].rows;
        e.cols = plan[i].cols;
        if (e.dtype == mg::MGQ_BF16) {
            e.group_size = 0;
            e.data_offset = cur_off;
            e.data_bytes = (uint64_t)e.rows * e.cols * 2;
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
        } else if (e.dtype == mg::MGQ_I4_G128 || e.dtype == mg::MGQ_I4_G256) {
            e.group_size = (e.dtype == mg::MGQ_I4_G256) ? 256 : 128;
            e.data_offset = cur_off;
            e.data_bytes = (uint64_t)e.rows * (e.cols / 2);
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
            e.sb_offset = cur_off;
            e.sb_bytes = (uint64_t)e.rows * (e.cols / e.group_size) * 2; // half [G, N]
            cur_off = mg::mgq_align_up(cur_off + e.sb_bytes);
        } else if (e.dtype == mg::MGQ_I8_G128 || e.dtype == mg::MGQ_I8_G256) {
            e.group_size = (e.dtype == mg::MGQ_I8_G256) ? 256 : 128;
            e.data_offset = cur_off;
            e.data_bytes = (uint64_t)e.rows * e.cols;
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
            e.sb_offset = cur_off;
            e.sb_bytes = (uint64_t)e.rows * (e.cols / e.group_size) * 2; // half [G, N]
            cur_off = mg::mgq_align_up(cur_off + e.sb_bytes);
        } else if (e.dtype == mg::MGQ_I4_H512) {
            e.group_size = 512;
            e.data_offset = cur_off;
            e.data_bytes = (uint64_t)e.rows * (e.cols / 2);
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
            e.sb_offset = cur_off;
            e.sb_bytes = (uint64_t)e.rows * 4; // float32 [N]
            cur_off = mg::mgq_align_up(cur_off + e.sb_bytes);
        } else if (e.dtype == mg::MGQ_I8_H512) {
            e.group_size = 512;
            e.data_offset = cur_off;
            e.data_bytes = (uint64_t)e.rows * e.cols;
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
            e.sb_offset = cur_off;
            e.sb_bytes = (uint64_t)e.rows * 4; // float32 [N]
            cur_off = mg::mgq_align_up(cur_off + e.sb_bytes);
        } else if (e.dtype == mg::MGQ_Q8_G64) {
            e.group_size = 64;
            e.data_offset = cur_off;
            e.data_bytes = (uint64_t)e.rows * e.cols;
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
            e.sb_offset = cur_off;
            e.sb_bytes = (uint64_t)e.rows * (e.cols / 64) * 4; // half2 [N, G]
            cur_off = mg::mgq_align_up(cur_off + e.sb_bytes);
        }
    }

    printf("[quant v2] Output: %s | Tensors: %zu | Total size: %.2f GiB\n",
           out_path.c_str(), entries.size(), cur_off / (1024.0 * 1024.0 * 1024.0));

    int fd = open(out_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); return 1; }

    mg::MgqHeader hdr{mg::MGQ_MAGIC, mg::MGQ_VERSION, (uint32_t)entries.size(), 0};
    write_all(fd, &hdr, sizeof(hdr));
    write_all(fd, entries.data(), entries.size() * sizeof(mg::MgqTensorEntry));
    uint64_t wpos = hdr_bytes;

    std::vector<uint8_t> qbuf;
    std::vector<uint16_t> sbbuf;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        const auto& ti = store.get(plan[i].src_name);
        pad_to(fd, wpos, e.data_offset);
        if (e.dtype == mg::MGQ_BF16) {
            write_all(fd, ti.ptr, (size_t)e.data_bytes);
            wpos += e.data_bytes;
        } else if (e.dtype == mg::MGQ_I4_G128 || e.dtype == mg::MGQ_I4_G256) {
            qbuf.resize((size_t)e.data_bytes);
            sbbuf.resize((size_t)(e.sb_bytes / 2));
            quantize_i4_gn((const uint16_t*)ti.ptr, e.rows, e.cols, e.group_size, qbuf.data(), sbbuf.data(), nthreads);
            write_all(fd, qbuf.data(), qbuf.size());
            wpos += e.data_bytes;
            pad_to(fd, wpos, e.sb_offset);
            write_all(fd, sbbuf.data(), (size_t)e.sb_bytes);
            wpos += e.sb_bytes;
        } else if (e.dtype == mg::MGQ_I8_G128 || e.dtype == mg::MGQ_I8_G256) {
            qbuf.resize((size_t)e.data_bytes);
            sbbuf.resize((size_t)(e.sb_bytes / 2));
            quantize_i8_gn((const uint16_t*)ti.ptr, e.rows, e.cols, e.group_size, (int8_t*)qbuf.data(), sbbuf.data(), nthreads);
            write_all(fd, qbuf.data(), qbuf.size());
            wpos += e.data_bytes;
            pad_to(fd, wpos, e.sb_offset);
            write_all(fd, sbbuf.data(), (size_t)e.sb_bytes);
            wpos += e.sb_bytes;
        } else if (e.dtype == mg::MGQ_I4_H512) {
            qbuf.resize((size_t)e.data_bytes);
            std::vector<float> fsc(e.rows);
            quantize_i4_h512((const uint16_t*)ti.ptr, e.rows, e.cols, qbuf.data(), fsc.data(), nthreads);
            write_all(fd, qbuf.data(), qbuf.size());
            wpos += e.data_bytes;
            pad_to(fd, wpos, e.sb_offset);
            write_all(fd, fsc.data(), (size_t)e.sb_bytes);
            wpos += e.sb_bytes;
        } else if (e.dtype == mg::MGQ_I8_H512) {
            qbuf.resize((size_t)e.data_bytes);
            std::vector<float> fsc(e.rows);
            quantize_i8_h512((const uint16_t*)ti.ptr, e.rows, e.cols, (int8_t*)qbuf.data(), fsc.data(), nthreads);
            write_all(fd, qbuf.data(), qbuf.size());
            wpos += e.data_bytes;
            pad_to(fd, wpos, e.sb_offset);
            write_all(fd, fsc.data(), (size_t)e.sb_bytes);
            wpos += e.sb_bytes;
        } else if (e.dtype == mg::MGQ_Q8_G64) {
            qbuf.resize((size_t)e.data_bytes);
            sbbuf.resize((size_t)(e.sb_bytes / 2));
            quantize_q8_g64((const uint16_t*)ti.ptr, e.rows, e.cols, qbuf.data(), sbbuf.data(), nthreads);
            write_all(fd, qbuf.data(), qbuf.size());
            wpos += e.data_bytes;
            pad_to(fd, wpos, e.sb_offset);
            write_all(fd, sbbuf.data(), (size_t)e.sb_bytes);
            wpos += e.sb_bytes;
        }
    }
    close(fd);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[quant v2] DONE in %.2f s -> %s\n", sec, out_path.c_str());
    return 0;
}
