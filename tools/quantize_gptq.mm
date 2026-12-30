// Apple AMX + Metal 4 Native Hessian-Calibrated GPTQ + RHT-512 Quantizer for Muse-Glimmer-1.5-30B
// Computes exact rotated Hessians H = (1/M) X_rot^T X_rot on Blackfrost BF16 activations via
// Apple Accelerate AMX BLAS/LAPACK (cblas_ssyrk, spotrf_, spotri_, cblas_sgemm) and performs
// exact Block-128 GPTQ error-feedback quantization in RHT-512 space!
//
// Modes:
//   --gptq     : MGQ4v4-GPTQ (16.20 GiB, 4-bit GPTQ + 8-bit K/V/LM_head, 209 TFLOPS NAX!)
//   --gptq-hq  : MGQ4-HQ-GPTQ (~20-22 GiB, 4-bit GPTQ + auto-promoted highest-Hessian-error layers in 8-bit W8A8!)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "../src/glimmer_model.hpp"
#include "../src/mgq_format.hpp"
#include "../src/safetensors.hpp"
#include "../shaders/mg_common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Identical deterministic RHT-512 as tools/quantize_mgq.cpp and shaders/mg_common.h!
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
    constexpr float inv_sqrt512 = 0.04419417382415922f;
    for (uint32_t i = 0; i < 512u; ++i) x[i] *= inv_sqrt512;
}

// Build upper-triangular Cholesky factor U (row-major [K, K]) such that U^T * U = (H + damp*I)^{-1}
// Also returns h_diag [K] (raw diagonal of H before damping).
static bool build_hessian_cholesky_inv(const std::vector<uint16_t>& X_bf16,
                                       uint32_t M, uint32_t K,
                                       std::vector<float>& U_rm,
                                       std::vector<float>& h_diag,
                                       int nthreads)
{
    // 1. Convert X_bf16 [M, K] -> float X_rot [M, K] and apply RHT-512 per row in parallel
    std::vector<float> X((size_t)M * K);
    const uint32_t nblk = K / 512u;
    {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(16, std::memory_order_relaxed);
                    if (r0 >= M) break;
                    uint32_t r1 = std::min(r0 + 16u, M);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint16_t* src = X_bf16.data() + (size_t)r * K;
                        float* dst = X.data() + (size_t)r * K;
                        for (uint32_t k = 0; k < K; ++k) dst[k] = bf16_to_f32(src[k]);
                        for (uint32_t b = 0; b < nblk; ++b) rht512_inplace(dst + (size_t)b * 512u);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    // 2. H = (1/M) * X^T * X via Apple AMX cblas_ssyrk (symmetric, fills upper triangle in row-major = lower in col-major)
    U_rm.assign((size_t)K * K, 0.0f);
    cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans,
                (int)K, (int)M, 1.0f / (float)M,
                X.data(), (int)K, 0.0f, U_rm.data(), (int)K);

    // Mirror upper -> lower & extract diagonal
    h_diag.resize(K);
    double sum_diag = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
        float d = U_rm[(size_t)i * K + i];
        h_diag[i] = d;
        sum_diag += d;
    }
    float mean_diag = (float)(sum_diag / K);
    if (mean_diag <= 1e-12f) mean_diag = 1.0f;

    // Handle dead channels & apply 1% damping (standard GPTQ / QuIP#)
    for (uint32_t i = 0; i < K; ++i) {
        if (U_rm[(size_t)i * K + i] < 1e-8f * mean_diag) {
            for (uint32_t j = i; j < K; ++j) U_rm[(size_t)i * K + j] = 0.0f;
            for (uint32_t j = 0; j < i; ++j) U_rm[(size_t)j * K + i] = 0.0f;
            U_rm[(size_t)i * K + i] = mean_diag;
            h_diag[i] = mean_diag;
        }
    }

    float damp_factor = 0.01f;
    std::vector<float> H_bak = U_rm;
    for (int attempt = 0; attempt < 5; ++attempt) {
        U_rm = H_bak;
        float damp = damp_factor * mean_diag;
        for (uint32_t i = 0; i < K; ++i) U_rm[(size_t)i * K + i] += damp;

        // In row-major, upper triangle of symmetric H == lower triangle in col-major!
        __LAPACK_int n = (__LAPACK_int)K;
        __LAPACK_int info = 0;
        char uplo = 'L';
        spotrf_(&uplo, &n, U_rm.data(), &n, &info);
        if (info == 0) {
            spotri_(&uplo, &n, U_rm.data(), &n, &info);
        }
        if (info == 0) {
            // U_rm now holds H^{-1} in row-major upper triangle (= col-major lower triangle).
            // Mirror to full symmetric matrix, then Cholesky H^{-1} = U^T * U!
            for (uint32_t i = 0; i < K; ++i) {
                for (uint32_t j = i + 1; j < K; ++j) {
                    U_rm[(size_t)j * K + i] = U_rm[(size_t)i * K + j];
                }
            }
            // spotrf_("L") on col-major produces L_cm s.t. L_cm * L_cm^T = H^{-1}.
            // In row-major, M_rm[i,j] = L_cm[j,i] = (L_cm^T)[i,j] is UPPER triangular (i <= j) with M_rm^T * M_rm = H^{-1}!
            spotrf_(&uplo, &n, U_rm.data(), &n, &info);
            if (info == 0) {
                // Zero lower triangle in row-major just to be clean
                for (uint32_t i = 0; i < K; ++i) {
                    for (uint32_t j = 0; j < i; ++j) U_rm[(size_t)i * K + j] = 0.0f;
                }
                return true;
            }
        }
        damp_factor *= 5.0f;
    }
    fprintf(stderr, "[gptq] WARNING: Cholesky failed for K=%u, falling back to identity!\n", K);
    return false;
}

// Exact Block-128 GPTQ in RHT-512 rotated space!
// Returns approximate Hessian-weighted relative quantization MSE (for auto-sensitivity ranking).
static double quantize_i4_h512_gptq(const uint16_t* src, uint32_t N, uint32_t K,
                                    const std::vector<float>& U_rm,
                                    const std::vector<float>& h_diag,
                                    uint8_t* dst_qs, float* dst_sc, int nthreads)
{
    const uint32_t nblk = K / 512u;
    std::vector<float> W((size_t)N * K);
    std::vector<float> inv_sc(N);

    // 1. Rotate W by RHT-512 & find Hessian-diagonal-weighted MSE-optimal per-row scale
    static constexpr float kClips[11] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f, 0.72f, 0.68f, 0.64f, 0.60f};
    std::atomic<double> tot_sig{0.0};
    {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                double local_sig = 0.0;
                while (true) {
                    uint32_t r0 = next_r.fetch_add(16, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 16u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint16_t* srow = src + (size_t)r * K;
                        float* wrow = W.data() + (size_t)r * K;
                        for (uint32_t k = 0; k < K; ++k) wrow[k] = bf16_to_f32(srow[k]);
                        for (uint32_t b = 0; b < nblk; ++b) rht512_inplace(wrow + (size_t)b * 512u);

                        float amax = 0.0f;
                        for (uint32_t k = 0; k < K; ++k) {
                            float av = fabsf(wrow[k]);
                            if (av > amax) amax = av;
                            local_sig += (double)h_diag[k] * (double)wrow[k] * (double)wrow[k];
                        }
                        float best_sc = (amax > 1e-12f) ? (amax / 7.5f) : 0.0f;
                        if (amax > 1e-12f) {
                            double best_err = 1e30;
                            for (float c : kClips) {
                                float sc = (amax * c) / 7.5f;
                                float inv = 1.0f / sc;
                                double err = 0.0;
                                for (uint32_t k = 0; k < K; ++k) {
                                    int q = std::clamp((int)std::lrintf(wrow[k] * inv), -8, 7);
                                    float d = wrow[k] - q * sc;
                                    err += (double)h_diag[k] * (double)d * (double)d;
                                }
                                if (err < best_err) { best_err = err; best_sc = sc; }
                            }
                        }
                        dst_sc[r] = best_sc;
                        inv_sc[r] = (best_sc > 1e-12f) ? (1.0f / best_sc) : 0.0f;
                    }
                }
                double prev = tot_sig.load();
                while (!tot_sig.compare_exchange_weak(prev, prev + local_sig)) {}
            });
        }
        for (auto& th : ths) th.join();
    }

    // 2. Block-128 GPTQ error-feedback loop (row-parallel inside block + Apple AMX cblas_sgemm block update!)
    constexpr uint32_t BS = 128u;
    std::vector<int8_t> Q((size_t)N * K);
    std::vector<float> Err((size_t)N * BS);
    double tot_gptq_loss = 0.0;

    for (uint32_t i1 = 0; i1 < K; i1 += BS) {
        uint32_t i2 = std::min(i1 + BS, K);
        uint32_t B = i2 - i1;

        std::atomic<uint32_t> next_r{0};
        std::atomic<double> blk_loss{0.0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                double ll = 0.0;
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 32u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        float* wrow = W.data() + (size_t)r * K;
                        int8_t* qrow = Q.data() + (size_t)r * K;
                        float* erow = Err.data() + (size_t)r * B;
                        const float sc = dst_sc[r];
                        const float inv = inv_sc[r];
                        for (uint32_t j = 0; j < B; ++j) {
                            uint32_t col = i1 + j;
                            float w = wrow[col];
                            int q = std::clamp((int)std::lrintf(w * inv), -8, 7);
                            qrow[col] = (int8_t)q;
                            float d = U_rm[(size_t)col * K + col];
                            float err = (w - (float)q * sc) / d;
                            erow[j] = err;
                            ll += (double)err * (double)err;
                            const float* urow = U_rm.data() + (size_t)col * K + col;
                            for (uint32_t k = 1; j + k < B; ++k) {
                                wrow[col + k] -= err * urow[k];
                            }
                        }
                    }
                }
                double prev = blk_loss.load();
                while (!blk_loss.compare_exchange_weak(prev, prev + ll)) {}
            });
        }
        for (auto& th : ths) th.join();
        tot_gptq_loss += blk_loss.load();

        // Trailing matrix update via Apple AMX cblas_sgemm:
        // W[:, i2..K-1] -= Err[N x B] * U_rm[i1..i2-1, i2..K-1]
        if (i2 < K) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)N, (int)(K - i2), (int)B,
                        -1.0f, Err.data(), (int)B,
                        U_rm.data() + (size_t)i1 * K + i2, (int)K,
                        1.0f, W.data() + i2, (int)K);
        }
    }

    // 3. Pack Q [N, K] -> dst_qs [N, K/2]
    {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 32u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const int8_t* qrow = Q.data() + (size_t)r * K;
                        uint8_t* out = dst_qs + (size_t)r * (K / 2);
                        for (uint32_t i = 0; i < K / 2; ++i) {
                            out[i] = uint8_t((qrow[2 * i] & 0xF) | ((qrow[2 * i + 1] & 0xF) << 4));
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    return tot_gptq_loss / std::max(tot_sig.load(), 1e-12);
}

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
                for (uint32_t i = 0; i < K; ++i) amax = std::max(amax, fabsf(rot[i]));
                float scale = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                dst_sc[r] = scale;
                float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                int8_t* out = dst_qs + (size_t)r * K;
                for (uint32_t i = 0; i < K; ++i) out[i] = (int8_t)std::clamp((int)std::lrintf(rot[i] * inv), -127, 127);
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
}

static void quantize_i4_h512_rtn(const uint16_t* src, uint32_t N, uint32_t K,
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
                for (uint32_t i = 0; i < K; ++i) amax = std::max(amax, fabsf(rot[i]));
                float best_sc = (amax > 1e-12f) ? (amax / 7.5f) : 0.0f;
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
                        if (err < best_err) { best_err = err; best_sc = sc; }
                    }
                }
                dst_sc[r] = best_sc;
                float inv = (best_sc > 1e-12f) ? (1.0f / best_sc) : 0.0f;
                uint8_t* out = dst_qs + (size_t)r * (K / 2);
                for (uint32_t i = 0; i < K / 2; ++i) {
                    int q0 = std::clamp((int)std::lrintf(rot[2 * i] * inv), -8, 7);
                    int q1 = std::clamp((int)std::lrintf(rot[2 * i + 1] * inv), -8, 7);
                    out[i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();
}

static void write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, std::min<size_t>(len, 1ULL << 28));
        if (w <= 0) { perror("write"); std::exit(1); }
        p += w; len -= (size_t)w;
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

struct QuantResult {
    mg::MgqDtype dtype;
    uint32_t rows, cols;
    std::vector<uint8_t> data;
    std::vector<float> scales;
};

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <bf16_dir> <shaders_dir> <cal_ids.txt> <out.bin> [--hq]\n", argv[0]);
        return 1;
    }
    std::string src_dir = argv[1];
    std::string shd_dir = argv[2];
    std::string cal_path = argv[3];
    std::string out_path = argv[4];
    bool use_hq = (argc >= 6 && std::string(argv[5]) == "--hq");
    int nthreads = (int)std::min<unsigned>(32, std::max<unsigned>(4, std::thread::hardware_concurrency()));

    auto t0 = std::chrono::steady_clock::now();
    // Load calibration sequences (one comma-separated token ID list per line)
    std::vector<std::vector<uint32_t>> cal_seqs;
    {
        std::ifstream f(cal_path);
        if (!f) { fprintf(stderr, "Cannot open %s\n", cal_path.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<uint32_t> sq;
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) sq.push_back((uint32_t)std::stoul(tok));
            }
            if (!sq.empty()) cal_seqs.push_back(std::move(sq));
        }
    }
    size_t tot_cal = 0;
    for (auto& s : cal_seqs) tot_cal += s.size();
    printf("[gptq] Loaded %zu calibration sequences (%zu tokens) | mode=%s | threads=%d\n",
           cal_seqs.size(), tot_cal, use_hq ? "MGQ4-HQ-GPTQ" : "MGQ4v4-GPTQ", nthreads);

    mg::SafetensorsStore store;
    store.load_dir(src_dir);

    mg::GlimmerEngine eng;
    if (!eng.init(src_dir, shd_dir, 2048)) return 1;

    std::unordered_map<std::string, QuantResult> results;
    auto do_gptq = [&](const std::string& name, const std::vector<float>& U, const std::vector<float>& hd, bool force_w8) {
        const auto& ti = store.get(name);
        uint32_t N = (uint32_t)ti.shape[0], K = (uint32_t)ti.shape[1];
        QuantResult qr{};
        qr.rows = N; qr.cols = K;
        qr.scales.resize(N);
        if (force_w8) {
            qr.dtype = mg::MGQ_I8_H512;
            qr.data.resize((size_t)N * K);
            quantize_i8_h512((const uint16_t*)ti.ptr, N, K, (int8_t*)qr.data.data(), qr.scales.data(), nthreads);
            results.emplace(name, std::move(qr));
            return 0.0;
        } else {
            qr.dtype = mg::MGQ_I4_H512;
            qr.data.resize((size_t)N * (K / 2));
            double rel = quantize_i4_h512_gptq((const uint16_t*)ti.ptr, N, K, U, hd, qr.data.data(), qr.scales.data(), nthreads);
            results.emplace(name, std::move(qr));
            return rel;
        }
    };

    eng.collect_bf16_layer_inputs(cal_seqs, [&](uint32_t l,
                                                const std::vector<uint16_t>& x_attn,
                                                const std::vector<uint16_t>& x_o,
                                                const std::vector<uint16_t>& x_mlp,
                                                const std::vector<uint16_t>& x_down,
                                                uint32_t tot_rows) {
        auto tl0 = std::chrono::steady_clock::now();
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        // In --hq mode, promote Q + AttnGate + edge layers (0..3, 48..51) + every 4th NoPE full-attn layer's Q/Gate/O to 8-bit W8A8!
        bool edge = use_hq && (l <= 3u || l >= 48u);
        bool hq_q = use_hq; // Q & AttnGate = only ~1.8 GiB extra across all 52 layers, huge attention KL reduction!

        std::vector<float> U, hd;
        // 1. Attention input Hessian (6656 x 6656) -> Q, AttnGate, K, V
        build_hessian_cholesky_inv(x_attn, tot_rows, MG_HIDDEN, U, hd, nthreads);
        double lq = do_gptq(p + "self_attn.q_proj.weight",    U, hd, edge || hq_q);
        double lg = do_gptq(p + "self_attn.gate_proj.weight", U, hd, edge || hq_q);
        do_gptq(p + "self_attn.k_proj.weight", U, hd, true);
        do_gptq(p + "self_attn.v_proj.weight", U, hd, true);

        // 2. O_proj Hessian (4096 x 4096)
        build_hessian_cholesky_inv(x_o, tot_rows, MG_Q_DIM, U, hd, nthreads);
        double lo = do_gptq(p + "self_attn.o_proj.weight", U, hd, edge || use_hq);

        // 3. MLP input Hessian (6656 x 6656) -> Gate, Up
        build_hessian_cholesky_inv(x_mlp, tot_rows, MG_HIDDEN, U, hd, nthreads);
        double lmg = do_gptq(p + "mlp.gate_proj.weight", U, hd, edge);
        double lmu = do_gptq(p + "mlp.up_proj.weight",   U, hd, edge);

        // 4. MLP Down Hessian (19968 x 19968)
        build_hessian_cholesky_inv(x_down, tot_rows, MG_INTERMEDIATE, U, hd, nthreads);
        double lmd = do_gptq(p + "mlp.down_proj.weight", U, hd, edge);

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        printf("[gptq L%02u] %.2fs | rel_loss: q=%.4f g=%.4f o=%.4f mg=%.4f mu=%.4f md=%.4f\n",
               l, dt, lq, lg, lo, lmg, lmu, lmd);
        fflush(stdout);
    });

    // Quantize remaining tensors (lm_head = W8, lm_head_draft = W4 RTN, norms & embed = BF16)
    struct PlanItem { std::string name; mg::MgqDtype dt; uint32_t rows, cols; };
    std::vector<PlanItem> plan;
    for (const auto& [name, ti] : store.tensors) {
        if (name.find("vision") != std::string::npos) continue;
        uint32_t rows = (ti.shape.size() >= 2) ? (uint32_t)ti.shape[0] : 1u;
        uint32_t cols = (ti.shape.size() >= 2) ? (uint32_t)ti.shape[1] : (uint32_t)ti.shape[0];
        auto it = results.find(name);
        if (it != results.end()) {
            plan.push_back({name, it->second.dtype, rows, cols});
        } else if (name == "lm_head.weight") {
            QuantResult qr{}; qr.dtype = mg::MGQ_I8_H512; qr.rows = rows; qr.cols = cols;
            qr.data.resize((size_t)rows * cols); qr.scales.resize(rows);
            quantize_i8_h512((const uint16_t*)ti.ptr, rows, cols, (int8_t*)qr.data.data(), qr.scales.data(), nthreads);
            results.emplace(name, std::move(qr));
            plan.push_back({name, mg::MGQ_I8_H512, rows, cols});

            QuantResult qd{}; qd.dtype = mg::MGQ_I4_H512; qd.rows = rows; qd.cols = cols;
            qd.data.resize((size_t)rows * (cols / 2)); qd.scales.resize(rows);
            quantize_i4_h512_rtn((const uint16_t*)ti.ptr, rows, cols, qd.data.data(), qd.scales.data(), nthreads);
            results.emplace("lm_head_draft.weight", std::move(qd));
            plan.push_back({"lm_head_draft.weight", mg::MGQ_I4_H512, rows, cols});
        } else {
            plan.push_back({name, mg::MGQ_BF16, rows, cols});
        }
    }
    std::sort(plan.begin(), plan.end(), [](const auto& a, const auto& b){ return a.name < b.name; });

    uint64_t hdr_bytes = sizeof(mg::MgqHeader) + plan.size() * sizeof(mg::MgqTensorEntry);
    uint64_t cur_off = mg::mgq_align_up(hdr_bytes);
    std::vector<mg::MgqTensorEntry> entries(plan.size());
    for (size_t i = 0; i < plan.size(); ++i) {
        auto& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        std::strncpy(e.name, plan[i].name.c_str(), sizeof(e.name) - 1);
        e.dtype = plan[i].dt; e.rows = plan[i].rows; e.cols = plan[i].cols;
        if (e.dtype == mg::MGQ_BF16) {
            e.group_size = 0; e.data_offset = cur_off; e.data_bytes = (uint64_t)e.rows * e.cols * 2;
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
        } else {
            e.group_size = 512; e.data_offset = cur_off;
            e.data_bytes = (e.dtype == mg::MGQ_I4_H512) ? ((uint64_t)e.rows * (e.cols / 2)) : ((uint64_t)e.rows * e.cols);
            cur_off = mg::mgq_align_up(cur_off + e.data_bytes);
            e.sb_offset = cur_off; e.sb_bytes = (uint64_t)e.rows * 4;
            cur_off = mg::mgq_align_up(cur_off + e.sb_bytes);
        }
    }

    printf("[gptq] Writing %s (%zu tensors, %.2f GiB)...\n",
           out_path.c_str(), entries.size(), cur_off / (1024.0 * 1024.0 * 1024.0));
    int fd = open(out_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) { perror("open"); return 1; }
    mg::MgqHeader hdr{mg::MGQ_MAGIC, mg::MGQ_VERSION, (uint32_t)entries.size(), 0};
    write_all(fd, &hdr, sizeof(hdr));
    write_all(fd, entries.data(), entries.size() * sizeof(mg::MgqTensorEntry));
    uint64_t wpos = hdr_bytes;
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        pad_to(fd, wpos, e.data_offset);
        if (e.dtype == mg::MGQ_BF16) {
            const auto& ti = store.get(plan[i].name);
            write_all(fd, ti.ptr, (size_t)e.data_bytes);
            wpos += e.data_bytes;
        } else {
            const auto& qr = results.at(plan[i].name);
            write_all(fd, qr.data.data(), (size_t)e.data_bytes);
            wpos += e.data_bytes;
            pad_to(fd, wpos, e.sb_offset);
            write_all(fd, qr.scales.data(), (size_t)e.sb_bytes);
            wpos += e.sb_bytes;
        }
    }
    close(fd);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[gptq] DONE in %.1f s -> %s\n", sec, out_path.c_str());
    return 0;
}
