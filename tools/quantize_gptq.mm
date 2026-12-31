// SOTA v2 Apple AMX + Metal 4 Native Dual-Stream QEP + SwiGLU Pre-Conditioning +
// Babai Single-Cholesky ActOrder GPTQ + Blocked-BLAS Asymmetric Hessian CD Quantizer
// for Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED (MGQ_I4_H512, 16.20 GiB, 209 TFLOPS NAX!)
//
// Zero-inference-overhead techniques implemented:
//   1. PrefixQuant Sink-Token Weighting Mask (BOS masked on MLP / 0.05 on Attn + p99 L2 soft cap)
//   2. Full-Rank Streaming FP64 Gram Matrices with Exact Per-Row INT8 A8 Simulation
//   3. Dual-Stream Sequential QEP (Quantization Error Propagation: W* = W + alpha * W C^T H_qep^-1)
//   4. Zero-Overhead SwiGLU Pre-FFN Norm Scaling (Gemma 1+w exact BF16 folding)
//   5. Zero-Overhead SwiGLU Diagonal Smoothing (W_up scale /= d_i free lunch, W_down *= d_i)
//   6. Zero-Overhead SwiGLU Serpentine Inter-Block Permutation across 39 x 512 RHT blocks
//   7. Babai Single-Cholesky ActOrder GPTQ (NeurIPS 2025: 1x dpotrf, zero inversion, sqrt(kappa)!)
//   8. Post-GPTQ Blocked-BLAS Asymmetric Hessian Coordinate Descent + Exact O(K) Scale Re-Solve (U=QH)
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
#include <numeric>
#include <sstream>
#include <unordered_set>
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

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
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

static inline void rht512_row(float* x, uint32_t K) {
    const uint32_t nblk = K / 512u;
    for (uint32_t b = 0; b < nblk; ++b) rht512_inplace(x + (size_t)b * 512u);
}

static inline void fake_quant_i8_row(float* x, uint32_t K) {
    float am = 0.0f;
    for (uint32_t k = 0; k < K; ++k) am = std::max(am, fabsf(x[k]));
    if (am <= 1e-8f) return;
    float sc = am / 127.0f;
    float inv = 127.0f / am;
    for (uint32_t k = 0; k < K; ++k) {
        int q = std::clamp((int)std::lrintf(x[k] * inv), -127, 127);
        x[k] = (float)q * sc;
    }
}

// Compute PrefixQuant Sink-Token Weighting Mask:
//   - BOS token (pos_in_seq == 0): w = bos_weight (0.0 on MLP, 0.05 on Attn)
//   - Remaining tokens: soft L2-norm capping at 99th percentile tau: w_r = min(1, (tau / ||x_r||_2)^2)
//   - Normalized so sum(w_r) == 1.0!
static std::vector<float> compute_sink_weights(const std::vector<uint16_t>& X_q,
                                               uint32_t M, uint32_t K,
                                               const std::vector<uint32_t>& seq_lens,
                                               float bos_weight, int nthreads)
{
    std::vector<uint8_t> is_bos(M, 0);
    {
        uint32_t off = 0;
        for (uint32_t sl : seq_lens) {
            if (off < M) is_bos[off] = 1;
            off += sl;
        }
    }
    std::vector<float> norms(M, 0.0f);
    {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(64, std::memory_order_relaxed);
                    if (r0 >= M) break;
                    uint32_t r1 = std::min(r0 + 64u, M);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const uint16_t* row = X_q.data() + (size_t)r * K;
                        double s2 = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            float v = bf16_to_f32(row[k]);
                            s2 += (double)v * v;
                        }
                        norms[r] = (float)std::sqrt(s2);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    std::vector<float> non_bos;
    non_bos.reserve(M);
    for (uint32_t r = 0; r < M; ++r) if (!is_bos[r]) non_bos.push_back(norms[r]);
    std::sort(non_bos.begin(), non_bos.end());
    float tau = non_bos.empty() ? 1.0f : non_bos[(size_t)(0.99 * (non_bos.size() - 1))];
    if (tau < 1e-6f) tau = 1.0f;

    std::vector<float> w(M, 0.0f);
    double sum_w = 0.0;
    for (uint32_t r = 0; r < M; ++r) {
        float wr = is_bos[r] ? bos_weight : 1.0f;
        if (!is_bos[r] && norms[r] > tau) {
            float ratio = tau / norms[r];
            wr = ratio * ratio;
        }
        w[r] = wr;
        sum_w += wr;
    }
    float inv_sum = (sum_w > 1e-12) ? (float)(1.0 / sum_w) : (1.0f / std::max(1u, M));
    for (uint32_t r = 0; r < M; ++r) w[r] *= inv_sum;
    return w;
}

// Streaming FP64 accumulation of exact rotated & A8-simulated moments:
//   H = sum_r w[r] * xq_i8[r]^T * xq_i8[r]       (symmetric [K, K])
//   C = sum_r w[r] * xq_i8[r]^T * (xbf[r] - xq_i8[r])  ([K, K])
struct GramMoments {
    std::vector<double> H; // [K, K] full symmetric
    std::vector<double> C; // [K, K] = G - H
    double mean_diag = 1.0;
};

static GramMoments compute_streaming_grams(const std::vector<uint16_t>& X_bf,
                                           const std::vector<uint16_t>& X_q,
                                           const std::vector<float>& w_tok,
                                           uint32_t M, uint32_t K, int nthreads)
{
    GramMoments gm;
    gm.H.assign((size_t)K * K, 0.0);
    gm.C.assign((size_t)K * K, 0.0);

    constexpr uint32_t CHUNK = 2048u;
    std::vector<float> buf_q((size_t)CHUNK * K);
    std::vector<float> buf_d((size_t)CHUNK * K);
    std::vector<float> tmp_h((size_t)K * K);
    std::vector<float> tmp_c((size_t)K * K);

    for (uint32_t m0 = 0; m0 < M; m0 += CHUNK) {
        uint32_t m1 = std::min(m0 + CHUNK, M);
        uint32_t mc = m1 - m0;

        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                std::vector<float> rq(K), rb(K);
                while (true) {
                    uint32_t r0 = next_r.fetch_add(16, std::memory_order_relaxed);
                    if (r0 >= mc) break;
                    uint32_t r1 = std::min(r0 + 16u, mc);
                    for (uint32_t r = r0; r < r1; ++r) {
                        uint32_t gr = m0 + r;
                        float sw = std::sqrt(std::max(0.0f, w_tok[gr]));
                        float* dq = buf_q.data() + (size_t)r * K;
                        float* dd = buf_d.data() + (size_t)r * K;
                        if (sw == 0.0f) {
                            std::memset(dq, 0, K * sizeof(float));
                            std::memset(dd, 0, K * sizeof(float));
                            continue;
                        }
                        const uint16_t* sq = X_q.data()  + (size_t)gr * K;
                        const uint16_t* sb = X_bf.data() + (size_t)gr * K;
                        for (uint32_t k = 0; k < K; ++k) {
                            rq[k] = bf16_to_f32(sq[k]);
                            rb[k] = bf16_to_f32(sb[k]);
                        }
                        rht512_row(rq.data(), K);
                        fake_quant_i8_row(rq.data(), K); // exact W4A8 simulation!
                        rht512_row(rb.data(), K);
                        for (uint32_t k = 0; k < K; ++k) {
                            float qv = rq[k] * sw;
                            float bv = rb[k] * sw;
                            dq[k] = qv;
                            dd[k] = bv - qv;
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();

        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans,
                    (int)K, (int)mc, 1.0f,
                    buf_q.data(), (int)K, 0.0f, tmp_h.data(), (int)K);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)K, (int)K, (int)mc, 1.0f,
                    buf_q.data(), (int)K, buf_d.data(), (int)K,
                    0.0f, tmp_c.data(), (int)K);

        // Accumulate chunk into FP64 gm.H and gm.C in parallel
        std::atomic<uint32_t> next_i{0};
        std::vector<std::thread> aths;
        for (int t = 0; t < nthreads; ++t) {
            aths.emplace_back([&]() {
                while (true) {
                    uint32_t i0 = next_i.fetch_add(64, std::memory_order_relaxed);
                    if (i0 >= K) break;
                    uint32_t i1 = std::min(i0 + 64u, K);
                    for (uint32_t i = i0; i < i1; ++i) {
                        double* hr = gm.H.data() + (size_t)i * K;
                        double* cr = gm.C.data() + (size_t)i * K;
                        const float* thr = tmp_h.data() + (size_t)i * K;
                        const float* tcr = tmp_c.data() + (size_t)i * K;
                        for (uint32_t j = i; j < K; ++j) hr[j] += (double)thr[j];
                        for (uint32_t j = 0; j < K; ++j) cr[j] += (double)tcr[j];
                    }
                }
            });
        }
        for (auto& th : aths) th.join();
    }

    // Mirror H upper -> lower and compute mean diagonal
    double sum_d = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
        sum_d += gm.H[(size_t)i * K + i];
        for (uint32_t j = i + 1; j < K; ++j) {
            gm.H[(size_t)j * K + i] = gm.H[(size_t)i * K + j];
        }
    }
    gm.mean_diag = (sum_d > 1e-12) ? (sum_d / K) : 1.0;
    return gm;
}

// Pre-computed Babai Single-Cholesky + QEP Solver Bundle per shared input Hessian (reused across Q/Gate & Gate/Up!)
struct SharedHessianSolver {
    uint32_t K = 0;
    double mean_diag = 1.0;
    double damp = 0.01;
    std::vector<double> H_qep_chol; // col-major lower Cholesky of (H + damp_qep * mean_diag * I)
    std::vector<uint32_t> perm;     // ascending diag(H) permutation (back-to-front = actorder!)
    std::vector<uint32_t> desc_ord; // descending diag(H) order (for CD!)
    std::vector<float> R_babai;     // upper-triangular [K, K] s.t. R^T R = H_perm + damp*mean_diag*I
    std::vector<float> H_cd;        // [K, K] FP32 H + tiny 1e-4*mean_diag*I for CD
};

static SharedHessianSolver prepare_solver(const GramMoments& gm, uint32_t K, double damp, double damp_qep, double damp_cd = 1e-3) {
    SharedHessianSolver sv;
    sv.K = K;
    sv.mean_diag = gm.mean_diag;
    sv.damp = damp;

    // 1. Cholesky of H_qep = H + damp_qep * mean_diag * I (for ridge-centered QEP solve)
    sv.H_qep_chol = gm.H;
    double dq = damp_qep;
    for (int att = 0; att < 5; ++att) {
        sv.H_qep_chol = gm.H;
        for (uint32_t i = 0; i < K; ++i) sv.H_qep_chol[(size_t)i * K + i] += dq * gm.mean_diag;
        __LAPACK_int n = (__LAPACK_int)K, info = 0; char uplo = 'L';
        dpotrf_(&uplo, &n, sv.H_qep_chol.data(), &n, &info);
        if (info == 0) break;
        dq *= 3.0;
    }

    // 2. ActOrder permutation: ascending diag(H) so Babai back-to-front visits DESCENDING diag(H)!
    sv.perm.resize(K);
    std::iota(sv.perm.begin(), sv.perm.end(), 0u);
    std::sort(sv.perm.begin(), sv.perm.end(), [&](uint32_t a, uint32_t b) {
        return gm.H[(size_t)a * K + a] < gm.H[(size_t)b * K + b];
    });
    sv.desc_ord.resize(K);
    for (uint32_t i = 0; i < K; ++i) sv.desc_ord[i] = sv.perm[K - 1u - i];

    // 3. Single Cholesky of permuted H_damp: R_rm^T * R_rm = H_perm + damp * mean_diag * I
    std::vector<double> Hp((size_t)K * K);
    double dp = damp;
    for (int att = 0; att < 5; ++att) {
        for (uint32_t i = 0; i < K; ++i) {
            uint32_t pi = sv.perm[i];
            for (uint32_t j = 0; j < K; ++j) {
                Hp[(size_t)i * K + j] = gm.H[(size_t)pi * K + sv.perm[j]];
            }
            if (Hp[(size_t)i * K + i] < 1e-8 * gm.mean_diag) {
                for (uint32_t j = 0; j < K; ++j) Hp[(size_t)i * K + j] = 0.0;
                Hp[(size_t)i * K + i] = gm.mean_diag;
            }
            Hp[(size_t)i * K + i] += dp * gm.mean_diag;
        }
        __LAPACK_int n = (__LAPACK_int)K, info = 0; char uplo = 'L';
        dpotrf_(&uplo, &n, Hp.data(), &n, &info);
        if (info == 0) break;
        dp *= 3.0;
    }
    sv.R_babai.assign((size_t)K * K, 0.0f);
    for (uint32_t i = 0; i < K; ++i) {
        for (uint32_t j = i; j < K; ++j) sv.R_babai[(size_t)i * K + j] = (float)Hp[(size_t)i * K + j];
    }

    // 4. FP32 damped H for CD (prevents small-eigenvalue finite-sample amplification!)
    sv.H_cd.resize((size_t)K * K);
    for (uint32_t i = 0; i < K; ++i) {
        for (uint32_t j = 0; j < K; ++j) {
            double v = gm.H[(size_t)i * K + j];
            if (i == j) v += damp_cd * gm.mean_diag;
            sv.H_cd[(size_t)i * K + j] = (float)v;
        }
    }
    return sv;
}

// Quantize a rotated FP32 weight matrix W_rot [N, K] using:
//   QEP ridge-centered pre-shift -> Babai Single-Cholesky actorder GPTQ -> 3-sweep Blocked-BLAS Asymmetric CD + Exact s*
// Returns relative asymmetric Hessian loss!
static double quantize_i4_h512_qep_babai_cd(const std::vector<float>& W_rot,
                                            uint32_t N, uint32_t K,
                                            const GramMoments& gm,
                                            const SharedHessianSolver& sv,
                                            double alpha_qep,
                                            int cd_sweeps,
                                            uint8_t* dst_qs, float* dst_sc,
                                            int nthreads)
{
    // 1. Ridge-Centered QEP Pre-Shift: W* = W + alpha * (H_qep^-1 * (C * W^T))^T
    std::vector<float> Wstar = W_rot;
    if (alpha_qep > 0.0) {
        std::vector<double> Wd((size_t)N * K), rhs_rm((size_t)N * K);
        for (size_t i = 0; i < (size_t)N * K; ++i) Wd[i] = (double)W_rot[i];
        // rhs_rm[N, K] = Wd[N, K] * C^T[K, K]  => col-major [K, N] = C * Wd^T
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)N, (int)K, (int)K, 1.0,
                    Wd.data(), (int)K, gm.C.data(), (int)K,
                    0.0, rhs_rm.data(), (int)K);
        __LAPACK_int n = (__LAPACK_int)K, nrhs = (__LAPACK_int)N, info = 0; char uplo = 'L';
        dpotrs_(&uplo, &n, &nrhs, const_cast<double*>(sv.H_qep_chol.data()), &n, rhs_rm.data(), &n, &info);
        if (info == 0) {
            // Stability safeguard: clamp row-wise shift norm ||dW_r||_2 <= 0.25 * ||W_r||_2
            std::atomic<uint32_t> next_r{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < nthreads; ++t) {
                ths.emplace_back([&]() {
                    while (true) {
                        uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                        if (r0 >= N) break;
                        uint32_t r1 = std::min(r0 + 32u, N);
                        for (uint32_t r = r0; r < r1; ++r) {
                            double w2 = 0.0, dw2 = 0.0;
                            for (uint32_t k = 0; k < K; ++k) {
                                double wv = Wd[(size_t)r * K + k];
                                double dv = alpha_qep * rhs_rm[(size_t)r * K + k];
                                w2 += wv * wv;
                                dw2 += dv * dv;
                            }
                            double scale_dw = 1.0;
                            if (dw2 > 0.0625 * w2 && dw2 > 1e-18) { // 0.25^2 = 0.0625
                                scale_dw = std::sqrt((0.0625 * w2) / dw2);
                            }
                            for (uint32_t k = 0; k < K; ++k) {
                                Wstar[(size_t)r * K + k] = (float)(Wd[(size_t)r * K + k] + scale_dw * alpha_qep * rhs_rm[(size_t)r * K + k]);
                            }
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
        }
    }

    // 2. Permute Wstar into ascending diag(H) order & Hessian-diagonal MSE-optimal initial scale search
    std::vector<float> Wp((size_t)N * K);
    std::vector<float> inv_sc(N);
    std::vector<double> h_diag_p(K);
    for (uint32_t j = 0; j < K; ++j) h_diag_p[j] = gm.H[(size_t)sv.perm[j] * K + sv.perm[j]];

    {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(16, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 16u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const float* src = Wstar.data() + (size_t)r * K;
                        float* wp = Wp.data() + (size_t)r * K;
                        double hw2 = 0.0, hsum = 0.0;
                        float amax = 0.0f;
                        for (uint32_t j = 0; j < K; ++j) {
                            float v = src[sv.perm[j]];
                            wp[j] = v;
                            amax = std::max(amax, fabsf(v));
                            hw2 += h_diag_p[j] * (double)v * (double)v;
                            hsum += h_diag_p[j];
                        }
                        double sigma_h = (hsum > 1e-18) ? std::sqrt(hw2 / hsum) : 0.0;
                        float best_sc = (sigma_h > 1e-12) ? (float)(0.335 * sigma_h) : ((amax > 1e-12f) ? (amax / 7.5f) : 0.0f);
                        if (sigma_h > 1e-12) {
                            double best_err = 1e30;
                            // Outlier-invariant 34-point Hessian-weighted RMS grid: s = m * sigma_h, m in [0.22, 0.55]
                            for (int st = 0; st <= 33; ++st) {
                                float m = 0.22f + (0.33f * st) / 33.0f;
                                float sc = (float)(m * sigma_h);
                                float inv = 1.0f / sc;
                                double err = 0.0;
                                for (uint32_t j = 0; j < K; ++j) {
                                    int q = std::clamp((int)std::lrintf(wp[j] * inv), -8, 7);
                                    double d = (double)wp[j] - (double)q * sc;
                                    err += h_diag_p[j] * d * d;
                                }
                                if (err < best_err) { best_err = err; best_sc = sc; }
                            }
                        }
                        dst_sc[r] = best_sc;
                        inv_sc[r] = (best_sc > 1e-12f) ? (1.0f / best_sc) : 0.0f;
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    // 3. Babai Single-Cholesky Back-to-Front Block-128 GPTQ (visits descending diag(H) = actorder!)
    std::vector<float> Acc((size_t)N * K, 0.0f);
    std::vector<float> E((size_t)N * K, 0.0f);
    std::vector<int8_t> Qp((size_t)N * K);
    constexpr uint32_t BS = 128u;

    for (uint32_t b1 = K; b1 > 0; ) {
        uint32_t b0 = (b1 > BS) ? (b1 - BS) : 0u;
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 32u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const float* wrow = Wp.data() + (size_t)r * K;
                        const float* arow = Acc.data() + (size_t)r * K;
                        float* erow = E.data() + (size_t)r * K;
                        int8_t* qrow = Qp.data() + (size_t)r * K;
                        const float sc = dst_sc[r];
                        const float inv = inv_sc[r];
                        for (int j = (int)b1 - 1; j >= (int)b0; --j) {
                            float sum = arow[j];
                            const float* rrow = sv.R_babai.data() + (size_t)j * K;
                            for (uint32_t k = (uint32_t)j + 1u; k < b1; ++k) {
                                sum += erow[k] * rrow[k];
                            }
                            float w_eff = wrow[j] + sum / rrow[j];
                            int q = std::clamp((int)std::lrintf(w_eff * inv), -8, 7);
                            qrow[j] = (int8_t)q;
                            erow[j] = wrow[j] - (float)q * sc;
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();

        if (b0 > 0) {
            // Acc[:, 0:b0] += E[:, b0:b1] * R[0:b0, b0:b1]^T
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)N, (int)b0, (int)(b1 - b0), 1.0f,
                        E.data() + b0, (int)K,
                        sv.R_babai.data() + b0, (int)K,
                        1.0f, Acc.data(), (int)K);
        }
        b1 = b0;
    }

    // Free Babai scratch before CD
    Acc.clear(); Acc.shrink_to_fit();
    E.clear();   E.shrink_to_fit();
    Wp.clear();  Wp.shrink_to_fit();

    // Unpermute Q -> FP32 Q_f [N, K] in original column order
    std::vector<float> Q_f((size_t)N * K);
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
                        const int8_t* qp = Qp.data() + (size_t)r * K;
                        float* qf = Q_f.data() + (size_t)r * K;
                        for (uint32_t j = 0; j < K; ++j) qf[sv.perm[j]] = (float)qp[j];
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    Qp.clear(); Qp.shrink_to_fit();

    // 4. Blocked-BLAS Consistent-QEP Hessian Coordinate Descent + Exact O(K) Scale Re-Solve!
    //    Uses ridge-regularized, norm-clamped Wstar consistently across Babai, rescore_scales, and CD:
    //    B = Wstar @ H_cd (eliminates 50x small-eigenvalue finite-sample amplification!).
    std::vector<float> B((size_t)N * K), U((size_t)N * K);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)N, (int)K, (int)K, 1.0f,
                Wstar.data(), (int)K, sv.H_cd.data(), (int)K,
                0.0f, B.data(), (int)K);

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)N, (int)K, (int)K, 1.0f,
                Q_f.data(), (int)K, sv.H_cd.data(), (int)K,
                0.0f, U.data(), (int)K);

    auto rescore_scales = [&]() {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 32u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const float* br = B.data() + (size_t)r * K;
                        const float* ur = U.data() + (size_t)r * K;
                        const float* qr = Q_f.data() + (size_t)r * K;
                        double num = 0.0, den = 0.0;
                        for (uint32_t j = 0; j < K; ++j) {
                            num += (double)br[j] * qr[j];
                            den += (double)ur[j] * qr[j];
                        }
                        if (den > 1e-12 && num > 0.0) {
                            dst_sc[r] = (float)(num / den);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    };

    rescore_scales();

    constexpr uint32_t B_CD = 512u;
    std::vector<float> dQ((size_t)N * B_CD);
    std::vector<float> Hsub((size_t)B_CD * K);
    std::vector<float> h_loc((size_t)B_CD * B_CD);

    for (int sw = 0; sw < cd_sweeps; ++sw) {
        std::atomic<uint64_t> flips{0};
        for (uint32_t b0 = 0; b0 < K; b0 += B_CD) {
            uint32_t b1 = std::min(b0 + B_CD, K);
            uint32_t nb = b1 - b0;
            uint32_t j_idx[B_CD];
            for (uint32_t k = 0; k < nb; ++k) {
                j_idx[k] = sv.desc_ord[b0 + k];
                std::memcpy(Hsub.data() + (size_t)k * K, sv.H_cd.data() + (size_t)j_idx[k] * K, K * sizeof(float));
            }
            for (uint32_t k1 = 0; k1 < nb; ++k1) {
                const float* hr = sv.H_cd.data() + (size_t)j_idx[k1] * K;
                float* hl = h_loc.data() + (size_t)k1 * nb;
                for (uint32_t k2 = 0; k2 < nb; ++k2) hl[k2] = hr[j_idx[k2]];
            }

            std::atomic<uint32_t> next_r{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < nthreads; ++t) {
                ths.emplace_back([&]() {
                    uint64_t lf = 0;
                    float uloc[B_CD];
                    while (true) {
                        uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                        if (r0 >= N) break;
                        uint32_t r1 = std::min(r0 + 32u, N);
                        for (uint32_t r = r0; r < r1; ++r) {
                            float s = dst_sc[r];
                            float* dqr = dQ.data() + (size_t)r * nb;
                            if (s <= 1e-12f) {
                                std::memset(dqr, 0, nb * sizeof(float));
                                continue;
                            }
                            float* qr = Q_f.data() + (size_t)r * K;
                            const float* br = B.data() + (size_t)r * K;
                            const float* ur = U.data() + (size_t)r * K;
                            for (uint32_t k = 0; k < nb; ++k) uloc[k] = ur[j_idx[k]];
                            for (uint32_t k = 0; k < nb; ++k) {
                                uint32_t j = j_idx[k];
                                const float* hrow = h_loc.data() + (size_t)k * nb;
                                float g = s * uloc[k] - br[j];
                                int q_old = (int)qr[j];
                                int q_new = std::clamp((int)std::lrintf((float)q_old - g / (s * hrow[k])), -8, 7);
                                int dq = q_new - q_old;
                                dqr[k] = (float)dq;
                                if (dq != 0) {
                                    qr[j] = (float)q_new;
                                    ++lf;
                                    float fdq = (float)dq;
                                    for (uint32_t k2 = k + 1u; k2 < nb; ++k2) uloc[k2] += fdq * hrow[k2];
                                }
                            }
                        }
                    }
                    flips.fetch_add(lf, std::memory_order_relaxed);
                });
            }
            for (auto& th : ths) th.join();

            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)N, (int)K, (int)nb, 1.0f,
                        dQ.data(), (int)nb, Hsub.data(), (int)K,
                        1.0f, U.data(), (int)K);
        }
        if (sw == 3 && cd_sweeps > 4) {
            // Recompute exact U = Q_f @ H_cd halfway through deep CD to prevent FP32 accumulation drift
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)N, (int)K, (int)K, 1.0f,
                        Q_f.data(), (int)K, sv.H_cd.data(), (int)K,
                        0.0f, U.data(), (int)K);
        }
        rescore_scales();
        if ((double)flips.load() < 0.0001 * (double)N * K) break;
    }

    // Wave 22 (v4.2): Exact Variance-Preserving (RMS-Unbiased) Final Scale Projection!
    // Eliminates coherent OLS attenuation (cos theta < 1) & QEP Wiener shrinkage across 52 layers:
    //   s_rms[r] = sqrt(<W_rot_r, W_rot_r>_{H_cd} / <Q_r, Q_r>_{H_cd})
    {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)N, (int)K, (int)K, 1.0f,
                    Q_f.data(), (int)K, sv.H_cd.data(), (int)K,
                    0.0f, U.data(), (int)K);
        // Reuse B for W_rot @ H_cd (clean target weight without QEP amplitude shrinkage!)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)N, (int)K, (int)K, 1.0f,
                    W_rot.data(), (int)K, sv.H_cd.data(), (int)K,
                    0.0f, B.data(), (int)K);
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 32u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const float* wr = W_rot.data() + (size_t)r * K;
                        const float* br = B.data() + (size_t)r * K;
                        const float* qr = Q_f.data() + (size_t)r * K;
                        const float* ur = U.data() + (size_t)r * K;
                        double ew = 0.0, eq = 0.0;
                        for (uint32_t j = 0; j < K; ++j) {
                            ew += (double)wr[j] * br[j];
                            eq += (double)qr[j] * ur[j];
                        }
                        if (ew > 1e-12 && eq > 1e-12 && dst_sc[r] > 1e-12f) {
                            double s_rms = std::sqrt(ew / eq);
                            double ratio = std::clamp(s_rms / (double)dst_sc[r], 0.985, 1.035);
                            dst_sc[r] = (float)((double)dst_sc[r] * ratio);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    // Compute exact relative Hessian MSE for telemetry & pack INT4
    double num_err = 0.0, den_sig = 0.0;
    {
        // Compute WH = W_rot @ H_cd? Even simpler: use diag(H) proxy or exact (s*Q - W)*H*(s*Q - W)^T via U & B!
        // Note: ||s Q Xq - W X_a||^2 = s^2 <Q, U> - 2 s <Q, B> + const; report diag-H relative MSE vs Wstar:
        std::atomic<uint32_t> next_r{0};
        std::atomic<double> ae{0.0}, as{0.0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                double le = 0.0, ls = 0.0;
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= N) break;
                    uint32_t r1 = std::min(r0 + 32u, N);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const float* qr = Q_f.data() + (size_t)r * K;
                        const float* wr = Wstar.data() + (size_t)r * K;
                        const float sc = dst_sc[r];
                        uint8_t* out = dst_qs + (size_t)r * (K / 2);
                        for (uint32_t i = 0; i < K / 2; ++i) {
                            int q0 = (int)qr[2 * i];
                            int q1 = (int)qr[2 * i + 1];
                            out[i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                            double d0 = (double)wr[2 * i]     - (double)q0 * sc;
                            double d1 = (double)wr[2 * i + 1] - (double)q1 * sc;
                            double h0 = gm.H[(size_t)(2 * i) * K + (2 * i)];
                            double h1 = gm.H[(size_t)(2 * i + 1) * K + (2 * i + 1)];
                            le += h0 * d0 * d0 + h1 * d1 * d1;
                            ls += h0 * (double)wr[2 * i] * wr[2 * i] + h1 * (double)wr[2 * i + 1] * wr[2 * i + 1];
                        }
                    }
                }
                double p = ae.load(); while (!ae.compare_exchange_weak(p, p + le)) {}
                p = as.load(); while (!as.compare_exchange_weak(p, p + ls)) {}
            });
        }
        for (auto& th : ths) th.join();
        num_err = ae.load(); den_sig = as.load();
    }
    return num_err / std::max(den_sig, 1e-12);
}

static void quantize_i8_h512(const uint16_t* src, uint32_t N, uint32_t K,
                             int8_t* dst_qs, float* dst_sc, int nthreads,
                             const std::vector<float>* col_scale = nullptr,
                             const std::vector<uint32_t>* col_inv_perm = nullptr)
{
    std::atomic<uint32_t> next_row{0};
    auto worker = [&]() {
        std::vector<float> rot(K);
        while (true) {
            uint32_t r0 = next_row.fetch_add(16, std::memory_order_relaxed);
            if (r0 >= N) break;
            uint32_t r1 = std::min(r0 + 16u, N);
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src + (size_t)r * K;
                if (col_inv_perm && col_scale) {
                    for (uint32_t i = 0; i < K; ++i) {
                        uint32_t old_j = (*col_inv_perm)[i];
                        rot[i] = bf16_to_f32(row[old_j]) * (*col_scale)[old_j];
                    }
                } else if (col_inv_perm) {
                    for (uint32_t i = 0; i < K; ++i) rot[i] = bf16_to_f32(row[(*col_inv_perm)[i]]);
                } else if (col_scale) {
                    for (uint32_t i = 0; i < K; ++i) rot[i] = bf16_to_f32(row[i]) * (*col_scale)[i];
                } else {
                    for (uint32_t i = 0; i < K; ++i) rot[i] = bf16_to_f32(row[i]);
                }
                rht512_row(rot.data(), K);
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
                rht512_row(rot.data(), K);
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

static std::vector<float> load_and_rotate_bf16(const uint16_t* src, uint32_t N, uint32_t K,
                                               const std::vector<float>* col_scale,
                                               const std::vector<uint32_t>* col_inv_perm,
                                               int nthreads)
{
    std::vector<float> W((size_t)N * K);
    std::atomic<uint32_t> next_r{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; ++t) {
        ths.emplace_back([&]() {
            while (true) {
                uint32_t r0 = next_r.fetch_add(16, std::memory_order_relaxed);
                if (r0 >= N) break;
                uint32_t r1 = std::min(r0 + 16u, N);
                for (uint32_t r = r0; r < r1; ++r) {
                    const uint16_t* srow = src + (size_t)r * K;
                    float* wrow = W.data() + (size_t)r * K;
                    if (col_inv_perm && col_scale) {
                        for (uint32_t j = 0; j < K; ++j) {
                            uint32_t old_j = (*col_inv_perm)[j];
                            wrow[j] = bf16_to_f32(srow[old_j]) * (*col_scale)[old_j];
                        }
                    } else if (col_scale) {
                        for (uint32_t j = 0; j < K; ++j) wrow[j] = bf16_to_f32(srow[j]) * (*col_scale)[j];
                    } else {
                        for (uint32_t j = 0; j < K; ++j) wrow[j] = bf16_to_f32(srow[j]);
                    }
                    rht512_row(wrow, K);
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    return W;
}

// Zero-Overhead Gemma (1+w) Exact BF16 SmoothQuant Norm Folding for paired projections (Gate+Up or Q+AttnGate):
//   w_new_bf = bf16((1 + w_old) / s - 1)
//   s_eff    = (1 + w_old) / (1 + float(w_new_bf))   <-- 100% BIT-EXACT (ZERO BF16 folding drift!)
// Evaluates actual W4A8 + RHT-512 output MSE on 192 non-sink tokens x 256 rows per projection!
static float g_norm_cap = 1.0f;
static bool g_norm_attn = true, g_norm_ffn = true;
static std::vector<float> find_gemma_norm_smooth_scales(
    const uint16_t* w_ln_bf16,
    const uint16_t* W1_bf16, uint32_t N1,
    const uint16_t* W2_bf16, uint32_t N2,
    const std::vector<uint16_t>& X_q,
    const std::vector<float>& w_tok,
    uint32_t M, uint32_t K,
    std::vector<uint16_t>& best_ln_out,
    float& best_alpha_out,
    bool w1_is_w8 = false, bool w2_is_w8 = false)
{
    std::vector<double> s2(K, 0.0), s4(K, 0.0), w2(K, 0.0);
    for (uint32_t r = 0; r < M; ++r) {
        float wt = w_tok[r];
        if (wt <= 0.0f) continue;
        const uint16_t* row = X_q.data() + (size_t)r * K;
        for (uint32_t k = 0; k < K; ++k) {
            double v = bf16_to_f32(row[k]);
            double v2 = v * v;
            s2[k] += (double)wt * v2;
            s4[k] += (double)wt * v2 * v2;
        }
    }
    for (uint32_t r = 0; r < N1; ++r) {
        const uint16_t* row = W1_bf16 + (size_t)r * K;
        for (uint32_t k = 0; k < K; ++k) { double v = bf16_to_f32(row[k]); w2[k] += v * v; }
    }
    for (uint32_t r = 0; r < N2; ++r) {
        const uint16_t* row = W2_bf16 + (size_t)r * K;
        for (uint32_t k = 0; k < K; ++k) { double v = bf16_to_f32(row[k]); w2[k] += v * v; }
    }
    std::vector<float> a2(K), a4(K), rw(K);
    for (uint32_t k = 0; k < K; ++k) {
        a2[k] = (float)std::sqrt(std::max(s2[k], 1e-12));
        a4[k] = (float)std::pow(std::max(s4[k], 1e-24), 0.25);
        rw[k] = (float)std::sqrt(std::max(w2[k] / (double)(N1 + N2), 1e-12));
    }

    constexpr uint32_t M_SUB = 192u, N_SUB = 256u;
    std::vector<uint32_t> sub_rows;
    sub_rows.reserve(M_SUB);
    for (uint32_t i = 0; i < M_SUB; ++i) {
        uint32_t r = (uint32_t)((uint64_t)i * M / M_SUB);
        if (w_tok[r] <= 0.0f && r + 1 < M) ++r;
        sub_rows.push_back(r);
    }
    std::vector<float> Xsub((size_t)M_SUB * K), Wsub((size_t)(2 * N_SUB) * K), Yref((size_t)M_SUB * (2 * N_SUB));
    for (uint32_t i = 0; i < M_SUB; ++i) {
        const uint16_t* src = X_q.data() + (size_t)sub_rows[i] * K;
        for (uint32_t k = 0; k < K; ++k) Xsub[(size_t)i * K + k] = bf16_to_f32(src[k]);
    }
    for (uint32_t r = 0; r < N_SUB; ++r) {
        uint32_t r1 = (uint32_t)((uint64_t)r * N1 / N_SUB);
        uint32_t r2 = (uint32_t)((uint64_t)r * N2 / N_SUB);
        const uint16_t* s1 = W1_bf16 + (size_t)r1 * K;
        const uint16_t* s2p = W2_bf16 + (size_t)r2 * K;
        for (uint32_t k = 0; k < K; ++k) {
            Wsub[(size_t)r * K + k] = bf16_to_f32(s1[k]);
            Wsub[(size_t)(N_SUB + r) * K + k] = bf16_to_f32(s2p[k]);
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M_SUB, (int)(2 * N_SUB), (int)K,
                1.0f, Xsub.data(), (int)K, Wsub.data(), (int)K, 0.0f, Yref.data(), (int)(2 * N_SUB));

    struct Cand { float alpha; int p; };
    Cand cands[] = {{0.0f, 2}, {0.05f, 2}, {0.10f, 2}, {0.15f, 2}, {0.20f, 2}, {0.25f, 2}, {0.35f, 2}};
    double best_mse = 1e30;
    std::vector<float> best_s(K, 1.0f);
    best_ln_out.assign(w_ln_bf16, w_ln_bf16 + K);
    best_alpha_out = 0.0f;

    std::vector<float> Xq_t((size_t)M_SUB * K), Wq_t((size_t)(2 * N_SUB) * K), Yq((size_t)M_SUB * (2 * N_SUB));
    for (auto cd : cands) {
        if (cd.alpha > g_norm_cap + 1e-6f) continue;
        std::vector<float> s_eff(K, 1.0f);
        std::vector<uint16_t> ln_cand(w_ln_bf16, w_ln_bf16 + K);
        if (cd.alpha > 0.0f) {
            const auto& av = (cd.p == 4) ? a4 : a2;
            std::vector<double> s_raw(K, 1.0);
            double log_sum = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                double val = std::pow((double)av[k], (double)cd.alpha) / (std::pow((double)rw[k], (double)(1.0f - cd.alpha)) + 1e-8);
                val = std::clamp(val, 1e-4, 1e4);
                s_raw[k] = val;
                log_sum += std::log(val);
            }
            double inv_gm = std::exp(-log_sum / K);
            for (uint32_t k = 0; k < K; ++k) {
                float sk = (float)std::clamp(s_raw[k] * inv_gm, 0.50, 2.0);
                float g_old = 1.0f + bf16_to_f32(w_ln_bf16[k]);
                if (fabsf(g_old) < 1e-3f) {
                    s_eff[k] = 1.0f;
                    ln_cand[k] = w_ln_bf16[k];
                } else {
                    uint16_t wn = f32_to_bf16((g_old / sk) - 1.0f);
                    float g_new = 1.0f + bf16_to_f32(wn);
                    if (fabsf(g_new) < 1e-3f) {
                        s_eff[k] = 1.0f;
                        ln_cand[k] = w_ln_bf16[k];
                    } else {
                        ln_cand[k] = wn;
                        s_eff[k] = g_old / g_new;
                    }
                }
            }
        }
        for (uint32_t i = 0; i < M_SUB; ++i) {
            float* dst = Xq_t.data() + (size_t)i * K;
            const float* src = Xsub.data() + (size_t)i * K;
            for (uint32_t k = 0; k < K; ++k) dst[k] = src[k] / s_eff[k];
            rht512_row(dst, K);
            fake_quant_i8_row(dst, K);
        }
        for (uint32_t r = 0; r < 2 * N_SUB; ++r) {
            bool is_w8_row = (r < N_SUB) ? w1_is_w8 : w2_is_w8;
            float* dst = Wq_t.data() + (size_t)r * K;
            const float* src = Wsub.data() + (size_t)r * K;
            for (uint32_t k = 0; k < K; ++k) dst[k] = src[k] * s_eff[k];
            rht512_row(dst, K);
            if (is_w8_row) {
                float am = 0.0f; for (uint32_t k = 0; k < K; ++k) am = std::max(am, fabsf(dst[k]));
                float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                for (uint32_t k = 0; k < K; ++k) dst[k] = (float)std::clamp((int)std::lrintf(dst[k] * inv), -127, 127) * sc;
            } else {
                double s2r = 0.0; for (uint32_t k = 0; k < K; ++k) s2r += (double)dst[k] * dst[k];
                float rms = (float)std::sqrt(s2r / K);
                float sc = (rms > 1e-12f) ? (0.335f * rms) : 0.0f;
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                for (uint32_t k = 0; k < K; ++k) dst[k] = (float)std::clamp((int)std::lrintf(dst[k] * inv), -8, 7) * sc;
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M_SUB, (int)(2 * N_SUB), (int)K,
                    1.0f, Xq_t.data(), (int)K, Wq_t.data(), (int)K, 0.0f, Yq.data(), (int)(2 * N_SUB));
        double mse = 0.0;
        for (uint32_t i = 0; i < M_SUB; ++i) {
            double wt = (double)std::max(w_tok[sub_rows[i]], 0.0f);
            for (uint32_t j = 0; j < 2 * N_SUB; ++j) {
                double diff = (double)Yref[(size_t)i * (2 * N_SUB) + j] - Yq[(size_t)i * (2 * N_SUB) + j];
                mse += wt * diff * diff;
            }
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_s = std::move(s_eff);
            best_ln_out = std::move(ln_cand);
            best_alpha_out = cd.alpha;
        }
    }
    return best_s;
}

// Fast grid search for SwiGLU down_proj diagonal scaling d_i = clip(a_i^(p)^alpha / rms_w^0.5, 0.1, 10.0)
// Evaluates actual RTN W4A8 + RHT-512 output MSE on 192 non-sink rows!
static std::vector<float> find_swiglu_down_scales(const uint16_t* W_down_bf16,
                                                  const std::vector<uint16_t>& X_down_q,
                                                  const std::vector<float>& w_tok,
                                                  uint32_t M, uint32_t N, uint32_t K,
                                                  int nthreads, float& best_alpha_out, int& best_p_out,
                                                  bool down_is_w8 = false)
{
    // 1. Compute sink-weighted a_i^(2) and a_i^(4) for X_down_q and RMS(W_down[:, i])
    std::vector<double> s2(K, 0.0), s4(K, 0.0), w2(K, 0.0);
    for (uint32_t r = 0; r < M; ++r) {
        float wt = w_tok[r];
        if (wt <= 0.0f) continue;
        const uint16_t* row = X_down_q.data() + (size_t)r * K;
        for (uint32_t k = 0; k < K; ++k) {
            double v = bf16_to_f32(row[k]);
            double v2 = v * v;
            s2[k] += (double)wt * v2;
            s4[k] += (double)wt * v2 * v2;
        }
    }
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* row = W_down_bf16 + (size_t)r * K;
        for (uint32_t k = 0; k < K; ++k) {
            double v = bf16_to_f32(row[k]);
            w2[k] += v * v;
        }
    }
    std::vector<float> a2(K), a4(K), rw(K);
    for (uint32_t k = 0; k < K; ++k) {
        a2[k] = (float)std::sqrt(std::max(s2[k], 1e-12));
        a4[k] = (float)std::pow(std::max(s4[k], 1e-24), 0.25);
        rw[k] = (float)std::sqrt(std::max(w2[k] / N, 1e-12));
    }

    // Pick 192 evenly spaced non-sink tokens & 256 evenly spaced output rows for ultra-fast exact W4A8 MSE eval
    constexpr uint32_t M_SUB = 192u, N_SUB = 256u;
    std::vector<uint32_t> sub_rows;
    sub_rows.reserve(M_SUB);
    for (uint32_t i = 0; i < M_SUB; ++i) {
        uint32_t r = (uint32_t)((uint64_t)i * M / M_SUB);
        if (w_tok[r] <= 0.0f && r + 1 < M) ++r;
        sub_rows.push_back(r);
    }
    std::vector<float> Xsub((size_t)M_SUB * K), Wsub((size_t)N_SUB * K), Yref((size_t)M_SUB * N_SUB);
    for (uint32_t i = 0; i < M_SUB; ++i) {
        const uint16_t* src = X_down_q.data() + (size_t)sub_rows[i] * K;
        for (uint32_t k = 0; k < K; ++k) Xsub[(size_t)i * K + k] = bf16_to_f32(src[k]);
    }
    for (uint32_t r = 0; r < N_SUB; ++r) {
        uint32_t gr = (uint32_t)((uint64_t)r * N / N_SUB);
        const uint16_t* src = W_down_bf16 + (size_t)gr * K;
        for (uint32_t k = 0; k < K; ++k) Wsub[(size_t)r * K + k] = bf16_to_f32(src[k]);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M_SUB, (int)N_SUB, (int)K,
                1.0f, Xsub.data(), (int)K, Wsub.data(), (int)K, 0.0f, Yref.data(), (int)N_SUB);

    struct Cand { float alpha; int p; };
    Cand cands[] = {{0.0f, 2}, {0.35f, 2}, {0.50f, 2}, {0.65f, 2}, {0.80f, 2}, {0.95f, 2}, {0.65f, 4}, {0.80f, 4}};
    double best_mse = 1e30;
    std::vector<float> best_d(K, 1.0f);
    best_alpha_out = 0.0f; best_p_out = 2;

    std::vector<float> Xq_t((size_t)M_SUB * K), Wq_t((size_t)N_SUB * K), Yq((size_t)M_SUB * N_SUB);
    for (auto cd : cands) {
        std::vector<float> d(K, 1.0f);
        if (cd.alpha > 0.0f) {
            const auto& av = (cd.p == 4) ? a4 : a2;
            std::vector<double> d_raw(K, 1.0);
            double log_sum = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                double val = std::pow((double)av[k], (double)cd.alpha) / (std::pow((double)rw[k], (double)(1.0f - cd.alpha)) + 1e-8);
                val = std::clamp(val, 1e-4, 1e4);
                d_raw[k] = val;
                log_sum += std::log(val);
            }
            double inv_gm = std::exp(-log_sum / K);
            for (uint32_t k = 0; k < K; ++k) d[k] = (float)std::clamp(d_raw[k] * inv_gm, 0.1, 10.0);
        }
        // Fake-quant W4A8 or W8A8 + RHT-512 on subset
        for (uint32_t i = 0; i < M_SUB; ++i) {
            float* dst = Xq_t.data() + (size_t)i * K;
            const float* src = Xsub.data() + (size_t)i * K;
            for (uint32_t k = 0; k < K; ++k) dst[k] = src[k] / d[k];
            rht512_row(dst, K);
            fake_quant_i8_row(dst, K);
        }
        for (uint32_t r = 0; r < N_SUB; ++r) {
            float* dst = Wq_t.data() + (size_t)r * K;
            const float* src = Wsub.data() + (size_t)r * K;
            for (uint32_t k = 0; k < K; ++k) dst[k] = src[k] * d[k];
            rht512_row(dst, K);
            if (down_is_w8) {
                float am = 0.0f; for (uint32_t k = 0; k < K; ++k) am = std::max(am, fabsf(dst[k]));
                float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                for (uint32_t k = 0; k < K; ++k) dst[k] = (float)std::clamp((int)std::lrintf(dst[k] * inv), -127, 127) * sc;
            } else {
                double s2r = 0.0; for (uint32_t k = 0; k < K; ++k) s2r += (double)dst[k] * dst[k];
                float rms = (float)std::sqrt(s2r / K);
                float sc = (rms > 1e-12f) ? (0.335f * rms) : 0.0f;
                float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                for (uint32_t k = 0; k < K; ++k) dst[k] = (float)std::clamp((int)std::lrintf(dst[k] * inv), -8, 7) * sc;
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M_SUB, (int)N_SUB, (int)K,
                    1.0f, Xq_t.data(), (int)K, Wq_t.data(), (int)K, 0.0f, Yq.data(), (int)N_SUB);
        double mse = 0.0;
        for (uint32_t i = 0; i < M_SUB; ++i) {
            double wt = (double)std::max(w_tok[sub_rows[i]], 0.0f);
            for (uint32_t j = 0; j < N_SUB; ++j) {
                double diff = (double)Yref[(size_t)i * N_SUB + j] - Yq[(size_t)i * N_SUB + j];
                mse += wt * diff * diff;
            }
        }
        if (mse < best_mse) {
            best_mse = mse;
            best_d = std::move(d);
            best_alpha_out = cd.alpha;
            best_p_out = cd.p;
        }
    }
    return best_d;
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
        fprintf(stderr, "Usage: %s <bf16_dir> <shaders_dir> <cal_ids.txt> <out.bin> [--alpha-qep 0.5] [--cd 2] [--no-swiglu-opt] [--w8-mask mask.txt]\n", argv[0]);
        return 1;
    }
    std::string src_dir = argv[1];
    std::string shd_dir = argv[2];
    std::string cal_path = argv[3];
    std::string out_path = argv[4];
    double alpha_qep_attn = 0.50;
    double alpha_qep_down = 0.35;
    int cd_sweeps = 8;
    bool use_swiglu_opt = true;
    bool use_norm_opt = true;
    bool w8_normopt = false;
    std::unordered_set<std::string> w8_mask;
    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--alpha-qep" && i + 1 < argc) {
            alpha_qep_attn = std::stod(argv[++i]);
            alpha_qep_down = std::min(alpha_qep_attn, 0.35);
        } else if (a == "--cd" && i + 1 < argc) {
            cd_sweeps = std::stoi(argv[++i]);
        } else if (a == "--no-swiglu-opt") {
            use_swiglu_opt = false;
        } else if (a == "--w8-normopt") {
            w8_normopt = true;
        } else if (a == "--norm-cap" && i + 1 < argc) {
            g_norm_cap = std::stof(argv[++i]);
        } else if (a == "--norm-attn-only") {
            g_norm_ffn = false;
        } else if (a == "--norm-ffn-only") {
            g_norm_attn = false;
        } else if (a == "--no-norm-opt") {
            use_norm_opt = false;
        } else if (a == "--w8-mask" && i + 1 < argc) {
            std::ifstream mf(argv[++i]);
            if (!mf) { fprintf(stderr, "Cannot open w8 mask %s\n", argv[i]); return 1; }
            std::string line;
            while (std::getline(mf, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                if (!line.empty() && line[0] != '#') w8_mask.insert(line);
            }
        }
    }
    auto is_w8 = [&](const std::string& nm) { return w8_mask.count(nm) > 0; };
    int nthreads = (int)std::min<unsigned>(32, std::max<unsigned>(4, std::thread::hardware_concurrency()));

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<uint32_t>> cal_seqs;
    std::vector<uint32_t> seq_lens;
    {
        std::ifstream f(cal_path);
        if (!f) { fprintf(stderr, "Cannot open %s\n", cal_path.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<uint32_t> sq;
            std::stringstream ss(line);
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) sq.push_back((uint32_t)std::stoul(tok));
            if (!sq.empty()) {
                seq_lens.push_back((uint32_t)sq.size());
                cal_seqs.push_back(std::move(sq));
            }
        }
    }
    size_t tot_cal = 0;
    for (auto& s : cal_seqs) tot_cal += s.size();
    printf("[gptq v4] Loaded %zu seqs (%zu tokens) | QEP(attn/gu=%.2f, down=%.2f) | CD=%d | NormOpt=%d | SwiGLU-Opt=%d | W8-Mask=%zu | threads=%d\n",
           cal_seqs.size(), tot_cal, alpha_qep_attn, alpha_qep_down, cd_sweeps, (int)use_norm_opt, (int)use_swiglu_opt, w8_mask.size(), nthreads);

    mg::SafetensorsStore store;
    store.load_dir(src_dir);

    mg::GlimmerEngine eng;
    if (!eng.init(src_dir, shd_dir, 2048)) return 1;

    std::unordered_map<std::string, QuantResult> results;
    std::unordered_map<std::string, std::vector<uint16_t>> bf16_overrides;

    auto make_slice = [&](const std::string& name) -> mg::GlimmerEngine::QuantTensorSlice {
        const auto& qr = results.at(name);
        return {(uint32_t)qr.dtype, qr.rows, qr.cols, qr.data.data(), qr.scales.data()};
    };

    auto quant_w8 = [&](const std::string& name, const std::vector<float>* col_scale = nullptr,
                        const std::vector<uint32_t>* col_inv_perm = nullptr) {
        const auto& ti = store.get(name);
        uint32_t N = (uint32_t)ti.shape[0], K = (uint32_t)ti.shape[1];
        QuantResult qr{};
        qr.dtype = mg::MGQ_I8_H512; qr.rows = N; qr.cols = K;
        qr.data.resize((size_t)N * K); qr.scales.resize(N);
        quantize_i8_h512((const uint16_t*)ti.ptr, N, K, (int8_t*)qr.data.data(), qr.scales.data(), nthreads, col_scale, col_inv_perm);
        results[name] = std::move(qr);
    };

    auto quant_w4_solver = [&](const std::string& name, const std::vector<float>& W_rot, uint32_t N, uint32_t K,
                               const GramMoments& gm, const SharedHessianSolver& sv, double alpha_qep) -> double {
        QuantResult qr{};
        qr.dtype = mg::MGQ_I4_H512; qr.rows = N; qr.cols = K;
        qr.data.resize((size_t)N * (K / 2)); qr.scales.resize(N);
        double rel = quantize_i4_h512_qep_babai_cd(W_rot, N, K, gm, sv, alpha_qep, cd_sweeps,
                                                   qr.data.data(), qr.scales.data(), nthreads);
        results[name] = std::move(qr);
        return rel;
    };

    double lq_last = 0, lg_last = 0, lo_last = 0, lmg_last = 0, lmu_last = 0;
    float a_ln_attn = 0.0f, a_ln_ffn = 0.0f;
    std::chrono::steady_clock::time_point tl0;

    auto scale_activations_inplace = [&](std::vector<uint16_t>& x_bf_work, std::vector<uint16_t>& x_q,
                                         const std::vector<float>& s_eff, uint32_t M, uint32_t K) {
        std::atomic<uint32_t> next_r{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; ++t) {
            ths.emplace_back([&]() {
                while (true) {
                    uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                    if (r0 >= M) break;
                    uint32_t r1 = std::min(r0 + 32u, M);
                    for (uint32_t r = r0; r < r1; ++r) {
                        uint16_t* rb = x_bf_work.data() + (size_t)r * K;
                        uint16_t* rq = x_q.data()       + (size_t)r * K;
                        for (uint32_t j = 0; j < K; ++j) {
                            float inv_s = 1.0f / s_eff[j];
                            rb[j] = f32_to_bf16(bf16_to_f32(rb[j]) * inv_s);
                            rq[j] = f32_to_bf16(bf16_to_f32(rq[j]) * inv_s);
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    };

    mg::GlimmerEngine::DualLayerCalibCallbacks hooks;

    hooks.on_attn_qkv = [&](uint32_t l, const std::vector<uint16_t>& x_bf, std::vector<uint16_t>& x_q,
                            uint32_t M,
                            mg::GlimmerEngine::QuantTensorSlice& q_out,
                            mg::GlimmerEngine::QuantTensorSlice& g_out,
                            mg::GlimmerEngine::QuantTensorSlice& k_out,
                            mg::GlimmerEngine::QuantTensorSlice& v_out) {
        tl0 = std::chrono::steady_clock::now();
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        std::string nq = p + "self_attn.q_proj.weight";
        std::string ng = p + "self_attn.gate_proj.weight";
        bool q_w8 = is_w8(nq), g_w8 = is_w8(ng);
        a_ln_attn = 0.0f;
        std::vector<float> s_attn;
        const std::vector<float>* sp = nullptr;
        if (q_w8 && g_w8 && !w8_normopt) {
            quant_w8(nq); quant_w8(ng);
            lq_last = 0.0; lg_last = 0.0;
        } else {
            std::vector<uint16_t> x_bf_work = x_bf;
            if (use_norm_opt && g_norm_attn) {
                auto wt_raw = compute_sink_weights(x_q, M, MG_HIDDEN, seq_lens, 0.05f, nthreads);
                std::string nln = p + "input_layernorm.weight";
                const auto& tln = store.get(nln);
                const auto& tq = store.get(nq);
                const auto& tg = store.get(ng);
                std::vector<uint16_t> ln_new;
                s_attn = find_gemma_norm_smooth_scales((const uint16_t*)tln.ptr,
                                                       (const uint16_t*)tq.ptr, MG_Q_DIM,
                                                       (const uint16_t*)tg.ptr, MG_Q_DIM,
                                                       x_q, wt_raw, M, MG_HIDDEN, ln_new, a_ln_attn, q_w8, g_w8);
                if (a_ln_attn > 0.0f) {
                    bf16_overrides[nln] = std::move(ln_new);
                    scale_activations_inplace(x_bf_work, x_q, s_attn, M, MG_HIDDEN);
                    sp = &s_attn;
                }
            }
            if (q_w8 && g_w8) {
                quant_w8(nq, sp); quant_w8(ng, sp);
                lq_last = 0.0; lg_last = 0.0;
            } else {
            auto wt = compute_sink_weights(x_q, M, MG_HIDDEN, seq_lens, 0.05f, nthreads);
            auto gm = compute_streaming_grams(x_bf_work, x_q, wt, M, MG_HIDDEN, nthreads);
            auto sv = prepare_solver(gm, MG_HIDDEN, 0.01, 0.03);
            if (q_w8) { quant_w8(nq, sp); lq_last = 0.0; }
            else {
                const auto& tq = store.get(nq);
                auto Wq = load_and_rotate_bf16((const uint16_t*)tq.ptr, MG_Q_DIM, MG_HIDDEN, sp, nullptr, nthreads);
                lq_last = quant_w4_solver(nq, Wq, MG_Q_DIM, MG_HIDDEN, gm, sv, alpha_qep_attn);
            }
            if (g_w8) { quant_w8(ng, sp); lg_last = 0.0; }
            else {
                const auto& tg = store.get(ng);
                auto Wg = load_and_rotate_bf16((const uint16_t*)tg.ptr, MG_Q_DIM, MG_HIDDEN, sp, nullptr, nthreads);
                lg_last = quant_w4_solver(ng, Wg, MG_Q_DIM, MG_HIDDEN, gm, sv, alpha_qep_attn);
            }
            }
        }
        quant_w8(p + "self_attn.k_proj.weight", sp);
        quant_w8(p + "self_attn.v_proj.weight", sp);

        q_out = make_slice(nq);
        g_out = make_slice(ng);
        k_out = make_slice(p + "self_attn.k_proj.weight");
        v_out = make_slice(p + "self_attn.v_proj.weight");
    };

    hooks.on_attn_o = [&](uint32_t l, const std::vector<uint16_t>& x_bf, const std::vector<uint16_t>& x_q,
                          uint32_t M, mg::GlimmerEngine::QuantTensorSlice& o_out) {
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        std::string no = p + "self_attn.o_proj.weight";
        if (is_w8(no)) {
            quant_w8(no);
            lo_last = 0.0;
        } else {
            auto wt = compute_sink_weights(x_q, M, MG_Q_DIM, seq_lens, 0.05f, nthreads);
            auto gm = compute_streaming_grams(x_bf, x_q, wt, M, MG_Q_DIM, nthreads);
            auto sv = prepare_solver(gm, MG_Q_DIM, 0.01, 0.03);
            const auto& to = store.get(no);
            auto Wo = load_and_rotate_bf16((const uint16_t*)to.ptr, MG_HIDDEN, MG_Q_DIM, nullptr, nullptr, nthreads);
            lo_last = quant_w4_solver(no, Wo, MG_HIDDEN, MG_Q_DIM, gm, sv, alpha_qep_attn);
        }
        o_out = make_slice(no);
    };

    hooks.on_mlp_gu = [&](uint32_t l, const std::vector<uint16_t>& x_bf, std::vector<uint16_t>& x_q,
                          uint32_t M,
                          mg::GlimmerEngine::QuantTensorSlice& mg_out,
                          mg::GlimmerEngine::QuantTensorSlice& mu_out) {
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        std::string nmg = p + "mlp.gate_proj.weight";
        std::string nmu = p + "mlp.up_proj.weight";
        bool mg_w8 = is_w8(nmg), mu_w8 = is_w8(nmu);
        a_ln_ffn = 0.0f;
        std::vector<float> s_ffn;
        const std::vector<float>* sp = nullptr;
        if (mg_w8 && mu_w8 && !w8_normopt) {
            quant_w8(nmg); quant_w8(nmu);
            lmg_last = 0.0; lmu_last = 0.0;
        } else {
            std::vector<uint16_t> x_bf_work = x_bf;
            if (use_norm_opt && g_norm_ffn) {
                auto wt_raw = compute_sink_weights(x_q, M, MG_HIDDEN, seq_lens, 0.0f, nthreads);
                std::string nln = p + "pre_feedforward_layernorm.weight";
                const auto& tln = store.get(nln);
                const auto& tmg = store.get(nmg);
                const auto& tmu = store.get(nmu);
                std::vector<uint16_t> ln_new;
                s_ffn = find_gemma_norm_smooth_scales((const uint16_t*)tln.ptr,
                                                      (const uint16_t*)tmg.ptr, MG_INTERMEDIATE,
                                                      (const uint16_t*)tmu.ptr, MG_INTERMEDIATE,
                                                      x_q, wt_raw, M, MG_HIDDEN, ln_new, a_ln_ffn, mg_w8, mu_w8);
                if (a_ln_ffn > 0.0f) {
                    bf16_overrides[nln] = std::move(ln_new);
                    scale_activations_inplace(x_bf_work, x_q, s_ffn, M, MG_HIDDEN);
                    sp = &s_ffn;
                }
            }
            if (mg_w8 && mu_w8) {
                quant_w8(nmg, sp); quant_w8(nmu, sp);
                lmg_last = 0.0; lmu_last = 0.0;
            } else {
            auto wt = compute_sink_weights(x_q, M, MG_HIDDEN, seq_lens, 0.0f, nthreads);
            auto gm = compute_streaming_grams(x_bf_work, x_q, wt, M, MG_HIDDEN, nthreads);
            auto sv = prepare_solver(gm, MG_HIDDEN, 0.01, 0.03);
            if (mg_w8) { quant_w8(nmg, sp); lmg_last = 0.0; }
            else {
                const auto& tmg = store.get(nmg);
                auto Wmg = load_and_rotate_bf16((const uint16_t*)tmg.ptr, MG_INTERMEDIATE, MG_HIDDEN, sp, nullptr, nthreads);
                lmg_last = quant_w4_solver(nmg, Wmg, MG_INTERMEDIATE, MG_HIDDEN, gm, sv, alpha_qep_attn);
            }
            if (mu_w8) { quant_w8(nmu, sp); lmu_last = 0.0; }
            else {
                const auto& tmu = store.get(nmu);
                auto Wmu = load_and_rotate_bf16((const uint16_t*)tmu.ptr, MG_INTERMEDIATE, MG_HIDDEN, sp, nullptr, nthreads);
                lmu_last = quant_w4_solver(nmu, Wmu, MG_INTERMEDIATE, MG_HIDDEN, gm, sv, alpha_qep_attn);
            }
            }
        }
        mg_out = make_slice(nmg);
        mu_out = make_slice(nmu);
    };

    hooks.on_mlp_down = [&](uint32_t l, const std::vector<uint16_t>& x_bf_in, std::vector<uint16_t>& x_q,
                            uint32_t M, mg::GlimmerEngine::QuantTensorSlice& md_out) {
        std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        std::string nmd = p + "mlp.down_proj.weight";
        const bool md_w8 = is_w8(nmd);
        if (md_w8) {
            // Pure W8 down_proj: skip SwiGLU-Opt (d_scale up to 10x inflates W8 amax & hurts KL!).
            quant_w8(nmd);
            md_out = make_slice(nmd);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            printf("[gptq v4 L%02u] %.1fs | norm(a=%.2f,f=%.2f) W8-down | rel_loss: q=%.4f g=%.4f o=%.4f mg=%.4f mu=%.4f md=W8\n",
                   l, dt, a_ln_attn, a_ln_ffn, lq_last, lg_last, lo_last, lmg_last, lmu_last);
            fflush(stdout);
            return;
        }
        const auto& tmd = store.get(nmd);
        const uint16_t* md_ptr = (const uint16_t*)tmd.ptr;

        auto wt_raw = compute_sink_weights(x_q, M, MG_INTERMEDIATE, seq_lens, 0.0f, nthreads);

        std::vector<float> d_scale(MG_INTERMEDIATE, 1.0f);
        std::vector<uint32_t> inv_perm(MG_INTERMEDIATE);
        std::iota(inv_perm.begin(), inv_perm.end(), 0u);
        float chosen_a = 0.0f; int chosen_p = 2;

        std::vector<uint16_t> x_bf_work = x_bf_in;
        if (use_swiglu_opt) {
            // 1. Free-lunch SwiGLU Diagonal Scaling (W_up scale /= d_i, W_down *= d_i)
            d_scale = find_swiglu_down_scales(md_ptr, x_q, wt_raw, M, MG_HIDDEN, MG_INTERMEDIATE, nthreads, chosen_a, chosen_p, false);

            // 2. Compute scaled neuron energy e_i = RMS(z_i/d_i) * RMS(W_down[:,i]*d_i) = RMS(z_i)*RMS(W_down[:,i])
            //    and build Serpentine Permutation across the 39 blocks of 512!
            std::vector<double> ez(MG_INTERMEDIATE, 0.0), ew(MG_INTERMEDIATE, 0.0);
            for (uint32_t r = 0; r < M; ++r) {
                float wt = wt_raw[r];
                if (wt <= 0.0f) continue;
                const uint16_t* row = x_q.data() + (size_t)r * MG_INTERMEDIATE;
                for (uint32_t k = 0; k < MG_INTERMEDIATE; ++k) {
                    double v = bf16_to_f32(row[k]);
                    ez[k] += (double)wt * v * v;
                }
            }
            for (uint32_t r = 0; r < MG_HIDDEN; ++r) {
                const uint16_t* row = md_ptr + (size_t)r * MG_INTERMEDIATE;
                for (uint32_t k = 0; k < MG_INTERMEDIATE; ++k) {
                    double v = bf16_to_f32(row[k]);
                    ew[k] += v * v;
                }
            }
            std::vector<uint32_t> sorted_n(MG_INTERMEDIATE);
            std::iota(sorted_n.begin(), sorted_n.end(), 0u);
            std::sort(sorted_n.begin(), sorted_n.end(), [&](uint32_t a, uint32_t b) {
                return (ez[a] * ew[a]) > (ez[b] * ew[b]);
            });
            constexpr uint32_t NBLK = MG_INTERMEDIATE / 512u; // 39
            std::vector<uint32_t> blk_fill(NBLK, 0u);
            for (uint32_t rank = 0; rank < MG_INTERMEDIATE; ++rank) {
                uint32_t round = rank / NBLK;
                uint32_t rem   = rank % NBLK;
                uint32_t b     = (round & 1u) ? (NBLK - 1u - rem) : rem;
                uint32_t pos   = b * 512u + blk_fill[b]++;
                inv_perm[pos]  = sorted_n[rank];
            }

            // 3. Apply 1/d_scale to W_up scales (ZERO re-quantization!) + permute rows of Q_gate, s_gate, Q_up, s_up!
            auto& qr_g = results.at(p + "mlp.gate_proj.weight");
            auto& qr_u = results.at(p + "mlp.up_proj.weight");
            for (uint32_t i = 0; i < MG_INTERMEDIATE; ++i) qr_u.scales[i] /= d_scale[i];

            auto permute_rows = [&](QuantResult& qr) {
                const size_t row_bytes = (qr.dtype == mg::MGQ_I8_H512) ? (size_t)qr.cols : (size_t)(qr.cols / 2);
                std::vector<uint8_t> nd(qr.data.size());
                std::vector<float> ns(qr.rows);
                for (uint32_t new_r = 0; new_r < qr.rows; ++new_r) {
                    uint32_t old_r = inv_perm[new_r];
                    std::memcpy(nd.data() + (size_t)new_r * row_bytes, qr.data.data() + (size_t)old_r * row_bytes, row_bytes);
                    ns[new_r] = qr.scales[old_r];
                }
                qr.data = std::move(nd);
                qr.scales = std::move(ns);
            };
            permute_rows(qr_g);
            permute_rows(qr_u);

            // 4. Scale (1/d) & permute columns of x_bf_work and x_q in-place (so GPU propagates exact transformed x_q!)
            std::atomic<uint32_t> next_r{0};
            std::vector<std::thread> ths;
            for (int t = 0; t < nthreads; ++t) {
                ths.emplace_back([&]() {
                    std::vector<uint16_t> tb(MG_INTERMEDIATE), tq(MG_INTERMEDIATE);
                    while (true) {
                        uint32_t r0 = next_r.fetch_add(32, std::memory_order_relaxed);
                        if (r0 >= M) break;
                        uint32_t r1 = std::min(r0 + 32u, M);
                        for (uint32_t r = r0; r < r1; ++r) {
                            uint16_t* rb = x_bf_work.data() + (size_t)r * MG_INTERMEDIATE;
                            uint16_t* rq = x_q.data()       + (size_t)r * MG_INTERMEDIATE;
                            for (uint32_t j = 0; j < MG_INTERMEDIATE; ++j) {
                                uint32_t old_j = inv_perm[j];
                                float inv_d = 1.0f / d_scale[old_j];
                                tb[j] = f32_to_bf16(bf16_to_f32(rb[old_j]) * inv_d);
                                tq[j] = f32_to_bf16(bf16_to_f32(rq[old_j]) * inv_d);
                            }
                            std::memcpy(rb, tb.data(), MG_INTERMEDIATE * 2);
                            std::memcpy(rq, tq.data(), MG_INTERMEDIATE * 2);
                        }
                    }
                });
            }
            for (auto& th : ths) th.join();
        }

        if (md_w8) {
            quant_w8(nmd, use_swiglu_opt ? &d_scale : nullptr, use_swiglu_opt ? &inv_perm : nullptr);
            md_out = make_slice(nmd);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
            printf("[gptq v4 L%02u] %.1fs | norm(a=%.2f,f=%.2f) swiglu(a=%.2f,p=%d) | rel_loss: q=%.4f g=%.4f o=%.4f mg=%.4f mu=%.4f md=W8\n",
                   l, dt, a_ln_attn, a_ln_ffn, chosen_a, chosen_p, lq_last, lg_last, lo_last, lmg_last, lmu_last);
            fflush(stdout);
            return;
        }

        auto wt = compute_sink_weights(x_q, M, MG_INTERMEDIATE, seq_lens, 0.0f, nthreads);
        auto gm = compute_streaming_grams(x_bf_work, x_q, wt, M, MG_INTERMEDIATE, nthreads);
        auto sv = prepare_solver(gm, MG_INTERMEDIATE, 0.015, 0.04, 3e-3);

        auto Wmd = load_and_rotate_bf16(md_ptr, MG_HIDDEN, MG_INTERMEDIATE,
                                        use_swiglu_opt ? &d_scale : nullptr,
                                        use_swiglu_opt ? &inv_perm : nullptr,
                                        nthreads);
        double lmd = quant_w4_solver(p + "mlp.down_proj.weight", Wmd, MG_HIDDEN, MG_INTERMEDIATE, gm, sv, alpha_qep_down);
        md_out = make_slice(p + "mlp.down_proj.weight");

        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
        printf("[gptq v4 L%02u] %.1fs | norm(a=%.2f,f=%.2f) swiglu(a=%.2f,p=%d) | rel_loss: q=%.4f g=%.4f o=%.4f mg=%.4f mu=%.4f md=%.4f\n",
               l, dt, a_ln_attn, a_ln_ffn, chosen_a, chosen_p, lq_last, lg_last, lo_last, lmg_last, lmu_last, lmd);
        fflush(stdout);
    };

    eng.collect_dual_layer_inputs(cal_seqs, hooks);

    // Remaining tensors: lm_head = W8, lm_head_draft = W4 RTN, norms & embed = BF16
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
            quant_w8(name);
            plan.push_back({name, mg::MGQ_I8_H512, rows, cols});

            QuantResult qd{}; qd.dtype = mg::MGQ_I4_H512; qd.rows = rows; qd.cols = cols;
            qd.data.resize((size_t)rows * (cols / 2)); qd.scales.resize(rows);
            quantize_i4_h512_rtn((const uint16_t*)ti.ptr, rows, cols, qd.data.data(), qd.scales.data(), nthreads);
            results["lm_head_draft.weight"] = std::move(qd);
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

    printf("[gptq v2] Writing %s (%zu tensors, %.2f GiB)...\n",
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
            auto oit = bf16_overrides.find(plan[i].name);
            if (oit != bf16_overrides.end()) {
                write_all(fd, oit->second.data(), (size_t)e.data_bytes);
            } else {
                const auto& ti = store.get(plan[i].name);
                write_all(fd, ti.ptr, (size_t)e.data_bytes);
            }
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
    printf("[gptq v2] DONE in %.1f s -> %s\n", sec, out_path.c_str());
    return 0;
}
