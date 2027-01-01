// Muse Glimmer 1.5 DFlash-2 Speculative Drafter Metal 4 Kernels
#include "mg_common.h"

#define DF_LAYERS     5u
#define DF_N_HEADS    32u
#define DF_N_KV       8u
#define DF_KV_DIM     1024u
#define DF_BLOCK      16u
#define DF_MASK_TOK   201818u
#define DF_CONV_K     2u
#define DF_CONV_G     16u
#define DF_GROUPS     416u    // 6656 / 16
#define DF_DYN_DIM    1664u   // 2 * 2 * 416
#define DF_SEL_RANK   256u
#define DF_TOPK_K     16u
#define DF_TOPK_CHUNKS 64u
#define DF_RING_SIZE  4096u
#define DF_RING_MASK  4095u

struct DfTapArgs {
    uint rows;
    uint tap_idx; // 0..4
};

struct DfEmbedArgs {
    uint anchor_tok;
    uint mask_tok;
};

struct DfQkRopeArgs {
    uint rows;
    uint pos0;
    uint mode; // 0 = context K/V only, 1 = draft block Q+K+V
};

struct DfAttnArgs {
    uint pos0;
    float sm_scale;
    uint sc_row_off;
    uint sc_row_stride;
};

struct DfAttnNaxArgs {
    uint pos0;
    uint splits;
    float sm_scale;
};

struct DfTopkArgs {
    uint vocab;
    uint rows;
    uint chunks;
};

struct DfWalkArgs {
    uint slots;     // 15
    uint vocab;
    uint anchor_tok;
    uint max_nodes; // 16 (batched C>1) or 32 (adaptive C=1 wide prose tree!)
};

// 1. Tap target layer residual h[rows, 6656] into df_taps[rows, 5, 6656]
[[kernel]]
void mg_df_tap(
    device const bfloat* h [[buffer(0)]],
    device bfloat* taps [[buffer(1)]],
    constant DfTapArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d4 = gid.x;
    const uint r = gid.y;
    const uint H4 = MG_HIDDEN >> 2;
    if (d4 >= H4 || r >= a.rows) return;
    device const uint2* src = reinterpret_cast<device const uint2*>(h + ulong(r) * MG_HIDDEN);
    device uint2* dst = reinterpret_cast<device uint2*>(taps + (ulong(r) * 5u + a.tap_idx) * MG_HIDDEN);
    dst[d4] = src[d4];
}

// 2. Raw block embedding: row 0 = embed[anchor_tok], rows 1..15 = embed[mask_tok]
[[kernel]]
void mg_df_block_embed(
    device const bfloat* embed [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant DfEmbedArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d4 = gid.x;
    const uint r = gid.y;
    const uint H4 = MG_HIDDEN >> 2;
    if (d4 >= H4 || r >= DF_BLOCK) return;
    const uint tok = (r == 0u) ? a.anchor_tok : a.mask_tok;
    device const uint2* src = reinterpret_cast<device const uint2*>(embed + ulong(tok) * MG_HIDDEN);
    device uint2* dst = reinterpret_cast<device uint2*>(out + ulong(r) * MG_HIDDEN);
    dst[d4] = src[d4];
}

// 3. Weighted per-head QK RMSNorm (plain w) + NeoX half-split RoPE + ring KV write
//    mode=0: Grid(DF_N_KV=8, rows, 1); mode=1: Grid(DF_N_HEADS+DF_N_KV=40, 16, 1)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_df_qk_norm_rope_kv(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]],
    device const bfloat* qw [[buffer(3)]],
    device const bfloat* kw [[buffer(4)]],
    device bfloat* k_cache [[buffer(5)]],
    device bfloat* v_cache [[buffer(6)]],
    constant DfQkRopeArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    const uint unit = tg.x;
    const uint r = tg.y;
    const uint half_d = MG_HEAD_DIM >> 1; // 64
    if (r >= a.rows || tid >= half_d) return;

    const bool is_q = (a.mode == 1u) && (unit < DF_N_HEADS);
    const uint head = (a.mode == 0u) ? unit : (is_q ? unit : (unit - DF_N_HEADS));
    if (is_q && head >= DF_N_HEADS) return;
    if (!is_q && head >= DF_N_KV) return;

    const uint pos = a.pos0 + r;

    float x0, x1;
    if (is_q) {
        device bfloat* qp = q + (ulong(r) * DF_N_HEADS + head) * MG_HEAD_DIM;
        x0 = float(qp[tid]);
        x1 = float(qp[tid + half_d]);
    } else {
        device const bfloat* kp = k_in + (ulong(r) * DF_N_KV + head) * MG_HEAD_DIM;
        x0 = float(kp[tid]);
        x1 = float(kp[tid + half_d]);
    }

    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt((part[0] + part[1]) / float(MG_HEAD_DIM) + MG_RMS_EPS);

    device const bfloat* w = is_q ? qw : kw;
    const float y0 = float(bfloat(float(w[tid]) * float(bfloat(x0 * rstd))));
    const float y1 = float(bfloat(float(w[tid + half_d]) * float(bfloat(x1 * rstd))));

    const float inv_freq = exp2((-float(2u * tid) / float(MG_HEAD_DIM)) * log2(MG_ROPE_THETA));
    const float ang = float(pos) * inv_freq;
    const float c = precise::cos(ang);
    const float s = precise::sin(ang);
    const float ry0 = y0 * c - y1 * s;
    const float ry1 = y1 * c + y0 * s;

    if (is_q) {
        device bfloat* qp = q + (ulong(r) * DF_N_HEADS + head) * MG_HEAD_DIM;
        qp[tid] = bfloat(ry0);
        qp[tid + half_d] = bfloat(ry1);
    } else {
        const uint cpos = pos & DF_RING_MASK;
        const ulong dst_off = (ulong(cpos) * DF_N_KV + head) * MG_HEAD_DIM;
        k_cache[dst_off + tid] = bfloat(ry0);
        k_cache[dst_off + tid + half_d] = bfloat(ry1);
        device const bfloat* vp = v_in + (ulong(r) * DF_N_KV + head) * MG_HEAD_DIM;
        v_cache[dst_off + tid] = vp[tid];
        v_cache[dst_off + tid + half_d] = vp[tid + half_d];
    }
}

// 4. Side-0 dynamic causal conv within 16-row block: y = conv0(x, dyn, base[0])
[[kernel]]
void mg_df_conv_prep(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* dyn [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r = gid.y;
    if (ch >= MG_HIDDEN || r >= DF_BLOCK) return;
    const uint g = ch / DF_CONV_G;
    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM;

    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < DF_CONV_K; ++t) {
        if (r < t) break;
        const float xv = float(x[ulong(r - t) * MG_HIDDEN + ch]);
        const float bv = float(base[ulong(t) * MG_HIDDEN + ch]);
        const float dv = float(dr[t * DF_GROUPS + g]);
        acc += (bv + dv) * xv;
    }
    y[ulong(r) * MG_HIDDEN + ch] = bfloat(acc);
}

// 4b. Side-0 dynamic causal conv + Zero-Barrier Simdgroup-Local I8_G128 Quantization!
//     Grid: ((MG_HIDDEN/128 + 7)/8 = 7, DF_BLOCK = 16, 1), TG: (256, 1, 1)
//     Each simdgroup (32 lanes x 4 channels = 128) quantizes 1 exact I8_G128 group!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_conv_prep_i8(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* dyn  [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device char4* y_i8        [[buffer(3)]],
    device float* y_sc        [[buffer(4)]], // [52, DF_BLOCK]
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint r = tg.y;
    const uint G = MG_HIDDEN >> 7; // 52
    if (g >= G || r >= DF_BLOCK) return;

    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM;
    const uint ch0 = (g << 7) + (lane << 2);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint ch = ch0 + k;
        const uint cg = ch >> 4; // ch / DF_CONV_G (16)
        float a = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < DF_CONV_K; ++t) {
            if (r < t) break;
            const float xv = float(x[ulong(r - t) * MG_HIDDEN + ch]);
            const float bv = float(base[ulong(t) * MG_HIDDEN + ch]);
            const float dv = float(dr[t * DF_GROUPS + cg]);
            a += (bv + dv) * xv;
        }
        acc[k] = a;
    }
    const float am = simd_max(max(max(fabs(acc[0]), fabs(acc[1])), max(fabs(acc[2]), fabs(acc[3]))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    y_i8[ulong(r) * (MG_HIDDEN >> 2) + ulong(g) * 32u + lane] = char4(
        int8_t(rint(clamp(acc[0] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc[1] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc[2] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc[3] * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[ulong(g) * DF_BLOCK + r] = gsc;
}

// 4c. Side-0 dynamic causal conv + Zero-Barrier Simdgroup-Local I8_G256 Quantization!
//     Grid: ((MG_HIDDEN/256 + 7)/8 = 4, DF_BLOCK = 16, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_conv_prep_i8_g256(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* dyn  [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device char4* y_i8        [[buffer(3)]],
    device float* y_sc        [[buffer(4)]], // [26, DF_BLOCK]
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint r = tg.y;
    const uint G = MG_HIDDEN >> 8; // 26
    if (g >= G || r >= DF_BLOCK) return;

    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM;
    float acc0[4], acc1[4];
    const uint ch0 = (g << 8) + (lane << 2);
    const uint ch1 = ch0 + 128u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint c0 = ch0 + k, c1 = ch1 + k;
        const uint cg0 = c0 >> 4, cg1 = c1 >> 4;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < DF_CONV_K; ++t) {
            if (r < t) break;
            a0 += (float(base[ulong(t) * MG_HIDDEN + c0]) + float(dr[t * DF_GROUPS + cg0])) * float(x[ulong(r - t) * MG_HIDDEN + c0]);
            a1 += (float(base[ulong(t) * MG_HIDDEN + c1]) + float(dr[t * DF_GROUPS + cg1])) * float(x[ulong(r - t) * MG_HIDDEN + c1]);
        }
        acc0[k] = a0; acc1[k] = a1;
    }
    const float m0 = max(max(fabs(acc0[0]), fabs(acc0[1])), max(fabs(acc0[2]), fabs(acc0[3])));
    const float m1 = max(max(fabs(acc1[0]), fabs(acc1[1])), max(fabs(acc1[2]), fabs(acc1[3])));
    const float am = simd_max(max(m0, m1));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const ulong base4 = ulong(r) * (MG_HIDDEN >> 2) + ulong(g) * 64u + lane;
    y_i8[base4] = char4(
        int8_t(rint(clamp(acc0[0] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc0[1] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc0[2] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc0[3] * inv, -127.0f, 127.0f))));
    y_i8[base4 + 32u] = char4(
        int8_t(rint(clamp(acc1[0] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc1[1] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc1[2] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc1[3] * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[ulong(g) * DF_BLOCK + r] = gsc;
}

// 4d. Wave 14: Batched Side-0 dynamic causal conv + I8_G256 Quantization across all K*16 rows!
//     Grid: (4, M_tot, 1), TG: (256, 1, 1) -> 1 dispatch for all K slots!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_conv_prep_i8_g256_batch(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* dyn  [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device char4* y_i8        [[buffer(3)]],
    device float* y_sc        [[buffer(4)]], // [26, M_tot]
    constant uint& M_tot      [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x * 8u + sg;
    const uint r = tg.y;
    const uint G = MG_HIDDEN >> 8; // 26
    if (g >= G || r >= M_tot) return;
    const uint r_in = r & 15u;

    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM;
    float acc0[4], acc1[4];
    const uint ch0 = (g << 8) + (lane << 2);
    const uint ch1 = ch0 + 128u;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint c0 = ch0 + k, c1 = ch1 + k;
        const uint cg0 = c0 >> 4, cg1 = c1 >> 4;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < DF_CONV_K; ++t) {
            if (r_in < t) break;
            a0 += (float(base[ulong(t) * MG_HIDDEN + c0]) + float(dr[t * DF_GROUPS + cg0])) * float(x[ulong(r - t) * MG_HIDDEN + c0]);
            a1 += (float(base[ulong(t) * MG_HIDDEN + c1]) + float(dr[t * DF_GROUPS + cg1])) * float(x[ulong(r - t) * MG_HIDDEN + c1]);
        }
        acc0[k] = a0; acc1[k] = a1;
    }
    const float m0 = max(max(fabs(acc0[0]), fabs(acc0[1])), max(fabs(acc0[2]), fabs(acc0[3])));
    const float m1 = max(max(fabs(acc1[0]), fabs(acc1[1])), max(fabs(acc1[2]), fabs(acc1[3])));
    const float am = simd_max(max(m0, m1));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const ulong base4 = ulong(r) * (MG_HIDDEN >> 2) + ulong(g) * 64u + lane;
    y_i8[base4] = char4(
        int8_t(rint(clamp(acc0[0] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc0[1] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc0[2] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc0[3] * inv, -127.0f, 127.0f))));
    y_i8[base4 + 32u] = char4(
        int8_t(rint(clamp(acc1[0] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc1[1] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc1[2] * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(acc1[3] * inv, -127.0f, 127.0f))));
    if (lane == 0u) y_sc[ulong(g) * M_tot + r] = gsc;
}

// 4e. Wave 15 (MGQ4v4): Side-0 dynamic causal conv + RHT-512 + Per-Row I8 Quantization!
//     Grid: (M_tot, 1, 1), TG: (512, 1, 1) -> 13 active simdgroups x 512 elems = MG_HIDDEN (6656)!
[[kernel, max_total_threads_per_threadgroup(512)]]
void mg_df_conv_prep_i8_h512_batch(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* dyn  [[buffer(1)]],
    device const bfloat* base [[buffer(2)]],
    device char4* y_i8        [[buffer(3)]],
    device float* y_sc        [[buffer(4)]], // [M_tot]
    constant uint& M_tot      [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[16];
    if (r >= M_tot) return;
    const uint nblk = MG_HIDDEN >> 9; // 13
    const uint r_in = r & 15u;
    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM;

    float v[16];
    float am = 0.0f;
    if (sg < nblk) {
        const uint ch0 = (sg << 9) + (lane << 4);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const uint c = ch0 + j;
            const uint cg = c >> 4;
            float a = 0.0f;
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < DF_CONV_K; ++t) {
                if (r_in < t) break;
                a += (float(base[ulong(t) * MG_HIDDEN + c]) + float(dr[t * DF_GROUPS + cg])) * float(x[ulong(r - t) * MG_HIDDEN + c]);
            }
            v[j] = a;
        }
        mg_rht512_reg(v, lane);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    }
    am = simd_max(am);
    if (lane == 0u) sm_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? sm_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    if (sg < nblk) {
        const ulong base4 = ulong(r) * (MG_HIDDEN >> 2) + (sg << 7) + (lane << 2);
        mg_store_i8x16(y_i8 + base4, v, inv);
    }
}

// 5. Side-1 dynamic causal conv + residual add: res += conv1(upd, dyn, base[1])
[[kernel]]
void mg_df_conv_finish_add(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* dyn [[buffer(2)]],
    device const bfloat* base [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r = gid.y;
    if (ch >= MG_HIDDEN || r >= DF_BLOCK) return;
    const uint g = ch / DF_CONV_G;
    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM + DF_CONV_K * DF_GROUPS;
    device const bfloat* bs = base + ulong(DF_CONV_K) * MG_HIDDEN;

    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < DF_CONV_K; ++t) {
        if (r < t) break;
        const float uv = float(upd[ulong(r - t) * MG_HIDDEN + ch]);
        const float bv = float(bs[ulong(t) * MG_HIDDEN + ch]);
        const float dv = float(dr[t * DF_GROUPS + g]);
        acc += (bv + dv) * uv;
    }
    const ulong idx = ulong(r) * MG_HIDDEN + ch;
    res[idx] = bfloat(float(res[idx]) + float(bfloat(acc)));
}

// 6. Non-causal sliding-window GQA attention for 16-row draft block
//    Grid: (DF_N_HEADS = 32, DF_BLOCK = 16, 1), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_df_attn(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DfAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float so[4][128];

    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= DF_N_HEADS || r >= DF_BLOCK) return;

    const uint kvh = h >> 2; // 32 / 8 = 4
    const uint p = a.pos0 + r;
    const uint lo = (p + 1u > MG_SLIDING_WINDOW) ? (p + 1u - MG_SLIDING_WINDOW) : 0u;
    const uint hi = a.pos0 + DF_BLOCK;

    device const uint2* qp = reinterpret_cast<device const uint2*>(q + (ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM);
    const float4 qv = float4(float2(as_type<bfloat2>(qp[lane].x)), float2(as_type<bfloat2>(qp[lane].y))) * a.sm_scale;

    float4 acc = float4(0.0f);
    float top = -INFINITY;
    float mass = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    for (uint i = lo + sg; i < hi; i += 4u) {
        const uint cpos = i & DF_RING_MASK;
        const ulong kv_off = (ulong(cpos) * DF_N_KV + kvh) * MG_HEAD_DIM;
        device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
        device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
        const float4 kv = float4(float2(as_type<bfloat2>(kp[lane].x)), float2(as_type<bfloat2>(kp[lane].y)));
        const float4 vv = float4(float2(as_type<bfloat2>(vp[lane].x)), float2(as_type<bfloat2>(vp[lane].y)));

        const float sc = simd_sum(dot(qv, kv));
        const float pk = max(top, sc);
        const float rs = (top == -INFINITY) ? 0.0f : fast::exp2((top - pk) * LOG2E);
        const float w  = fast::exp2((sc - pk) * LOG2E);
        mass = mass * rs + w;
        acc = acc * rs + vv * w;
        top = pk;
    }

    if (lane == 0u) { sm[sg] = top; sl[sg] = mass; }
    const uint d0 = lane << 2;
    so[sg][d0 + 0u] = acc.x; so[sg][d0 + 1u] = acc.y; so[sg][d0 + 2u] = acc.z; so[sg][d0 + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float denom = 0.0f;
        float4 tot = float4(0.0f);
        if (isfinite(peak)) {
            for (uint s = 0u; s < 4u; ++s) {
                if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
                const float w = precise::exp(sm[s] - peak);
                denom += w * sl[s];
                tot += w * float4(so[s][d0], so[s][d0+1u], so[s][d0+2u], so[s][d0+3u]);
            }
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM);
        op[lane] = mg_pack_bf16x4(tot * inv_d);
    }
}

// 6b. Short-context non-causal DFlash-2 attention + Zero-Barrier Per-Head I8_G128 Quantization!
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_df_attn_i8(
    device const bfloat* q       [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device char4* out_i8         [[buffer(3)]],
    device float* out_sc         [[buffer(4)]], // [DF_N_HEADS=32, DF_BLOCK=16]
    constant DfAttnArgs& a       [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm[4];
    threadgroup float sl[4];
    threadgroup float so[4][128];

    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= DF_N_HEADS || r >= DF_BLOCK) return;

    const uint kvh = h >> 2;
    const uint p = a.pos0 + r;
    const uint lo = (p + 1u > MG_SLIDING_WINDOW) ? (p + 1u - MG_SLIDING_WINDOW) : 0u;
    const uint hi = a.pos0 + DF_BLOCK;

    device const uint2* qp = reinterpret_cast<device const uint2*>(q + (ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM);
    const float4 qv = float4(float2(as_type<bfloat2>(qp[lane].x)), float2(as_type<bfloat2>(qp[lane].y))) * a.sm_scale;

    float4 acc = float4(0.0f);
    float top = -INFINITY;
    float mass = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    for (uint i = lo + sg; i < hi; i += 4u) {
        const uint cpos = i & DF_RING_MASK;
        const ulong kv_off = (ulong(cpos) * DF_N_KV + kvh) * MG_HEAD_DIM;
        device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
        device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
        const float4 kv = float4(float2(as_type<bfloat2>(kp[lane].x)), float2(as_type<bfloat2>(kp[lane].y)));
        const float4 vv = float4(float2(as_type<bfloat2>(vp[lane].x)), float2(as_type<bfloat2>(vp[lane].y)));

        const float sc = simd_sum(dot(qv, kv));
        const float pk = max(top, sc);
        const float rs = (top == -INFINITY) ? 0.0f : fast::exp2((top - pk) * LOG2E);
        const float w  = fast::exp2((sc - pk) * LOG2E);
        mass = mass * rs + w;
        acc = acc * rs + vv * w;
        top = pk;
    }

    if (lane == 0u) { sm[sg] = top; sl[sg] = mass; }
    const uint d0 = lane << 2;
    so[sg][d0 + 0u] = acc.x; so[sg][d0 + 1u] = acc.y; so[sg][d0 + 2u] = acc.z; so[sg][d0 + 3u] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float denom = 0.0f;
        float4 tot = float4(0.0f);
        if (isfinite(peak)) {
            for (uint s = 0u; s < 4u; ++s) {
                if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
                const float w = precise::exp(sm[s] - peak);
                denom += w * sl[s];
                tot += w * float4(so[s][d0], so[s][d0+1u], so[s][d0+2u], so[s][d0+3u]);
            }
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        const float4 yv = tot * inv_d;
        const float am = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        const ulong off4 = ((ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM) >> 2;
        out_i8[off4 + lane] = char4(
            int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
        if (lane == 0u) out_sc[ulong(h) * DF_BLOCK + r] = gsc;
    }
}

// 6b2. Short-context paired-head DFlash-2 attention + I8_G256 Quantization (2x less KV reads!)
//      Grid: (16, 16, 1), TG: (128, 1, 1) -> each TG handles heads (2*p, 2*p+1) sharing kvh = p >> 1!
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_df_attn_i8_g256(
    device const bfloat* q       [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device char4* out_i8         [[buffer(3)]],
    device float* out_sc         [[buffer(4)]], // [16, DF_BLOCK=16]
    constant DfAttnArgs& a       [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm0[4], sl0[4], so0[4][128];
    threadgroup float sm1[4], sl1[4], so1[4][128];
    threadgroup float sm_am[2];

    const uint pair = tg.x;
    const uint r = tg.y;
    if (pair >= 16u || r >= DF_BLOCK) return;
    const uint h0 = pair << 1;
    const uint h1 = h0 + 1u;
    const uint kvh = pair >> 1; // DF_N_HEADS=32, DF_N_KV=8 -> GQA=4 -> pairs share kvh!
    const uint p = a.pos0 + r;
    const uint lo = (p + 1u > MG_SLIDING_WINDOW) ? (p + 1u - MG_SLIDING_WINDOW) : 0u;
    const uint hi = a.pos0 + DF_BLOCK;

    device const uint2* qp0 = reinterpret_cast<device const uint2*>(q + (ulong(r) * DF_N_HEADS + h0) * MG_HEAD_DIM);
    device const uint2* qp1 = reinterpret_cast<device const uint2*>(q + (ulong(r) * DF_N_HEADS + h1) * MG_HEAD_DIM);
    const float4 qv0 = float4(float2(as_type<bfloat2>(qp0[lane].x)), float2(as_type<bfloat2>(qp0[lane].y))) * a.sm_scale;
    const float4 qv1 = float4(float2(as_type<bfloat2>(qp1[lane].x)), float2(as_type<bfloat2>(qp1[lane].y))) * a.sm_scale;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float top0 = -INFINITY, top1 = -INFINITY;
    float mass0 = 0.0f, mass1 = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    for (uint i = lo + sg; i < hi; i += 4u) {
        const uint cpos = i & DF_RING_MASK;
        const ulong kv_off = (ulong(cpos) * DF_N_KV + kvh) * MG_HEAD_DIM;
        device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
        device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
        const float4 kv = float4(float2(as_type<bfloat2>(kp[lane].x)), float2(as_type<bfloat2>(kp[lane].y)));
        const float4 vv = float4(float2(as_type<bfloat2>(vp[lane].x)), float2(as_type<bfloat2>(vp[lane].y)));

        const float sc0 = simd_sum(dot(qv0, kv));
        const float pk0 = max(top0, sc0);
        const float rs0 = (top0 == -INFINITY) ? 0.0f : fast::exp2((top0 - pk0) * LOG2E);
        const float w0  = fast::exp2((sc0 - pk0) * LOG2E);
        mass0 = mass0 * rs0 + w0; acc0 = acc0 * rs0 + vv * w0; top0 = pk0;

        const float sc1 = simd_sum(dot(qv1, kv));
        const float pk1 = max(top1, sc1);
        const float rs1 = (top1 == -INFINITY) ? 0.0f : fast::exp2((top1 - pk1) * LOG2E);
        const float w1  = fast::exp2((sc1 - pk1) * LOG2E);
        mass1 = mass1 * rs1 + w1; acc1 = acc1 * rs1 + vv * w1; top1 = pk1;
    }

    const uint d0 = lane << 2;
    if (lane == 0u) { sm0[sg] = top0; sl0[sg] = mass0; sm1[sg] = top1; sl1[sg] = mass1; }
    so0[sg][d0+0u] = acc0.x; so0[sg][d0+1u] = acc0.y; so0[sg][d0+2u] = acc0.z; so0[sg][d0+3u] = acc0.w;
    so1[sg][d0+0u] = acc1.x; so1[sg][d0+1u] = acc1.y; so1[sg][d0+2u] = acc1.z; so1[sg][d0+3u] = acc1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yv = float4(0.0f);
    if (sg < 2u) {
        threadgroup float* sm = (sg == 0u) ? sm0 : sm1;
        threadgroup float* sl = (sg == 0u) ? sl0 : sl1;
        float peak = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
        float denom = 0.0f;
        float4 tot = float4(0.0f);
        if (isfinite(peak)) {
            for (uint s = 0u; s < 4u; ++s) {
                if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
                const float w = precise::exp(sm[s] - peak);
                denom += w * sl[s];
                float4 sv = (sg == 0u) ? float4(so0[s][d0], so0[s][d0+1u], so0[s][d0+2u], so0[s][d0+3u])
                                       : float4(so1[s][d0], so1[s][d0+1u], so1[s][d0+2u], so1[s][d0+3u]);
                tot += w * sv;
            }
        }
        yv = tot * ((denom > 0.0f) ? (1.0f / denom) : 0.0f);
        const float am_sg = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
        if (lane == 0u) sm_am[sg] = am_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2u) {
        const float am = max(sm_am[0], sm_am[1]);
        const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
        const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        const ulong off4 = ((ulong(r) * DF_N_HEADS + (h0 + sg)) * MG_HEAD_DIM) >> 2;
        out_i8[off4 + lane] = char4(
            int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
            int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
        const uint r_stride = (a.sc_row_stride > 0u) ? a.sc_row_stride : DF_BLOCK;
        if (sg == 0u && lane == 0u) out_sc[ulong(pair) * r_stride + (a.sc_row_off + r)] = gsc;
    }
}

#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// 6c. Wave 23B: 0 B SRAM Direct-Device Metal 4 NAX execution_simdgroup Split-K FlashAttention for DFlash-2!
//     Grid: (DF_N_KV=8, 1, splits), TG: (128, 1, 1) -> 4 simdgroups = 4 Q-heads sharing 1 KV head!
//     Replaces legacy 22 KB SRAM 5-barrier/tile kernel -> ZERO SRAM, ZERO inner barriers, works for C=1 & Swarm!
[[kernel, max_total_threads_per_threadgroup(128)]]
void mg_df_attn_nax_split(
    device const bfloat* q       [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* part_o         [[buffer(3)]],
    device float* part_m         [[buffer(4)]],
    device float* part_l         [[buffer(5)]],
    constant DfAttnNaxArgs& a    [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    using namespace mpp::tensor_ops;
    const uint kvh = tg.x;
    const uint sp  = tg.z;
    if (kvh >= DF_N_KV || sp >= a.splits) return;

    const uint h = kvh * 4u + sg;
    const uint k_min_all = (a.pos0 + 1u > MG_SLIDING_WINDOW) ? (a.pos0 + 1u - MG_SLIDING_WINDOW) : 0u;
    const uint k_min_hi  = (a.pos0 + DF_BLOCK > MG_SLIDING_WINDOW) ? (a.pos0 + DF_BLOCK - MG_SLIDING_WINDOW) : 0u;
    const uint k_end_all = a.pos0 + DF_BLOCK;
    const uint kb_begin  = k_min_all & ~31u; // 32-aligned -> never crosses 4096 ring boundary!
    const uint n_tiles   = (k_end_all > kb_begin) ? ((k_end_all - kb_begin + 31u) >> 5) : 0u;
    const uint t_per_sp  = (n_tiles + a.splits - 1u) / a.splits;
    const uint t_lo      = min(n_tiles, sp * t_per_sp);
    const uint t_hi      = min(n_tiles, t_lo + t_per_sp);

    const uint fm = ((lane & 6u) >> 1) + ((lane & 16u) >> 2); // 0..7 (rows r0=fm, r1=fm+8)
    const uint fn = ((lane & 1u) << 2) + (lane & 8u);         // 0,4,8,12

    if (t_lo >= t_hi) {
        if ((lane & 9u) == 0u) {
            const ulong idx0 = (ulong(fm) * DF_N_HEADS + h) * a.splits + sp;
            const ulong idx1 = (ulong(fm + 8u) * DF_N_HEADS + h) * a.splits + sp;
            part_m[idx0] = -INFINITY; part_l[idx0] = 0.0f;
            part_m[idx1] = -INFINITY; part_l[idx1] = 0.0f;
        }
        return;
    }

    const int q_stride  = int(DF_N_HEADS * MG_HEAD_DIM); // 4096
    const int kv_stride = int(DF_N_KV * MG_HEAD_DIM);    // 1024
    device bfloat* q_base = const_cast<device bfloat*>(q) + ulong(h) * MG_HEAD_DIM;
    device bfloat* k_base = const_cast<device bfloat*>(k_cache) + ulong(kvh) * MG_HEAD_DIM;
    device bfloat* v_base = const_cast<device bfloat*>(v_cache) + ulong(kvh) * MG_HEAD_DIM;

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        q_base, dextents<int32_t, 2>(128, 16), array<int32_t, 2>({1, q_stride}));

    constexpr auto dS = matmul2d_descriptor(16, 32, 128, false, true,  false, matmul2d_descriptor::mode::multiply);
    constexpr auto dO = matmul2d_descriptor(16, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto O = opO.get_destination_cooperative_tensor<
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < 64u; ++i) O[i] = 0.0f;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint k_min_r0 = (a.pos0 + fm + 1u > MG_SLIDING_WINDOW) ? (a.pos0 + fm + 1u - MG_SLIDING_WINDOW) : 0u;
    const uint k_min_r1 = (a.pos0 + fm + 9u > MG_SLIDING_WINDOW) ? (a.pos0 + fm + 9u - MG_SLIDING_WINDOW) : 0u;

    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;

    for (uint ti = t_lo; ti < t_hi; ++ti) {
        const uint kb    = kb_begin + ti * 32u;
        const uint avail = min(32u, k_end_all - kb);
        const uint cpos  = kb & DF_RING_MASK; // 32-aligned, so cpos + avail <= 4096 ALWAYS!

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            k_base + ulong(cpos) * ulong(kv_stride),
            dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, kv_stride}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
            v_base + ulong(cpos) * ulong(kv_stride),
            dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, kv_stride}));

        auto S = opS.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        opS.run(tQ, tK, S);

        const bool is_interior = (avail == 32u) && (kb >= k_min_hi);
        float x0 = -INFINITY, x1 = -INFINITY;
        uint ok_bits = 0xFFFFu;
        if (is_interior) {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; ++i) {
                const float v = S[i] * a.sm_scale;
                S[i] = v;
                if (i & 4u) x1 = max(x1, v); else x0 = max(x0, v);
            }
        } else {
            ok_bits = 0u;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 16u; ++i) {
                const uint ck = ((i >> 3) << 4) + fn + (i & 3u);
                const uint km = (i & 4u) ? k_min_r1 : k_min_r0;
                const bool ok = (ck < avail) && ((kb + ck) >= km);
                const float v = ok ? (S[i] * a.sm_scale) : -INFINITY;
                S[i] = v;
                if (ok) {
                    ok_bits |= (1u << i);
                    if (i & 4u) x1 = max(x1, v); else x0 = max(x0, v);
                }
            }
        }
        x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
        x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
        x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
        x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

        const float nm0 = max(m0, x0);
        const float nm1 = max(m1, x1);
        const float f0 = (m0 == -INFINITY) ? 1.0f : ((x0 == -INFINITY) ? 1.0f : fast::exp2((m0 - nm0) * LOG2E));
        const float f1 = (m1 == -INFINITY) ? 1.0f : ((x1 == -INFINITY) ? 1.0f : fast::exp2((m1 - nm1) * LOG2E));

        float y0 = 0.0f, y1 = 0.0f;
        auto P = opS.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), bfloat>();
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            const float pv = (((ok_bits >> i) & 1u) != 0u)
                ? fast::exp2((S[i] - ((i & 4u) ? nm1 : nm0)) * LOG2E) : 0.0f;
            P[i] = bfloat(pv);
            if (i & 4u) y1 += pv; else y0 += pv;
        }
        if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
            #pragma clang loop unroll(full)
            for (ushort i = 0u; i < 64u; ++i) O[i] *= (i & 4u) ? f1 : f0;
        }
        auto Pin = opO.get_left_input_cooperative_tensor<bfloat, bfloat, float>(P);
        opO.run(Pin, tV, O);

        y0 += simd_shuffle_xor(y0, ushort(1));
        y0 += simd_shuffle_xor(y0, ushort(8));
        y1 += simd_shuffle_xor(y1, ushort(1));
        y1 += simd_shuffle_xor(y1, ushort(8));
        if (x0 > -INFINITY) { l0 = fma(l0, f0, y0); m0 = nm0; }
        if (x1 > -INFINITY) { l1 = fma(l1, f1, y1); m1 = nm1; }
    }

    if ((lane & 9u) == 0u) {
        const ulong idx0 = (ulong(fm) * DF_N_HEADS + h) * a.splits + sp;
        const ulong idx1 = (ulong(fm + 8u) * DF_N_HEADS + h) * a.splits + sp;
        part_m[idx0] = m0; part_l[idx0] = l0;
        part_m[idx1] = m1; part_l[idx1] = l1;
    }
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 16u; ++qi) {
        const uint r = fm + ((qi & 1u) << 3);
        const uint d = ((qi >> 1) << 4) + fn;
        const ulong idx = (ulong(r) * DF_N_HEADS + h) * a.splits + sp;
        *reinterpret_cast<device float4*>(part_o + idx * MG_HEAD_DIM + d) =
            float4(O[4u * qi + 0u], O[4u * qi + 1u], O[4u * qi + 2u], O[4u * qi + 3u]);
    }
}

// 6d. Reduce DFlash-2 NAX Attention splits + Zero-Barrier Per-Head I8_G128 Quantization!
//     Grid: (DF_N_HEADS=32, DF_BLOCK=16, 1), TG: (32, 1, 1)
[[kernel, max_total_threads_per_threadgroup(32)]]
void mg_df_attn_reduce_i8(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device char4* out_i8       [[buffer(3)]],
    device float* out_sc       [[buffer(4)]], // [DF_N_HEADS=32, DF_BLOCK=16]
    constant DfAttnNaxArgs& a  [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= DF_N_HEADS || r >= DF_BLOCK) return;

    const ulong base_idx = (ulong(r) * DF_N_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base_idx + sp]);

    float l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    for (uint sp = 0u; sp < a.splits; ++sp) {
        const float pm = part_m[base_idx + sp];
        if (pm == -INFINITY) continue;
        const float w = precise::exp(pm - m_max);
        l_tot += part_l[base_idx + sp] * w;
        device const float* po = part_o + (base_idx + sp) * MG_HEAD_DIM + (lane << 2);
        o_tot += float4(po[0], po[1], po[2], po[3]) * w;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float4 yv = o_tot * inv_l;
    const float am = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const ulong off4 = ((ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM) >> 2;
    out_i8[off4 + lane] = char4(
        int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
    if (lane == 0u) out_sc[ulong(h) * DF_BLOCK + r] = gsc;
}

// 6e. Reduce DFlash-2 NAX Attention splits + Paired-Head I8_G256 Quantization!
//     Grid: (16, 16, 1), TG: (64, 1, 1) -> 2 simdgroups = 2 heads = 256 elements!
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_df_attn_reduce_i8_g256(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device char4* out_i8       [[buffer(3)]],
    device float* out_sc       [[buffer(4)]], // [16, DF_BLOCK=16]
    constant DfAttnNaxArgs& a  [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[2];
    const uint pair = tg.x;
    const uint r = tg.y;
    if (pair >= 16u || r >= DF_BLOCK) return;
    const uint h = (pair << 1) + sg;

    const ulong base_idx = (ulong(r) * DF_N_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base_idx + sp]);

    float l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    for (uint sp = 0u; sp < a.splits; ++sp) {
        const float pm = part_m[base_idx + sp];
        if (pm == -INFINITY) continue;
        const float w = precise::exp(pm - m_max);
        l_tot += part_l[base_idx + sp] * w;
        device const float* po = part_o + (base_idx + sp) * MG_HEAD_DIM + (lane << 2);
        o_tot += float4(po[0], po[1], po[2], po[3]) * w;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float4 yv = o_tot * inv_l;
    const float am_sg = simd_max(max(max(fabs(yv.x), fabs(yv.y)), max(fabs(yv.z), fabs(yv.w))));
    if (lane == 0u) sm_am[sg] = am_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float am = max(sm_am[0], sm_am[1]);
    const float gsc = (am > 1e-8f) ? (am / 127.0f) : 1.0f;
    const float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const ulong off4 = ((ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM) >> 2;
    out_i8[off4 + lane] = char4(
        int8_t(rint(clamp(yv.x * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.y * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.z * inv, -127.0f, 127.0f))),
        int8_t(rint(clamp(yv.w * inv, -127.0f, 127.0f))));
    if (sg == 0u && lane == 0u) out_sc[ulong(pair) * DF_BLOCK + r] = gsc;
}

// 6f. Wave 15 (MGQ4v4): Reduce DFlash-2 NAX Attention splits + Block-512 RHT + Per-Row I8 Quantization!
//     Grid: (DF_BLOCK=16, 1, 1), TG: (256, 1, 1) -> 8 simdgroups x 512 elems (4 heads/sg) = 4096!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_attn_reduce_i8_h512(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device char4* out_i8       [[buffer(3)]],
    device float* out_sc       [[buffer(4)]], // [DF_BLOCK=16]
    constant DfAttnNaxArgs& a  [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[8];
    if (r >= DF_BLOCK) return;
    const uint h = (sg << 2) + (lane >> 3);
    const uint d0 = (lane & 7u) << 4;

    const ulong base_idx = (ulong(r) * DF_N_HEADS + h) * a.splits;
    float m_max = -INFINITY;
    for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base_idx + sp]);

    float l_tot = 0.0f;
    float v[16];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) v[j] = 0.0f;

    for (uint sp = 0u; sp < a.splits; ++sp) {
        const float pm = part_m[base_idx + sp];
        if (pm == -INFINITY) continue;
        const float w = precise::exp(pm - m_max);
        l_tot += part_l[base_idx + sp] * w;
        device const float* po = part_o + (base_idx + sp) * MG_HEAD_DIM + d0;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) v[j] += po[j] * w;
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) v[j] *= inv_l;

    mg_rht512_reg(v, lane);
    float am = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    am = simd_max(am);
    if (lane == 0u) sm_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float rmax = (lane < 8u) ? sm_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    const ulong off4 = ((ulong(r) * DF_N_HEADS + h) * MG_HEAD_DIM + d0) >> 2;
    mg_store_i8x16(out_i8 + off4, v, inv);
    if (sg == 0u && lane == 0u) out_sc[r] = gsc;
}
#endif

// 7. Chunk Top-16 Pass 1 (Grid: (chunks=64, rows=15, 1), TG: (256, 1, 1))
//    Note: Meta's DFlash-2 assistant uses out_mult=1.0 and no softcap!
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_topk_p1(
    device const float* logits [[buffer(0)]],
    device float* p1_v [[buffer(1)]],
    device uint* p1_i [[buffer(2)]],
    constant DfTopkArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint win_i;
    const uint ch = tg.x;
    const uint r = tg.y;
    if (ch >= a.chunks || r >= a.rows) return;

    const uint chunk_sz = (a.vocab + a.chunks - 1u) / a.chunks;
    const uint v_lo = ch * chunk_sz;
    const uint v_hi = min(v_lo + chunk_sz, a.vocab);
    device const float* row = logits + ulong(r) * a.vocab;

    float lv[16];
    uint li[16];
    uint cnt = 0u;
    for (uint v = v_lo + tid; v < v_hi && cnt < 16u; v += 256u) {
        lv[cnt] = row[v];
        li[cnt] = v;
        cnt++;
    }

    const ulong out_base = (ulong(r) * a.chunks + ch) * DF_TOPK_K;
    for (uint m = 0u; m < DF_TOPK_K; ++m) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bp = 0u;
        for (uint c = 0u; c < cnt; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint gi = simd_min(v == gm ? id : 0xffffffffu);
            if (lane == 0u) {
                win_i = gi;
                p1_v[out_base + m] = gm;
                p1_i[out_base + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == win_i) lv[bp] = -INFINITY;
    }
}

// 7b. Wave 20: Single-Dispatch Batched BF16 Top-16 Pass 1 (2x less DRAM than FP32: -414 MB on C=32!)
//     Handles both C=1 (stride_rows=0 -> contiguous rows 0..14) and batched K slots (stride_rows=1 -> row s*16+(r+1))!
//     Grid: (chunks=64, K*15, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_topk_p1_bf16(
    device const bfloat* logits [[buffer(0)]],
    device float* p1_v [[buffer(1)]],
    device uint* p1_i [[buffer(2)]],
    constant DfTopkArgs& a [[buffer(3)]], // rows = K*15, chunks = 64 | (batched_skip_row0 << 16)
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint win_i;
    const uint nchunks = a.chunks & 0xFFFFu;
    const bool skip_r0 = ((a.chunks >> 16) != 0u);
    const uint ch = tg.x;
    const uint r = tg.y;
    if (ch >= nchunks || r >= a.rows) return;

    const uint src_r = skip_r0 ? ((r / 15u) * 16u + (r % 15u) + 1u) : r;
    const uint chunk_sz = (a.vocab + nchunks - 1u) / nchunks;
    const uint v_lo = ch * chunk_sz;
    const uint v_hi = min(v_lo + chunk_sz, a.vocab);
    device const bfloat* row = logits + ulong(src_r) * a.vocab;

    float lv[16];
    uint li[16];
    uint cnt = 0u;
    for (uint v = v_lo + tid; v < v_hi && cnt < 16u; v += 256u) {
        lv[cnt] = float(row[v]);
        li[cnt] = v;
        cnt++;
    }

    const ulong out_base = (ulong(r) * nchunks + ch) * DF_TOPK_K;
    for (uint m = 0u; m < DF_TOPK_K; ++m) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bp = 0u;
        for (uint c = 0u; c < cnt; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint gi = simd_min(v == gm ? id : 0xffffffffu);
            if (lane == 0u) {
                win_i = gi;
                p1_v[out_base + m] = gm;
                p1_i[out_base + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == win_i) lv[bp] = -INFINITY;
    }
}

// 8. Merge Chunk Top-16 -> Exact Row Top-16 (Grid: (rows=15, 1, 1), TG: (256, 1, 1))
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_topk_p2(
    device const float* vin [[buffer(0)]],
    device const uint* iin [[buffer(1)]],
    device float* vout [[buffer(2)]],
    device uint* iout [[buffer(3)]],
    constant DfTopkArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint win_i;
    if (r >= a.rows) return;
    const uint n = a.chunks * DF_TOPK_K; // 1024
    const ulong base = ulong(r) * n;

    float lv[4];
    uint li[4];
    uint cnt = 0u;
    for (uint idx = tid; idx < n && cnt < 4u; idx += 256u) {
        lv[cnt] = vin[base + idx];
        li[cnt] = iin[base + idx];
        cnt++;
    }
    for (uint m = 0u; m < DF_TOPK_K; ++m) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bp = 0u;
        for (uint c = 0u; c < cnt; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint gi = simd_min(v == gm ? id : 0xffffffffu);
            if (lane == 0u) {
                win_i = gi;
                vout[ulong(r) * DF_TOPK_K + m] = gm;
                iout[ulong(r) * DF_TOPK_K + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == win_i) lv[bp] = -INFINITY;
    }
}

// 9. CandidateSelector greedy walk -> 15 draft tokens in out_drafts[0..14]
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_walk(
    device const float* uv [[buffer(0)]],
    device const uint* ui [[buffer(1)]],
    device const bfloat* sg_h [[buffer(2)]],
    device const bfloat* pred_cb [[buffer(3)]],
    device const bfloat* succ_cb [[buffer(4)]],
    device uint* out_drafts [[buffer(5)]],
    constant DfWalkArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ah_tg[256];
    threadgroup float scores[16];
    threadgroup uint prev;

    if (tid == 0u) prev = a.anchor_tok;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = 0u; e < a.slots; ++e) {
        ah_tg[tid] = float(bfloat(float(pred_cb[ulong(prev) * 256u + tid]) * float(sg_h[ulong(e) * 256u + tid])));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong row_off = ulong(e) * DF_TOPK_K;
        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < 2u; ++ci) {
            const uint c = sg * 2u + ci;
            const uint cand = min(ui[row_off + c], a.vocab - 1u);
            device const bfloat* brow = succ_cb + ulong(cand) * 256u + lane * 8u;
            const float4 b0 = mg_load_bf16x4(brow);
            const float4 b1 = mg_load_bf16x4(brow + 4u);
            const float4 a0 = float4(ah_tg[lane*8u], ah_tg[lane*8u+1u], ah_tg[lane*8u+2u], ah_tg[lane*8u+3u]);
            const float4 a1 = float4(ah_tg[lane*8u+4u], ah_tg[lane*8u+5u], ah_tg[lane*8u+6u], ah_tg[lane*8u+7u]);
            const float pair = simd_sum(dot(a0, b0) + dot(a1, b1));
            if (lane == 0u) scores[c] = uv[row_off + c] + pair;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const bool valid = (lane < DF_TOPK_K) && (ui[row_off + lane] < a.vocab);
            const float s = valid ? scores[lane] : -INFINITY;
            const float best = simd_max(s);
            const uint bi = simd_min((valid && s == best) ? lane : 0xffffffffu);
            if (lane == 0u) {
                prev = ui[row_off + bi];
                out_drafts[e] = prev;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 10. FUSED Split-K LM_head_draft Reduce + Chunk Top-16 Pass 1!
//     Eliminates 12.9 MB df_logits write + 12.9 MB df_logits read + 1 barrier on EVERY Draft CB!
//     Grid: (chunks=64, rows=15, 1), TG: (256, 1, 1)
struct DfSkTopkArgs {
    uint vocab;
    uint rows;      // 15 (draft slots 0..14)
    uint chunks;    // 64
    uint split_k;   // 2
    uint M_stride;  // 16 (padded rows in buf_sk_part)
};

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_sk_reduce_topk_p1(
    device const float* partial [[buffer(0)]], // [SK, 16, vocab]
    device float* p1_v [[buffer(1)]],
    device uint* p1_i [[buffer(2)]],
    constant DfSkTopkArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup uint win_i;
    const uint ch = tg.x;
    const uint r = tg.y;
    if (ch >= a.chunks || r >= a.rows) return;

    const uint chunk_sz = (a.vocab + a.chunks - 1u) / a.chunks;
    const uint v_lo = ch * chunk_sz;
    const uint v_hi = min(v_lo + chunk_sz, a.vocab);
    const ulong sp_stride = ulong(a.M_stride) * a.vocab;
    const ulong row_base  = ulong(r) * a.vocab;

    float lv[16];
    uint li[16];
    uint cnt = 0u;
    for (uint v = v_lo + tid; v < v_hi && cnt < 16u; v += 256u) {
        float acc = 0.0f;
        for (uint sp = 0u; sp < a.split_k; ++sp) {
            acc += partial[ulong(sp) * sp_stride + row_base + v];
        }
        lv[cnt] = acc;
        li[cnt] = v;
        cnt++;
    }

    const ulong out_base = (ulong(r) * a.chunks + ch) * DF_TOPK_K;
    for (uint m = 0u; m < DF_TOPK_K; ++m) {
        float bv = -INFINITY;
        uint bi = 0xffffffffu;
        uint bp = 0u;
        for (uint c = 0u; c < cnt; ++c) {
            if (lv[c] > bv || (lv[c] == bv && li[c] < bi)) { bv = lv[c]; bi = li[c]; bp = c; }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min(bv == sm ? bi : 0xffffffffu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint id = (lane < 8u) ? sg_i[lane] : 0xffffffffu;
            const float gm = simd_max(v);
            const uint gi = simd_min(v == gm ? id : 0xffffffffu);
            if (lane == 0u) {
                win_i = gi;
                p1_v[out_base + m] = gm;
                p1_i[out_base + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == win_i) lv[bp] = -INFINITY;
    }
}

// 11. GPU Hybrid 3-Tier Adaptive 15-Node Tree Builder:
//     - High-confidence code (T=1.0 E_chain >= 6.0): full depth-15 greedy chain (316+ tok/s code!)
//     - Medium-confidence reasoning+code (4.2 <= E_chain < 6.0): depth-13 backbone + 2 top alt branches (183+ tok/s!)
//     - High-entropy free-form prose (E_chain < 4.2): calibrated T=2.0 Best-First branching tree (+16-27% prose!)
//     Grid: (1, 1, 1), TG: (256, 1, 1) (~0.04 ms!)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_df_tree_build(
    device const float* uv [[buffer(0)]],
    device const uint* ui [[buffer(1)]],
    device const bfloat* sg_h [[buffer(2)]],
    device const bfloat* pred_cb [[buffer(3)]],
    device const bfloat* succ_cb [[buffer(4)]],
    device MgTreeOut* out_tree [[buffer(5)]],
    constant DfWalkArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint K_BR = 8u;
    const uint raw_mn = a.max_nodes & 0xFFFFu;
    const bool always_wide = ((raw_mn & 0x100u) != 0u);
    const uint mn_val = raw_mn & 0xFFu;
    const uint max_n = (mn_val == 64u) ? 64u : ((mn_val == 32u) ? 32u : 16u);
    const float sample_t = float(a.max_nodes >> 16) * 0.01f;
    const uint n_slots = a.slots & 0xFFu;
    const float ovr_inv_t = float((a.slots >> 8) & 0xFFu) * 0.01f;

    threadgroup float ah_tg[256];
    threadgroup float scores[16];
    threadgroup float logps[16];

    threadgroup uint  c_tok[15];
    threadgroup uint  c_alt[15];
    threadgroup float c_p1[15];
    threadgroup float c_p2[15];
    threadgroup uint  g_prev;
    threadgroup uint  n_out;
    threadgroup uint  use_branch_tree;
    threadgroup float branch_inv_t;

    threadgroup uint   t_tok[64];
    threadgroup uint   t_par[64];
    threadgroup uint   t_dep[64];
    threadgroup ulong  t_mask[64];
    threadgroup float  t_logp[64];
    threadgroup float  f_lp[63 * K_BR];
    threadgroup uint   f_id[63 * K_BR];
    threadgroup uint   cur_node;
    threadgroup uint   cur_slot;
    threadgroup uint   cur_tok;
    threadgroup float  cur_base_lp;

    if (tid == 0u) {
        g_prev = a.anchor_tok;
        use_branch_tree = 0u;
        n_out = 16u;
        branch_inv_t = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Wave 20: In always_wide mode (C=1 32/64-node tree), skip the 15 serial Phase-1 DRAM rounds completely!
    // Estimate e_chain in 1 parallel step from uv[0..14][0..15] (0 serial gathers -> -0.25 ms/step!)
    if (always_wide) {
        if (tid < n_slots) {
            const ulong ro = ulong(tid) * DF_TOPK_K;
            float mx = -INFINITY;
            for (uint c = 0u; c < 16u; ++c) mx = max(mx, uv[ro + c]);
            float se = 0.0f;
            for (uint c = 0u; c < 16u; ++c) se += (uv[ro + c] > -1e20f) ? precise::exp(uv[ro + c] - mx) : 0.0f;
            c_p1[tid] = precise::exp(uv[ro] - mx) / max(se, 1e-12f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float e_chain = 0.0f, cum = 1.0f;
            for (uint e = 0u; e < n_slots; ++e) { cum *= c_p1[e]; e_chain += cum; }
            n_out = max_n;
            use_branch_tree = 1u;
            if (ovr_inv_t > 0.0f) {
                branch_inv_t = ovr_inv_t;
            } else if (sample_t > 0.0f) {
                branch_inv_t = 1.0f / max(sample_t, 0.5f);
            } else if (max_n <= 16u) {
                branch_inv_t = 1.10f;
            } else if (e_chain >= 3.0f) {
                branch_inv_t = 0.80f;
            } else {
                branch_inv_t = 0.55f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
    // Phase 1: Evaluate greedy chain (e = 0..14) at natural T=1.0 to classify code vs prose
    for (uint e = 0u; e < n_slots; ++e) {
        ah_tg[tid] = float(bfloat(float(pred_cb[ulong(g_prev) * 256u + tid]) * float(sg_h[ulong(e) * 256u + tid])));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong row_off = ulong(e) * DF_TOPK_K;
        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < 2u; ++ci) {
            const uint c = sg * 2u + ci;
            const uint cand = min(ui[row_off + c], a.vocab - 1u);
            device const bfloat* brow = succ_cb + ulong(cand) * 256u + lane * 8u;
            const float4 b0 = mg_load_bf16x4(brow);
            const float4 b1 = mg_load_bf16x4(brow + 4u);
            const float4 a0 = float4(ah_tg[lane*8u], ah_tg[lane*8u+1u], ah_tg[lane*8u+2u], ah_tg[lane*8u+3u]);
            const float4 a1 = float4(ah_tg[lane*8u+4u], ah_tg[lane*8u+5u], ah_tg[lane*8u+6u], ah_tg[lane*8u+7u]);
            const float pair = simd_sum(dot(a0, b0) + dot(a1, b1));
            if (lane == 0u) scores[c] = (ui[row_off + c] < a.vocab) ? (uv[row_off + c] + pair) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float mx = -INFINITY;
            uint b1 = 0u, b2 = 1u;
            float s1 = -INFINITY, s2 = -INFINITY;
            for (uint c = 0u; c < 16u; ++c) {
                float sc = scores[c];
                mx = max(mx, sc);
                if (sc > s1) { s2 = s1; b2 = b1; s1 = sc; b1 = c; }
                else if (sc > s2) { s2 = sc; b2 = c; }
            }
            float sum_e = 0.0f;
            for (uint c = 0u; c < 16u; ++c) sum_e += (scores[c] > -1e20f) ? precise::exp(scores[c] - mx) : 0.0f;
            float inv_s = 1.0f / max(sum_e, 1e-12f);
            c_tok[e] = ui[row_off + b1];
            c_alt[e] = ui[row_off + b2];
            c_p1[e]  = precise::exp(s1 - mx) * inv_s;
            c_p2[e]  = (s2 > -1e20f) ? (precise::exp(s2 - mx) * inv_s) : 0.0f;
            g_prev = c_tok[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float e_chain = 0.0f;
        float cum = 1.0f;
        for (uint e = 0u; e < n_slots; ++e) {
            cum *= c_p1[e];
            e_chain += cum;
        }
        if (sample_t > 0.0f) {
            // Exact sampling mode: build optimal Best-First branching tree matched to sampling temperature T!
            // Keep greedy chain only when near-deterministic (e_chain >= 10.0)
            if (e_chain >= 10.0f) {
                t_tok[0] = a.anchor_tok; t_par[0] = 0xffffffffu; t_dep[0] = 0u; t_mask[0] = 1ul;
                for (uint k = 1u; k < 16u; ++k) {
                    t_tok[k] = c_tok[k - 1u]; t_par[k] = k - 1u; t_dep[k] = k; t_mask[k] = (1ul << (k + 1u)) - 1ul;
                }
                n_out = 16u;
                use_branch_tree = 0u;
            } else {
                n_out = (e_chain < 2.5f) ? max_n : 16u;
                branch_inv_t = 1.0f / max(sample_t, 0.5f);
                use_branch_tree = 1u;
            }
        } else if (e_chain >= 6.0f) {
            // Tier 1: High-confidence code -> full depth-15 greedy chain
            t_tok[0] = a.anchor_tok; t_par[0] = 0xffffffffu; t_dep[0] = 0u; t_mask[0] = 1ul;
            for (uint k = 1u; k < 16u; ++k) {
                t_tok[k] = c_tok[k - 1u];
                t_par[k] = k - 1u;
                t_dep[k] = k;
                t_mask[k] = (1ul << (k + 1u)) - 1ul;
            }
            n_out = 16u;
            use_branch_tree = 0u;
        } else if (e_chain >= 4.2f) {
            // Tier 2: Medium-confidence reasoning+code -> depth-13 backbone + 2 top alt branches
            t_tok[0] = a.anchor_tok; t_par[0] = 0xffffffffu; t_dep[0] = 0u; t_mask[0] = 1ul;
            for (uint k = 1u; k <= 13u; ++k) {
                t_tok[k] = c_tok[k - 1u];
                t_par[k] = k - 1u;
                t_dep[k] = k;
                t_mask[k] = (1ul << (k + 1u)) - 1ul;
            }
            float best1 = -1.0f, best2 = -1.0f;
            uint pos1 = 0u, pos2 = 1u;
            float pre = 1.0f;
            for (uint e = 0u; e < 13u; ++e) {
                float val = pre * c_p2[e];
                if (val > best1) { best2 = best1; pos2 = pos1; best1 = val; pos1 = e; }
                else if (val > best2) { best2 = val; pos2 = e; }
                pre *= c_p1[e];
            }
            t_tok[14] = c_alt[pos1]; t_par[14] = pos1; t_dep[14] = pos1 + 1u; t_mask[14] = t_mask[pos1] | (1ul << 14u);
            t_tok[15] = c_alt[pos2]; t_par[15] = pos2; t_dep[15] = pos2 + 1u; t_mask[15] = t_mask[pos2] | (1ul << 15u);
            n_out = 16u;
            use_branch_tree = 0u;
        } else {
            // Tier 3: Medium-entropy reasoning (T=1.0, 16 nodes) vs High-Entropy Free-Form Prose (T=1.8, up to max_n=32 nodes!)
            n_out = (e_chain < 2.5f) ? max_n : 16u;
            branch_inv_t = (e_chain < 2.5f) ? 0.5556f : 1.0f;
            use_branch_tree = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (use_branch_tree != 0u) {
        const float inv_t = branch_inv_t;
        const uint lim_f = (n_out - 1u) * K_BR;
        for (uint i = tid; i < lim_f; i += 256u) {
            f_lp[i] = -INFINITY;
            f_id[i] = 0u;
        }
        if (tid == 0u) {
            t_tok[0] = a.anchor_tok;
            t_par[0] = 0xffffffffu;
            t_dep[0] = 0u;
            t_mask[0] = 1ul;
            t_logp[0] = 0.0f;
            cur_node = 0u;
            cur_slot = 0u;
            cur_tok = a.anchor_tok;
            cur_base_lp = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float sg_best_lp[8];
        threadgroup uint  sg_best_idx[8];
        for (uint step = 0u; step < n_out; ++step) {
            if (step > 0u) {
                const uint lim = min(step * K_BR, lim_f);
                float lv = -INFINITY;
                uint  li = 0xffffffffu;
                for (uint i = tid; i < lim; i += 256u) {
                    const float v = f_lp[i];
                    if (v > lv) { lv = v; li = i; }
                }
                const float sm = simd_max(lv);
                const uint  si = simd_min((lv == sm) ? li : 0xffffffffu);
                if (lane == 0u) { sg_best_lp[sg] = sm; sg_best_idx[sg] = si; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const float v = (lane < 8u) ? sg_best_lp[lane] : -INFINITY;
                    const uint  id = (lane < 8u) ? sg_best_idx[lane] : 0xffffffffu;
                    const float gm = simd_max(v);
                    const uint  gi = simd_min((v == gm) ? id : 0xffffffffu);
                    if (lane == 0u) {
                        const uint p = gi / K_BR;
                        const uint tok = f_id[gi];
                        f_lp[gi] = -INFINITY;

                        t_tok[step]  = tok;
                        t_par[step]  = p;
                        t_dep[step]  = t_dep[p] + 1u;
                        t_mask[step] = t_mask[p] | (1ul << step);
                        t_logp[step] = gm;

                        cur_node    = step;
                        cur_slot    = t_dep[step];
                        cur_tok     = tok;
                        cur_base_lp = gm;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (step == (n_out - 1u) || cur_slot >= n_slots) continue;
            }

            const uint e = cur_slot;
            ah_tg[tid] = float(bfloat(float(pred_cb[ulong(cur_tok) * 256u + tid]) * float(sg_h[ulong(e) * 256u + tid])));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong row_off = ulong(e) * DF_TOPK_K;
            #pragma clang loop unroll(full)
            for (uint ci = 0u; ci < 2u; ++ci) {
                const uint c = sg * 2u + ci;
                const uint cand = min(ui[row_off + c], a.vocab - 1u);
                device const bfloat* brow = succ_cb + ulong(cand) * 256u + lane * 8u;
                const float4 b0 = mg_load_bf16x4(brow);
                const float4 b1 = mg_load_bf16x4(brow + 4u);
                const float4 a0 = float4(ah_tg[lane*8u], ah_tg[lane*8u+1u], ah_tg[lane*8u+2u], ah_tg[lane*8u+3u]);
                const float4 a1 = float4(ah_tg[lane*8u+4u], ah_tg[lane*8u+5u], ah_tg[lane*8u+6u], ah_tg[lane*8u+7u]);
                const float pair = simd_sum(dot(a0, b0) + dot(a1, b1));
                if (lane == 0u) scores[c] = (ui[row_off + c] < a.vocab) ? (uv[row_off + c] + pair) : -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                float mx = -INFINITY;
                for (uint c = 0u; c < 16u; ++c) mx = max(mx, scores[c]);
                float sum_e = 0.0f;
                for (uint c = 0u; c < 16u; ++c) {
                    sum_e += (scores[c] > -1e20f) ? precise::exp((scores[c] - mx) * inv_t) : 0.0f;
                }
                const float lse_shift = log(max(sum_e, 1e-12f));
                for (uint c = 0u; c < 16u; ++c) {
                    logps[c] = (scores[c] > -1e20f) ? (cur_base_lp + (scores[c] - mx) * inv_t - lse_shift) : -INFINITY;
                }
                for (uint k = 0u; k < K_BR; ++k) {
                    float bv = -INFINITY;
                    uint bc = 0u;
                    for (uint c = 0u; c < 16u; ++c) {
                        if (logps[c] > bv) { bv = logps[c]; bc = c; }
                    }
                    f_lp[cur_node * K_BR + k] = bv;
                    f_id[cur_node * K_BR + k] = ui[row_off + bc];
                    logps[bc] = -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) out_tree->n_nodes = n_out;
    if (tid < n_out) {
        out_tree->tokens[tid]   = t_tok[tid];
        out_tree->parent[tid]   = t_par[tid];
        out_tree->depth[tid]    = t_dep[tid];
        out_tree->anc_mask[tid] = t_mask[tid];
    }
}

// 12. Compact winning tree rows inside df_taps [16, 5 * MG_HIDDEN] in-place (win_rows[i] >= i)
//     Grid: ((5*MG_HIDDEN/4 + 255) / 256, 1, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_compact_df_taps(
    device uint2* taps4 [[buffer(0)]], // [16, (5*MG_HIDDEN)/4]
    constant MgCompactArgs& a [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    constexpr uint stride4 = (5u * MG_HIDDEN) >> 2; // 8320
    if (gid >= stride4) return;
    for (uint i = 0u; i < a.n_commit; ++i) {
        const uint src_r = a.win_rows[i];
        if (src_r != i) {
            taps4[ulong(i) * stride4 + gid] = taps4[ulong(src_r) * stride4 + gid];
        }
    }
}

// 13. Gather winning tap rows from up to 32 concurrent slots into a single dense [tot_rows, 5*MG_HIDDEN] buffer
//     so df_fc + hidden_norm + 5x K/V execute in ONE batched pass!
struct DfGatherArgs {
    uint tot_rows;
    uint src_row[512]; // global source row index inside df_taps [C*16, 5*MG_HIDDEN]
};

[[kernel, max_total_threads_per_threadgroup(256)]]
void mg_gather_df_taps(
    device const uint2* src_taps4 [[buffer(0)]],
    device uint2* dst_taps4       [[buffer(1)]],
    constant DfGatherArgs& a      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint stride4 = (5u * MG_HIDDEN) >> 2; // 8320
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= stride4 || r >= a.tot_rows) return;
    dst_taps4[ulong(r) * stride4 + c] = src_taps4[ulong(a.src_row[r]) * stride4 + c];
}

// 14. Wave 13 + Wave 23B: FUSED Split-K Reduce(Q/K/V or K/V) + QK-Norm + RoPE + Ring KV write for DFlash-2!
//     a.mode packs: bit 0 = mode (0=ctx K/V only, 1=draft Q+K+V), bits 8..15 = sk, bits 16..23 = M_stride (0 -> a.rows)
[[kernel, max_total_threads_per_threadgroup(64)]]
void mg_sk_reduce_df_qk_norm_rope_kv(
    device const float* part_q [[buffer(0)]],
    device const float* part_k [[buffer(1)]],
    device const float* part_v [[buffer(2)]],
    device bfloat* q_out       [[buffer(3)]],
    device const bfloat* qw    [[buffer(4)]],
    device const bfloat* kw    [[buffer(5)]],
    device bfloat* k_cache     [[buffer(6)]],
    device bfloat* v_cache     [[buffer(7)]],
    constant DfQkRopeArgs& a   [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[2];
    const uint unit = tg.x;
    const uint r = tg.y;
    const uint half_d = MG_HEAD_DIM >> 1;
    if (r >= a.rows || tid >= half_d) return;

    const bool mode1 = ((a.mode & 1u) != 0u);
    const uint sk = max(1u, (a.mode >> 8) & 0xFFu);
    const uint ms_raw = (a.mode >> 16) & 0xFFu;
    const uint m_stride = (ms_raw != 0u) ? ms_raw : a.rows;
    const bool is_q = mode1 && (unit < DF_N_HEADS);
    const uint head = mode1 ? (is_q ? unit : (unit - DF_N_HEADS)) : unit;
    if (is_q && head >= DF_N_HEADS) return;
    if (!is_q && head >= DF_N_KV) return;
    const uint pos = a.pos0 + r;

    float x0, x1;
    if (is_q) {
        const ulong q_stride = ulong(m_stride) * (DF_N_HEADS * MG_HEAD_DIM);
        const ulong base = (ulong(r) * DF_N_HEADS + head) * MG_HEAD_DIM;
        float s0 = part_q[base + tid];
        float s1 = part_q[base + tid + half_d];
        for (uint sp = 1u; sp < sk; ++sp) {
            s0 += part_q[ulong(sp) * q_stride + base + tid];
            s1 += part_q[ulong(sp) * q_stride + base + tid + half_d];
        }
        x0 = float(bfloat(s0));
        x1 = float(bfloat(s1));
    } else {
        const ulong kv_stride = ulong(m_stride) * DF_KV_DIM;
        const ulong base = (ulong(r) * DF_N_KV + head) * MG_HEAD_DIM;
        float s0 = part_k[base + tid];
        float s1 = part_k[base + tid + half_d];
        for (uint sp = 1u; sp < sk; ++sp) {
            s0 += part_k[ulong(sp) * kv_stride + base + tid];
            s1 += part_k[ulong(sp) * kv_stride + base + tid + half_d];
        }
        x0 = float(bfloat(s0));
        x1 = float(bfloat(s1));
    }

    float ss = simd_sum(x0 * x0 + x1 * x1);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = rsqrt((part[0] + part[1]) / float(MG_HEAD_DIM) + MG_RMS_EPS);

    device const bfloat* w = is_q ? qw : kw;
    const float y0 = float(bfloat(float(w[tid]) * float(bfloat(x0 * rstd))));
    const float y1 = float(bfloat(float(w[tid + half_d]) * float(bfloat(x1 * rstd))));

    const float inv_freq = exp2((-float(2u * tid) / float(MG_HEAD_DIM)) * log2(MG_ROPE_THETA));
    const float ang = float(pos) * inv_freq;
    const float c = precise::cos(ang);
    const float s = precise::sin(ang);
    const float ry0 = y0 * c - y1 * s;
    const float ry1 = y1 * c + y0 * s;

    if (is_q) {
        device bfloat* qp = q_out + (ulong(r) * DF_N_HEADS + head) * MG_HEAD_DIM;
        qp[tid] = bfloat(ry0);
        qp[tid + half_d] = bfloat(ry1);
    } else {
        const uint cpos = pos & DF_RING_MASK;
        const ulong dst_off = (ulong(cpos) * DF_N_KV + head) * MG_HEAD_DIM;
        k_cache[dst_off + tid] = bfloat(ry0);
        k_cache[dst_off + tid + half_d] = bfloat(ry1);

        const ulong kv_stride = ulong(m_stride) * DF_KV_DIM;
        const ulong base = (ulong(r) * DF_N_KV + head) * MG_HEAD_DIM;
        float v0 = part_v[base + tid];
        float v1 = part_v[base + tid + half_d];
        for (uint sp = 1u; sp < sk; ++sp) {
            v0 += part_v[ulong(sp) * kv_stride + base + tid];
            v1 += part_v[ulong(sp) * kv_stride + base + tid + half_d];
        }
        v_cache[dst_off + tid] = bfloat(v0);
        v_cache[dst_off + tid + half_d] = bfloat(v1);
    }
}

// 15. Wave 13: FUSED Split-K Reduce(o_proj / mlp_down) + Side-1 Conv Finish + Residual Add!
//     Eliminates 10 sk_reduce_bf16 dispatches + 10 MTLBarriers + df_o DRAM round-trip!
[[kernel]]
void mg_sk_reduce_df_conv_finish_add(
    device bfloat* res         [[buffer(0)]],
    device const float* part   [[buffer(1)]], // [SK, DF_BLOCK, MG_HIDDEN]
    device const bfloat* dyn   [[buffer(2)]],
    device const bfloat* base  [[buffer(3)]],
    constant uint& sk          [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint ch = gid.x;
    const uint r = gid.y;
    if (ch >= MG_HIDDEN || r >= DF_BLOCK) return;
    const uint g = ch / DF_CONV_G;
    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM + DF_CONV_K * DF_GROUPS;
    device const bfloat* bs = base + ulong(DF_CONV_K) * MG_HIDDEN;
    const ulong sp_stride = ulong(DF_BLOCK) * MG_HIDDEN;

    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < DF_CONV_K; ++t) {
        if (r < t) break;
        const ulong off = ulong(r - t) * MG_HIDDEN + ch;
        float s = part[off];
        for (uint sp = 1u; sp < sk; ++sp) s += part[ulong(sp) * sp_stride + off];
        const float uv = float(bfloat(s));
        const float bv = float(bs[ulong(t) * MG_HIDDEN + ch]);
        const float dv = float(dr[t * DF_GROUPS + g]);
        acc += (bv + dv) * uv;
    }
    res[ulong(r) * MG_HIDDEN + ch] = bfloat(float(res[ulong(r) * MG_HIDDEN + ch]) + acc);
}

// 16. Wave 23B: FUSED Split-K Reduce(df_fc) + Plain RMSNorm(df_hidden_norm) + RHT-512 I8 Quant!
//     Grid: (rows, 1, 1), TG: (416, 1, 1) -> 13 SG x 512 = 6656 exact!
[[kernel, max_total_threads_per_threadgroup(416)]]
void mg_sk_reduce_df_fc_norm_i8_h512(
    device const float4* partial [[buffer(0)]], // [sk, M_stride, 6656/4]
    device const bfloat* w_norm  [[buffer(1)]],
    device char4* y_i8           [[buffer(2)]],
    device float* y_sc           [[buffer(3)]],
    constant uint4& a            [[buffer(4)]], // x=rows, y=M_stride, z=sk, w=D(6656)
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_ss[16];
    threadgroup float part_am[16];
    if (r >= a.x) return;
    const uint nblk = a.w >> 9; // 13
    const uint D4 = a.w >> 2;
    const ulong stride4 = ulong(a.y) * D4;
    const ulong r_off4  = ulong(r) * D4;
    const uint base = (sg << 9) + (lane << 4);
    const uint base4 = (sg << 7) + (lane << 2);

    float v[16];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        float4 s4 = partial[r_off4 + base4 + k];
        for (uint sp = 1u; sp < a.z; ++sp) s4 += partial[ulong(sp) * stride4 + r_off4 + base4 + k];
        const float4 u4 = float4(float(bfloat(s4.x)), float(bfloat(s4.y)), float(bfloat(s4.z)), float(bfloat(s4.w)));
        v[k*4u+0u] = u4.x; v[k*4u+1u] = u4.y; v[k*4u+2u] = u4.z; v[k*4u+3u] = u4.w;
        ss += dot(u4, u4);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < nblk) ? part_ss[lane] : 0.0f;
    tot = simd_sum(tot);
    const float rstd = rsqrt(tot / float(a.w) + MG_RMS_EPS);

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 w4 = mg_load_bf16x4(w_norm + base + (k << 2));
        v[k*4u+0u] *= rstd * w4.x;
        v[k*4u+1u] *= rstd * w4.y;
        v[k*4u+2u] *= rstd * w4.z;
        v[k*4u+3u] *= rstd * w4.w;
    }
    mg_rht512_reg(v, lane);
    float am = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    mg_store_i8x16(y_i8 + r_off4 + base4, v, inv);
}

// 17. Wave 23B: FUSED Split-K Reduce(aconv_proj/mconv_proj) + df_dyn write + Side-0 Conv Prep + RHT-512 I8!
//     Grid: (M_tot, 1, 1), TG: (416, 1, 1) -> thread tid=sg*32+lane (0..415) owns EXACTLY 1 conv group cg=tid (16 ch)!
//     Eliminates 10 sk_reduce_bf16 dispatches + 10 MTLBarriers + 10 df_dyn DRAM reads per step!
[[kernel, max_total_threads_per_threadgroup(416)]]
void mg_sk_df_conv_prep_i8_h512(
    device const bfloat* x        [[buffer(0)]],
    device const float* part_dyn  [[buffer(1)]], // [sk, M_tot, 1664]
    device const bfloat* base     [[buffer(2)]],
    device bfloat* dyn_out        [[buffer(3)]], // [M_tot, 1664] (for conv_finish side-1!)
    device char4* y_i8            [[buffer(4)]],
    device float* y_sc            [[buffer(5)]],
    constant uint2& a             [[buffer(6)]], // x=M_tot, y=sk
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sm_am[16];
    if (r >= a.x) return;
    const uint nblk = MG_HIDDEN >> 9; // 13
    const uint cg = sg * 32u + lane;  // 0..415 = exact DF_GROUPS!
    const uint r_in = r & 15u;
    const ulong sp_stride = ulong(a.x) * DF_DYN_DIM;
    const ulong dr_base   = ulong(r) * DF_DYN_DIM;

    float d_val[4];
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        const ulong off = dr_base + q * DF_GROUPS + cg;
        float s = part_dyn[off];
        for (uint sp = 1u; sp < a.y; ++sp) s += part_dyn[ulong(sp) * sp_stride + off];
        const bfloat bf = bfloat(s);
        dyn_out[off] = bf;
        d_val[q] = float(bf);
    }

    const uint ch0 = (sg << 9) + (lane << 4);
    const ulong r_off = ulong(r) * MG_HIDDEN + ch0;
    const ulong rm1_off = ulong(r - 1u) * MG_HIDDEN + ch0;
    float v[16];
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint c4 = k << 2;
        float4 a4 = (mg_load_bf16x4(base + ch0 + c4) + d_val[0]) * mg_load_bf16x4(x + r_off + c4);
        if (r_in >= 1u) {
            a4 += (mg_load_bf16x4(base + MG_HIDDEN + ch0 + c4) + d_val[1]) * mg_load_bf16x4(x + rm1_off + c4);
        }
        v[c4+0u] = a4.x; v[c4+1u] = a4.y; v[c4+2u] = a4.z; v[c4+3u] = a4.w;
    }
    mg_rht512_reg(v, lane);
    float am = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    am = simd_max(am);
    if (lane == 0u) sm_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? sm_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    mg_store_i8x16(y_i8 + ulong(r) * (MG_HIDDEN >> 2) + (sg << 7) + (lane << 2), v, inv);
}

// 18. Wave 23B: FUSED Split-K Reduce(o_proj/mlp_down) + Side-1 Conv Finish + Residual Add + Next Plain RMSNorm + Dual BF16/RHT-512 I8!
//     Vectorized float4 / uint2 loads (4x fewer memory transactions!).
//     Grid: (16, 1, 1), TG: (416, 1, 1) -> thread tid=sg*32+lane (0..415) owns exact group cg=tid (16 ch)!
[[kernel, max_total_threads_per_threadgroup(416)]]
void mg_sk_df_conv_finish_norm_i8_h512(
    device bfloat* res           [[buffer(0)]], // df_x [16, 6656]
    device const float4* part4   [[buffer(1)]], // [sk, 16, 6656/4]
    device const bfloat* dyn     [[buffer(2)]], // df_dyn [16, 1664]
    device const bfloat* base    [[buffer(3)]], // aconv_base or mconv_base
    device const bfloat* w_norm  [[buffer(4)]], // next plain RMSNorm weight
    device uint2* y_bf16         [[buffer(5)]], // df_h [16, 6656/4] (used when flags & 1)
    device char4* y_i8           [[buffer(6)]], // df_c16 or df_h [16, 6656/4]
    device float* y_sc           [[buffer(7)]], // buf_act_sc [16]
    constant uint2& a            [[buffer(8)]], // x=sk, y=flags (bit0=write_bf16, bit1=shift_row1_for_lm)
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_ss[16];
    threadgroup float part_am[16];
    if (r >= DF_BLOCK) return;
    const uint nblk = MG_HIDDEN >> 9; // 13
    const uint D4 = MG_HIDDEN >> 2;
    const uint cg = sg * 32u + lane;  // 0..415
    const uint ch0 = (sg << 9) + (lane << 4);
    const uint base4 = (sg << 7) + (lane << 2);
    const ulong sp_stride4 = ulong(DF_BLOCK) * D4;
    const ulong r_off4 = ulong(r) * D4 + base4;
    const ulong rm1_off4 = ulong(r - 1u) * D4 + base4;
    device uint2* res4 = reinterpret_cast<device uint2*>(res);
    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM + DF_CONV_K * DF_GROUPS;
    device const bfloat* bs = base + ulong(DF_CONV_K) * MG_HIDDEN;
    const float d0 = float(dr[cg]);
    const float d1 = float(dr[DF_GROUPS + cg]);
    const bool write_bf16 = ((a.y & 1u) != 0u);
    const bool shift_r1   = ((a.y & 2u) != 0u);

    float v[16];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint c4 = k << 2;
        float4 s0 = part4[r_off4 + k];
        for (uint sp = 1u; sp < a.x; ++sp) s0 += part4[ulong(sp) * sp_stride4 + r_off4 + k];
        const float4 u0 = float4(float(bfloat(s0.x)), float(bfloat(s0.y)), float(bfloat(s0.z)), float(bfloat(s0.w)));
        float4 acc4 = (mg_load_bf16x4(bs + ch0 + c4) + d0) * u0;
        if (r >= 1u) {
            float4 s1 = part4[rm1_off4 + k];
            for (uint sp = 1u; sp < a.x; ++sp) s1 += part4[ulong(sp) * sp_stride4 + rm1_off4 + k];
            const float4 u1 = float4(float(bfloat(s1.x)), float(bfloat(s1.y)), float(bfloat(s1.z)), float(bfloat(s1.w)));
            acc4 += (mg_load_bf16x4(bs + MG_HIDDEN + ch0 + c4) + d1) * u1;
        }
        const uint2 ru = res4[r_off4 + k];
        const float4 rv = float4(float2(as_type<bfloat2>(ru.x)), float2(as_type<bfloat2>(ru.y)));
        const uint2 hp = mg_pack_bf16x4(rv + acc4);
        res4[r_off4 + k] = hp;
        const float4 fv = float4(float2(as_type<bfloat2>(hp.x)), float2(as_type<bfloat2>(hp.y)));
        v[c4+0u] = fv.x; v[c4+1u] = fv.y; v[c4+2u] = fv.z; v[c4+3u] = fv.w;
        ss += dot(fv, fv);
    }

    if (shift_r1 && r == 0u) {
        // Row 0 is anchor (unused by lm_head_draft); zero padded row 15 so 16-row NAX tile stays clean!
        if (sg == 0u && lane == 0u) y_sc[15u] = 1.0f;
        const ulong zoff = 15ul * D4 + base4;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) y_i8[zoff + k] = char4(0, 0, 0, 0);
        return;
    }

    ss = simd_sum(ss);
    if (lane == 0u) part_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < nblk) ? part_ss[lane] : 0.0f;
    tot = simd_sum(tot);
    const float rstd = rsqrt(tot / float(MG_HIDDEN) + MG_RMS_EPS);

    const uint out_r = shift_r1 ? (r - 1u) : r;
    const ulong out_off4 = ulong(out_r) * D4 + base4;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 w4 = mg_load_bf16x4(w_norm + ch0 + (k << 2));
        const float4 y4 = float4(v[k*4u+0u], v[k*4u+1u], v[k*4u+2u], v[k*4u+3u]) * rstd * w4;
        if (write_bf16) y_bf16[out_off4 + k] = mg_pack_bf16x4(y4);
        v[k*4u+0u] = y4.x; v[k*4u+1u] = y4.y; v[k*4u+2u] = y4.z; v[k*4u+3u] = y4.w;
    }
    mg_rht512_reg(v, lane);
    float am = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[out_r] = gsc;
    mg_store_i8x16(y_i8 + out_off4, v, inv);
}

// 19. Wave 23C: Batched FUSED Side-1 Conv Finish + Residual Add + Next Plain RMSNorm + Dual BF16/RHT-512 I8!
//     Replaces 320 per-slot mg_df_conv_finish_add + 10 rms_norm_bf16_i8_h512 + 10 barriers with 10 fused dispatches!
//     Grid: (M_tot, 1, 1), TG: (416, 1, 1) -> 100% 80-core GPU saturation on Swarm C=4..32!
[[kernel, max_total_threads_per_threadgroup(416)]]
void mg_df_conv_finish_norm_i8_h512_batch(
    device bfloat* res           [[buffer(0)]], // df_x [M_tot, 6656]
    device const bfloat* upd     [[buffer(1)]], // df_o [M_tot, 6656]
    device const bfloat* dyn     [[buffer(2)]], // df_dyn [M_tot, 1664]
    device const bfloat* base    [[buffer(3)]], // aconv_base or mconv_base
    device const bfloat* w_norm  [[buffer(4)]], // next plain RMSNorm weight
    device uint2* y_bf16         [[buffer(5)]], // df_h [M_tot, 6656/4] (used when flags & 1)
    device char4* y_i8           [[buffer(6)]], // df_c16 or df_h [M_tot, 6656/4]
    device float* y_sc           [[buffer(7)]], // buf_act_sc [M_tot]
    constant uint2& a            [[buffer(8)]], // x=M_tot, y=flags (bit0=write_bf16)
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part_ss[16];
    threadgroup float part_am[16];
    if (r >= a.x) return;
    const uint nblk = MG_HIDDEN >> 9; // 13
    const uint D4 = MG_HIDDEN >> 2;
    const uint cg = sg * 32u + lane;  // 0..415
    const uint ch0 = (sg << 9) + (lane << 4);
    const uint base4 = (sg << 7) + (lane << 2);
    const uint r_in = r & 15u;
    const ulong r_off4 = ulong(r) * D4 + base4;
    const ulong rm1_off4 = ulong(r - 1u) * D4 + base4;
    device uint2* res4 = reinterpret_cast<device uint2*>(res);
    device const uint2* upd4 = reinterpret_cast<device const uint2*>(upd);
    device const bfloat* dr = dyn + ulong(r) * DF_DYN_DIM + DF_CONV_K * DF_GROUPS;
    device const bfloat* bs = base + ulong(DF_CONV_K) * MG_HIDDEN;
    const float d0 = float(dr[cg]);
    const float d1 = float(dr[DF_GROUPS + cg]);
    const bool write_bf16 = ((a.y & 1u) != 0u);

    float v[16];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const uint c4 = k << 2;
        const uint2 uu0 = upd4[r_off4 + k];
        const float4 u0 = float4(float2(as_type<bfloat2>(uu0.x)), float2(as_type<bfloat2>(uu0.y)));
        float4 acc4 = (mg_load_bf16x4(bs + ch0 + c4) + d0) * u0;
        if (r_in >= 1u) {
            const uint2 uu1 = upd4[rm1_off4 + k];
            const float4 u1 = float4(float2(as_type<bfloat2>(uu1.x)), float2(as_type<bfloat2>(uu1.y)));
            acc4 += (mg_load_bf16x4(bs + MG_HIDDEN + ch0 + c4) + d1) * u1;
        }
        const float4 acc_bf = float4(float(bfloat(acc4.x)), float(bfloat(acc4.y)), float(bfloat(acc4.z)), float(bfloat(acc4.w)));
        const uint2 ru = res4[r_off4 + k];
        const float4 rv = float4(float2(as_type<bfloat2>(ru.x)), float2(as_type<bfloat2>(ru.y)));
        const uint2 hp = mg_pack_bf16x4(rv + acc_bf);
        res4[r_off4 + k] = hp;
        const float4 fv = float4(float2(as_type<bfloat2>(hp.x)), float2(as_type<bfloat2>(hp.y)));
        v[c4+0u] = fv.x; v[c4+1u] = fv.y; v[c4+2u] = fv.z; v[c4+3u] = fv.w;
        ss += dot(fv, fv);
    }

    ss = simd_sum(ss);
    if (lane == 0u) part_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < nblk) ? part_ss[lane] : 0.0f;
    tot = simd_sum(tot);
    const float rstd = rsqrt(tot / float(MG_HIDDEN) + MG_RMS_EPS);

    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 4u; ++k) {
        const float4 w4 = mg_load_bf16x4(w_norm + ch0 + (k << 2));
        const float4 y4 = float4(v[k*4u+0u], v[k*4u+1u], v[k*4u+2u], v[k*4u+3u]) * rstd * w4;
        if (write_bf16) y_bf16[r_off4 + k] = mg_pack_bf16x4(y4);
        v[k*4u+0u] = y4.x; v[k*4u+1u] = y4.y; v[k*4u+2u] = y4.z; v[k*4u+3u] = y4.w;
    }
    mg_rht512_reg(v, lane);
    float am = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) am = max(am, fabs(v[j]));
    am = simd_max(am);
    if (lane == 0u) part_am[sg] = am;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (lane < nblk) ? part_am[lane] : 0.0f;
    rmax = simd_max(rmax);
    const float gsc = (rmax > 1e-8f) ? (rmax / 127.0f) : 1.0f;
    const float inv = (rmax > 1e-8f) ? (127.0f / rmax) : 0.0f;
    if (sg == 0u && lane == 0u) y_sc[r] = gsc;
    mg_store_i8x16(y_i8 + r_off4, v, inv);
}
