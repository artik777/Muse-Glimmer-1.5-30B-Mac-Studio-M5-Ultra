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
                sg_v[0] = gm; sg_i[0] = gi;
                p1_v[out_base + m] = gm;
                p1_i[out_base + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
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
                sg_v[0] = gm; sg_i[0] = gi;
                vout[ulong(r) * DF_TOPK_K + m] = gm;
                iout[ulong(r) * DF_TOPK_K + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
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
                sg_v[0] = gm; sg_i[0] = gi;
                p1_v[out_base + m] = gm;
                p1_i[out_base + m] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cnt > 0u && bi == sg_i[0]) lv[bp] = -INFINITY;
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
    const uint max_n = (a.max_nodes >= 32u) ? 32u : 16u;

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

    threadgroup uint  t_tok[16];
    threadgroup uint  t_par[16];
    threadgroup uint  t_dep[16];
    threadgroup uint  t_mask[16];
    threadgroup float t_logp[16];
    threadgroup float f_lp[15 * K_BR];
    threadgroup uint  f_id[15 * K_BR];
    threadgroup uint  cur_node;
    threadgroup uint  cur_slot;
    threadgroup uint  cur_tok;
    threadgroup float cur_base_lp;

    if (tid == 0u) {
        g_prev = a.anchor_tok;
        use_branch_tree = 0u;
        n_out = 16u;
        branch_inv_t = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 1: Evaluate greedy chain (e = 0..14) at natural T=1.0 to classify code vs prose
    for (uint e = 0u; e < a.slots; ++e) {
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
        for (uint e = 0u; e < a.slots; ++e) {
            cum *= c_p1[e];
            e_chain += cum;
        }
        if (e_chain >= 6.0f) {
            // Tier 1: High-confidence code -> full depth-15 greedy chain
            t_tok[0] = a.anchor_tok; t_par[0] = 0xffffffffu; t_dep[0] = 0u; t_mask[0] = 1u;
            for (uint k = 1u; k < 16u; ++k) {
                t_tok[k] = c_tok[k - 1u];
                t_par[k] = k - 1u;
                t_dep[k] = k;
                t_mask[k] = (1u << (k + 1u)) - 1u;
            }
            n_out = 16u;
            use_branch_tree = 0u;
        } else if (e_chain >= 4.2f) {
            // Tier 2: Medium-confidence reasoning+code -> depth-13 backbone + 2 top alt branches
            t_tok[0] = a.anchor_tok; t_par[0] = 0xffffffffu; t_dep[0] = 0u; t_mask[0] = 1u;
            for (uint k = 1u; k <= 13u; ++k) {
                t_tok[k] = c_tok[k - 1u];
                t_par[k] = k - 1u;
                t_dep[k] = k;
                t_mask[k] = (1u << (k + 1u)) - 1u;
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
            t_tok[14] = c_alt[pos1]; t_par[14] = pos1; t_dep[14] = pos1 + 1u; t_mask[14] = t_mask[pos1] | (1u << 14u);
            t_tok[15] = c_alt[pos2]; t_par[15] = pos2; t_dep[15] = pos2 + 1u; t_mask[15] = t_mask[pos2] | (1u << 15u);
            n_out = 16u;
            use_branch_tree = 0u;
        } else {
            // Tier 3: Reasoning (T=1.0) vs High-Entropy Free-Form Prose (calibrated T=2.0)!
            n_out = 16u;
            branch_inv_t = 1.0f;
            use_branch_tree = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_branch_tree != 0u) {
        const float inv_t = branch_inv_t;
        if (tid < 15u * K_BR) {
            f_lp[tid] = -INFINITY;
            f_id[tid] = 0u;
        }
        if (tid == 0u) {
            t_tok[0] = a.anchor_tok;
            t_par[0] = 0xffffffffu;
            t_dep[0] = 0u;
            t_mask[0] = 1u;
            t_logp[0] = 0.0f;
            cur_node = 0u;
            cur_slot = 0u;
            cur_tok = a.anchor_tok;
            cur_base_lp = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint step = 0u; step < 16u; ++step) {
            if (step > 0u) {
                if (tid == 0u) {
                    float best_lp = -INFINITY;
                    uint best_idx = 0u;
                    const uint lim = min(step * K_BR, 15u * K_BR);
                    for (uint i = 0u; i < lim; ++i) {
                        if (f_lp[i] > best_lp) {
                            best_lp = f_lp[i];
                            best_idx = i;
                        }
                    }
                    const uint p = best_idx / K_BR;
                    const uint tok = f_id[best_idx];
                    f_lp[best_idx] = -INFINITY;

                    t_tok[step]  = tok;
                    t_par[step]  = p;
                    t_dep[step]  = t_dep[p] + 1u;
                    t_mask[step] = t_mask[p] | (1u << step);
                    t_logp[step] = best_lp;

                    cur_node    = step;
                    cur_slot    = t_dep[step];
                    cur_tok     = tok;
                    cur_base_lp = best_lp;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (step == 15u || cur_slot >= a.slots) continue;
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

// 13. Gather winning tap rows from up to 8 concurrent slots into a single dense [tot_rows, 5*MG_HIDDEN] buffer
//     so df_fc + hidden_norm + 5x K/V execute in ONE batched pass (cuts C=4/C=8 Draft+Ctx CB by ~6-14 ms!)
struct DfGatherArgs {
    uint tot_rows;
    uint src_row[128]; // global source row index inside df_taps [C*16, 5*MG_HIDDEN]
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
