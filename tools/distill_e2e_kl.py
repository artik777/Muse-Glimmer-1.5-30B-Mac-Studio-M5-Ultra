#!/usr/bin/env python3
"""
Smooth-FP32 End-to-End Logit-KL Distillation of Per-Channel Scales (W_sc) & RMSNorms for MGQ4v4.

Freezes all 4-bit/8-bit integer weight grids Q, embed_tokens, and lm_head, and optimizes
ONLY the 4.61M continuous FP32 W_sc scales + BF16 RMSNorm weights directly against exact
full-vocabulary (202,048-class) FP32 KL(P_BF16 || P_Q) across a balanced multi-domain corpus
(FineWeb-Edu + WikiText-2 + Code + UltraChat + GSM8K).

Zero change to file size (16.20 GiB), binary format (MGQ_I4_H512), or Metal 4 NAX speed!
"""
import argparse
import json
import math
import os
import shutil
import struct
import time
import numpy as np
import mlx.core as mx

MG_LAYERS = 52
MG_HIDDEN = 6656
MG_HEADS = 32
MG_KV_HEADS = 2
MG_HEAD_DIM = 128
MG_VOCAB = 202048
MG_RMS_EPS = 1e-5
MG_POST_NORM_EPS = 1e-8
MG_QK_SCALE = 3.87
MG_OUT_MULT = 0.19611613513818404
MG_SOFTCAP = 20.0
MG_ROPE_THETA = 500000.0


def build_rht512_matrix():
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(9):
        H = np.block([[H, H], [H, -H]])
    H *= (1.0 / math.sqrt(512.0))
    signs = np.ones(512, dtype=np.float32)
    for idx in range(512):
        h = ((idx * 0x9E3779B1) & 0xFFFFFFFF) ^ (idx >> 3)
        h ^= (h >> 16)
        if (h & 1) != 0:
            signs[idx] = -1.0
    return mx.array((H * signs[None, :]).T.astype(np.float32), dtype=mx.float32)


class SharedQmmConsts:
    def __init__(self):
        self.cache = {}

    def get(self, r, c, bits):
        key = (r, c, bits)
        if key not in self.cache:
            g = c // 128
            sc1 = mx.ones((r, g), dtype=mx.bfloat16)
            bi = mx.full((r, g), -8.0 if bits == 4 else -128.0, dtype=mx.bfloat16)
            mx.eval(sc1, bi)
            self.cache[key] = (sc1, bi)
        return self.cache[key]


def load_mgq4_container(path):
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    magic, ver, n, _ = struct.unpack("<4I", bytes(mm[:16]))
    assert magic == 0x3451474D and ver == 1
    meta = {}
    off = 16
    for _ in range(n):
        raw = bytes(mm[off : off + 144])
        off += 144
        name = raw[:96].split(b"\0")[0].decode()
        dtype, rows, cols, gs, doff, dbytes, sboff, sbbytes = struct.unpack("<4I4Q", raw[96:])
        meta[name] = {
            "dtype": dtype, "rows": rows, "cols": cols, "gs": gs,
            "doff": doff, "dbytes": dbytes, "sboff": sboff, "sbbytes": sbbytes,
        }

    def get_bf16(name):
        m = meta[name]
        arr = np.frombuffer(mm[m["doff"] : m["doff"] + m["dbytes"]], dtype=np.uint16).copy()
        shape = (m["cols"],) if m["rows"] == 1 else (m["rows"], m["cols"])
        return mx.array(arr.reshape(shape)).view(mx.bfloat16)

    def get_quant(name):
        m = meta[name]
        bits = 4 if m["dtype"] == 7 else 8
        sc = np.frombuffer(mm[m["sboff"] : m["sboff"] + m["sbbytes"]], dtype=np.float32).copy()
        raw_u32 = np.frombuffer(mm[m["doff"] : m["doff"] + m["dbytes"]], dtype=np.uint32).copy()
        if bits == 4:
            raw_u32 ^= np.uint32(0x88888888)
            wq = mx.array(raw_u32.reshape(m["rows"], m["cols"] // 8))
        else:
            raw_u32 ^= np.uint32(0x80808080)
            wq = mx.array(raw_u32.reshape(m["rows"], m["cols"] // 4))
        return wq, mx.array(sc, dtype=mx.float32), bits

    t0 = time.perf_counter()
    embed = get_bf16("model.language_model.embed_tokens.weight")
    final_norm = get_bf16("model.language_model.norm.weight").astype(mx.float32)
    lm_head_wq, lm_head_sc, lm_head_bits = get_quant("lm_head.weight")

    layers = []
    for l in range(MG_LAYERS):
        p = f"model.language_model.layers.{l}."
        L = {
            "in_ln": get_bf16(p + "input_layernorm.weight").astype(mx.float32),
            "pa_ln": get_bf16(p + "post_attention_layernorm.weight").astype(mx.float32),
            "pf_ln": get_bf16(p + "pre_feedforward_layernorm.weight").astype(mx.float32),
            "pff_ln": get_bf16(p + "post_feedforward_layernorm.weight").astype(mx.float32),
        }
        for key, suffix in [
            ("q", "self_attn.q_proj.weight"),
            ("ag", "self_attn.gate_proj.weight"),
            ("k", "self_attn.k_proj.weight"),
            ("v", "self_attn.v_proj.weight"),
            ("o", "self_attn.o_proj.weight"),
            ("mg", "mlp.gate_proj.weight"),
            ("mu", "mlp.up_proj.weight"),
            ("md", "mlp.down_proj.weight"),
        ]:
            wq, sc, bits = get_quant(p + suffix)
            L[key + "_wq"] = wq
            L[key + "_sc"] = sc
            L[key + "_bits"] = bits
        layers.append(L)

    mx.eval(embed, final_norm, lm_head_wq, lm_head_sc)
    print(f"[e2e] Loaded MGQ4 container in {time.perf_counter()-t0:.2f}s", flush=True)
    return {
        "meta": meta, "embed": embed, "final_norm": final_norm,
        "lm_head_wq": lm_head_wq, "lm_head_sc": lm_head_sc, "lm_head_bits": lm_head_bits,
        "layers": layers,
    }


def load_teacher_lm_head(bf16_dir):
    with open(os.path.join(bf16_dir, "model.safetensors.index.json")) as f:
        shard = json.load(f)["weight_map"]["lm_head.weight"]
    w = mx.load(os.path.join(bf16_dir, shard))["lm_head.weight"]
    mx.eval(w)
    return w


def rms_norm_fp32(x, w=None, eps=MG_RMS_EPS, gemma=False):
    xf = x.astype(mx.float32)
    rstd = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * rstd
    if w is not None:
        y = y * ((1.0 + w) if gemma else w)
    return y


def rht512_smooth(x_fp32, H512):
    M, K = x_fp32.shape
    return (x_fp32.reshape(M, K // 512, 512) @ H512).reshape(M, K).astype(mx.bfloat16)


def qlinear_smooth(x_bf16, wq, w_sc, bits, consts):
    r, c = wq.shape[0], x_bf16.shape[1]
    sc1, bi = consts.get(r, c, bits)
    h = mx.quantized_matmul(x_bf16, wq, sc1, bi, transpose=True, group_size=128, bits=bits)
    return h.astype(mx.float32) * w_sc[None, :]


def make_smooth_layer(L, l_idx, H512, consts, clamp_log=0.25):
    is_rope = (l_idx % 4) != 3

    def fn(h, d_in, d_pa, d_pf, d_pff, d_q, d_ag, d_k, d_v, d_o, d_mg, d_mu, d_md):
        M = h.shape[0]
        x_in = rht512_smooth(rms_norm_fp32(h, L["in_ln"] + d_in, MG_RMS_EPS, True), H512)
        q = qlinear_smooth(x_in, L["q_wq"], L["q_sc"] * mx.exp(mx.clip(d_q, -clamp_log, clamp_log)), L["q_bits"], consts)
        ag = qlinear_smooth(x_in, L["ag_wq"], L["ag_sc"] * mx.exp(mx.clip(d_ag, -clamp_log, clamp_log)), L["ag_bits"], consts)
        k = qlinear_smooth(x_in, L["k_wq"], L["k_sc"] * mx.exp(mx.clip(d_k, -clamp_log, clamp_log)), L["k_bits"], consts)
        v = qlinear_smooth(x_in, L["v_wq"], L["v_sc"] * mx.exp(mx.clip(d_v, -clamp_log, clamp_log)), L["v_bits"], consts)

        q = (rms_norm_fp32(q.reshape(1, M, MG_HEADS, MG_HEAD_DIM), None, MG_RMS_EPS, False) * MG_QK_SCALE).transpose(0, 2, 1, 3)
        k = rms_norm_fp32(k.reshape(1, M, MG_KV_HEADS, MG_HEAD_DIM), None, MG_RMS_EPS, False).transpose(0, 2, 1, 3)
        v = v.reshape(1, M, MG_KV_HEADS, MG_HEAD_DIM).transpose(0, 2, 1, 3)
        if is_rope:
            q = mx.fast.rope(q, dims=MG_HEAD_DIM, traditional=False, base=MG_ROPE_THETA, scale=1.0, offset=0)
            k = mx.fast.rope(k, dims=MG_HEAD_DIM, traditional=False, base=MG_ROPE_THETA, scale=1.0, offset=0)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(MG_HEAD_DIM), mask="causal")
        gated = attn.transpose(0, 2, 1, 3).reshape(M, MG_HEADS * MG_HEAD_DIM) * mx.sigmoid(ag)
        o = qlinear_smooth(rht512_smooth(gated, H512), L["o_wq"], L["o_sc"] * mx.exp(mx.clip(d_o, -clamp_log, clamp_log)), L["o_bits"], consts)
        h = h + rms_norm_fp32(o, L["pa_ln"] + d_pa, MG_POST_NORM_EPS, True)

        x_m = rht512_smooth(rms_norm_fp32(h, L["pf_ln"] + d_pf, MG_RMS_EPS, True), H512)
        mg = qlinear_smooth(x_m, L["mg_wq"], L["mg_sc"] * mx.exp(mx.clip(d_mg, -clamp_log, clamp_log)), L["mg_bits"], consts)
        mu = qlinear_smooth(x_m, L["mu_wq"], L["mu_sc"] * mx.exp(mx.clip(d_mu, -clamp_log, clamp_log)), L["mu_bits"], consts)
        md = qlinear_smooth(rht512_smooth((mg * mx.sigmoid(mg)) * mu, H512), L["md_wq"], L["md_sc"] * mx.exp(mx.clip(d_md, -clamp_log, clamp_log)), L["md_bits"], consts)
        h = h + rms_norm_fp32(md, L["pff_ln"] + d_pff, MG_POST_NORM_EPS, True)
        return h

    return mx.checkpoint(fn)


def make_kl_chunk_fn(lm_head_wq, lm_head_sc, lm_head_bits, lm_head_bf16, H512, consts):
    sc1, bi = consts.get(MG_VOCAB, MG_HIDDEN, lm_head_bits)

    def kl_chunk(h_s_fin, h_t_fin):
        raw_t = (h_t_fin @ lm_head_bf16.T).astype(mx.float32) * MG_OUT_MULT
        logits_t = MG_SOFTCAP * mx.tanh(mx.clip(raw_t / MG_SOFTCAP, -15.0, 15.0))
        log_p = mx.stop_gradient(logits_t - mx.logsumexp(logits_t, axis=-1, keepdims=True))
        p = mx.stop_gradient(mx.exp(log_p))

        xs = rht512_smooth(h_s_fin, H512)
        raw_s = mx.quantized_matmul(xs, lm_head_wq, sc1, bi, transpose=True, group_size=128, bits=lm_head_bits).astype(mx.float32)
        raw_s = raw_s * lm_head_sc[None, :] * MG_OUT_MULT
        logits_s = MG_SOFTCAP * mx.tanh(mx.clip(raw_s / MG_SOFTCAP, -15.0, 15.0))
        log_q = logits_s - mx.logsumexp(logits_s, axis=-1, keepdims=True)
        return mx.sum(p * (log_p - log_q))

    return mx.checkpoint(kl_chunk)


def init_deltas(model):
    deltas, is_norm = [], []
    for l in range(MG_LAYERS):
        L = model["layers"][l]
        for k in ("in_ln", "pa_ln", "pf_ln", "pff_ln"):
            deltas.append(mx.zeros_like(L[k])); is_norm.append(True)
        for k in ("q_sc", "ag_sc", "k_sc", "v_sc", "o_sc", "mg_sc", "mu_sc", "md_sc"):
            deltas.append(mx.zeros_like(L[k])); is_norm.append(False)
    deltas.append(mx.zeros_like(model["final_norm"])); is_norm.append(True)
    mx.eval(*deltas)
    return deltas, is_norm


def save_patched_mgq4(in_bin, out_bin, model, deltas, clamp_log=0.25):
    t0 = time.perf_counter()
    shutil.copyfile(in_bin, out_bin)
    meta = model["meta"]
    mm = np.memmap(out_bin, dtype=np.uint8, mode="r+")

    def write_bf16(name, arr_fp32):
        m = meta[name]
        u16 = np.array(arr_fp32.astype(mx.bfloat16).view(mx.uint16), dtype=np.uint16).tobytes()
        assert len(u16) == m["dbytes"]
        mm[m["doff"] : m["doff"] + m["dbytes"]] = np.frombuffer(u16, dtype=np.uint8)

    def write_sc(name, arr_fp32):
        m = meta[name]
        f32 = np.array(arr_fp32, dtype=np.float32).tobytes()
        assert len(f32) == m["sbbytes"]
        mm[m["sboff"] : m["sboff"] + m["sbbytes"]] = np.frombuffer(f32, dtype=np.uint8)

    idx = 0
    for l in range(MG_LAYERS):
        L = model["layers"][l]
        p = f"model.language_model.layers.{l}."
        for k, suf in [
            ("in_ln", "input_layernorm.weight"),
            ("pa_ln", "post_attention_layernorm.weight"),
            ("pf_ln", "pre_feedforward_layernorm.weight"),
            ("pff_ln", "post_feedforward_layernorm.weight"),
        ]:
            write_bf16(p + suf, L[k] + deltas[idx]); idx += 1
        for k, suf in [
            ("q_sc", "self_attn.q_proj.weight"),
            ("ag_sc", "self_attn.gate_proj.weight"),
            ("k_sc", "self_attn.k_proj.weight"),
            ("v_sc", "self_attn.v_proj.weight"),
            ("o_sc", "self_attn.o_proj.weight"),
            ("mg_sc", "mlp.gate_proj.weight"),
            ("mu_sc", "mlp.up_proj.weight"),
            ("md_sc", "mlp.down_proj.weight"),
        ]:
            write_sc(p + suf, L[k] * mx.exp(mx.clip(deltas[idx], -clamp_log, clamp_log))); idx += 1

    write_bf16("model.language_model.norm.weight", model["final_norm"] + deltas[idx])
    mm.flush()
    del mm
    print(f"[e2e] Saved patched MGQ4v4 -> {out_bin} ({os.path.getsize(out_bin)/1024**3:.2f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-bin", required=True)
    ap.add_argument("--out-bin", required=True)
    ap.add_argument("--bf16-dir", default=os.path.expanduser("~/models/Muse-Glimmer-1.5-30B-DERISKED"))
    ap.add_argument("--cal-ids", required=True)
    ap.add_argument("--teacher-h", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-scale", type=float, default=6.0e-4)
    ap.add_argument("--lr-norm", type=float, default=2.0e-4)
    ap.add_argument("--adam-eps", type=float, default=1.0e-4)
    ap.add_argument("--anchor-reg", type=float, default=5.0e-3)
    ap.add_argument("--clamp-log", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    H512 = build_rht512_matrix()
    consts = SharedQmmConsts()
    model = load_mgq4_container(args.in_bin)
    lm_head_bf16 = load_teacher_lm_head(args.bf16_dir)

    with open(args.cal_ids) as f:
        seqs = [[int(x) for x in l.strip().split(",") if x] for l in f if l.strip()]
    n_seq, seq_len = len(seqs), len(seqs[0])
    teacher_mm = np.memmap(args.teacher_h, dtype=np.uint16, mode="r", shape=(n_seq, seq_len, MG_HIDDEN))

    val_list = [5, 19, 33, 45, 62, 74, 82, 92]
    val_set = set(val_list)
    train_idx = [i for i in range(n_seq) if i not in val_set]
    print(f"[e2e] Balanced corpus: {len(train_idx)} train seqs ({len(train_idx)*seq_len} tok) | {len(val_list)} val seqs ({len(val_list)*seq_len} tok)", flush=True)

    layer_fns = [make_smooth_layer(model["layers"][l], l, H512, consts, args.clamp_log) for l in range(MG_LAYERS)]
    kl_chunk_fn = make_kl_chunk_fn(model["lm_head_wq"], model["lm_head_sc"], model["lm_head_bits"], lm_head_bf16, H512, consts)
    deltas, is_norm = init_deltas(model)
    n_params = sum(d.size for d in deltas)

    def forward_kl(deltas_list, ids_mx, h_t_mx, include_reg=True):
        h = rms_norm_fp32(model["embed"][ids_mx], None, MG_RMS_EPS, False)
        for l in range(MG_LAYERS):
            b = l * 12
            h = layer_fns[l](h, *[deltas_list[b + j] for j in range(12)])
        h_s_fin = rms_norm_fp32(h[1:], model["final_norm"] + deltas_list[-1], MG_RMS_EPS, gemma=False)
        half = h_s_fin.shape[0] // 2
        kl = (kl_chunk_fn(h_s_fin[:half], h_t_mx[1 : 1 + half]) + kl_chunk_fn(h_s_fin[half:], h_t_mx[1 + half :])) / float(h_s_fin.shape[0])
        if include_reg and args.anchor_reg > 0.0:
            reg = mx.array(0.0, dtype=mx.float32)
            for d in deltas_list:
                reg = reg + mx.sum(d * d)
            return kl + args.anchor_reg * (reg / float(n_params))
        return kl

    def eval_val(deltas_list):
        t0 = time.perf_counter()
        vs = []
        for idx in val_list:
            v = forward_kl(deltas_list, mx.array(seqs[idx], dtype=mx.uint32), mx.array(np.array(teacher_mm[idx])).view(mx.bfloat16), False)
            mx.eval(v); vs.append(float(v.item()))
        return sum(vs) / len(vs), vs, time.perf_counter() - t0

    best_val, vs0, dtv = eval_val(deltas)
    print(f"[e2e Baseline] Val KL = {best_val:.5f} ({100.0*math.exp(-best_val):.2f}%) | per-seq={[round(x,4) for x in vs0]} ({dtv:.1f}s)", flush=True)

    m_st = [mx.zeros_like(d) for d in deltas]
    v_st = [mx.zeros_like(d) for d in deltas]
    mx.eval(*m_st, *v_st)

    vg_fn = mx.value_and_grad(forward_kl, argnums=0)
    total_steps = (args.epochs * len(train_idx)) // args.grad_accum
    warmup = max(4, total_steps // 12)
    step = 0
    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        order = rng.permutation(train_idx)
        acc_g = None; acc_n = 0; acc_loss = 0.0
        for si, sidx in enumerate(order):
            lv, g = vg_fn(deltas, mx.array(seqs[sidx], dtype=mx.uint32), mx.array(np.array(teacher_mm[sidx])).view(mx.bfloat16), True)
            mx.eval(lv, *g)
            gn = math.sqrt(sum(float(mx.sum(x * x).item()) for x in g))
            cs = min(1.0, 0.25 / (gn + 1e-12))
            if cs < 1.0:
                g = [x * cs for x in g]
            acc_loss += float(lv.item()); acc_n += 1
            acc_g = g if acc_g is None else [a + b for a, b in zip(acc_g, g)]
            mx.eval(*acc_g)

            if acc_n == args.grad_accum or si == len(order) - 1:
                step += 1
                inv = 1.0 / float(acc_n)
                if step <= warmup:
                    sched = float(step) / float(warmup)
                else:
                    prog = float(step - warmup) / float(max(1, total_steps - warmup))
                    sched = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                bc1, bc2 = 1.0 - (0.9 ** step), 1.0 - (0.95 ** step)
                new_d, new_m, new_v = [], [], []
                for d, g1, ms, vs, nf in zip(deltas, acc_g, m_st, v_st, is_norm):
                    gm = g1 * inv
                    ms_n = 0.9 * ms + 0.1 * gm
                    vs_n = 0.95 * vs + 0.05 * (gm * gm)
                    lr = (args.lr_norm if nf else args.lr_scale) * sched
                    d_n = d - lr * (ms_n / bc1) / (mx.sqrt(vs_n / bc2) + args.adam_eps)
                    if not nf:
                        d_n = mx.clip(d_n, -args.clamp_log, args.clamp_log)
                    new_d.append(d_n); new_m.append(ms_n); new_v.append(vs_n)
                deltas, m_st, v_st = new_d, new_m, new_v
                mx.eval(*deltas, *m_st, *v_st)
                if step % 11 == 0 or si == len(order) - 1:
                    vk, vsk, dtv = eval_val(deltas)
                    imp = vk < best_val
                    if imp:
                        best_val = vk
                        save_patched_mgq4(args.in_bin, args.out_bin, model, deltas, args.clamp_log)
                    print(
                        f"  [E{epoch} step {step:2d}/{total_steps}] train={acc_loss/acc_n:.5f} | "
                        f"Val KL={vk:.5f} ({100.0*math.exp(-vk):.2f}%) | per-seq={[round(x,4) for x in vsk]} | "
                        f"{'*NEW BEST*' if imp else ''} ({time.perf_counter()-ep_t0:.1f}s)",
                        flush=True,
                    )
                acc_g = None; acc_n = 0; acc_loss = 0.0

    print(f"[e2e] DONE! Best Val KL = {best_val:.5f} ({100.0*math.exp(-best_val):.2f}%) -> {args.out_bin}", flush=True)


if __name__ == "__main__":
    main()
