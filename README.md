# Muse-Glimmer-1.5-30B on Apple Mac Studio M5 Ultra (`glimmer_metal` · Pure Metal 4.0 NAX + RHT-512 + `MGQ4v4-GPTQ` / `MGQ5-Ultra` / `MGQ8` + DFlash-2 Tree · Blackfrost DERISKED)

> **Verified Production Release (`v1.15.0` · Wave 23 · Pure C++20/Obj-C++ + Raw Metal 4.0/4.1 NAX · Flagship Trio: `MGQ8` `27.84 GiB` `99.96%`, `MGQ6-Ultra-Slim` `22.31 GiB` `99.65%` `32/32`, & `MGQ5-Ultra v2` `19.27 GiB` `99.19%` `32/32` · `226.1 TFLOPS` `int8×int8` & `213.9 TFLOPS` `int8×int4` NAX, Apple Mac Studio M5 Ultra 80-core GPU / 256 GiB Unified Memory):**
> - 🏆 **Wave 23 (`v1.15.0`) — Breaks `4,025.7 tok/s` Warm 2K Prefill & `3,622.6 tok/s` Cold 15.3K NIAH Prefill on `MGQ8` (`27.84 GiB`, `99.96%` BF16!) · `+20.5%` `C=8` & `+23.5%` `C=32` Swarm Speedup · `4.2×` Faster Short-Prompt TTFT (`6/6` Quality Gate PASS!):**
>   - **Prefill & UltraFusion Memory Striping (`MGQ8` `99.96%`):** GPU 16 KiB `mg_touch_slab` + `F_NOCACHE` load striping, `RELAXED=true` `128×64 sg4` NAX (`K <= 8192`), N-outer/M-inner `SWIZ=4` `64×64 sg2`, fused `mg_post_norm_add_pre_norm_i8_h512_tap` / `mg_sk_reduce_post_add_pre_i8_h512_tap` (-5 `mg_df_tap` dispatches & -272 MB DRAM on 2K), and `encode_h512_pf` for `df_fc` → **Warm 2K Prefill `4,025.7 tok/s` (`508.7 ms`, `pos=0`) / `3,849.3 tok/s` (`pos=2048`)**, **Cold 4K TTFT `3,845.4 tok/s` (`1,065.2 ms`, `+41.7%` with drafter!)**, **Cold 15.3K NIAH Prefill `3,622.6 tok/s` (`+12.9%`!)**, and **Short-Prompt TTFT `355–366 ms → 82–86 ms` (`4.2×`!)**.
>   - **Zero-Bubble Swarm `MTLEvent` Pipelining (`C=4..32`) + Short-Context `0 B` SRAM NAX Attention + Batched Fused `mg_df_conv_finish_norm_i8_h512_batch` (-320 dispatches!):**
>     - **`C=8` Swarm Code (`MGQ8`):** Verify `59.56 → 54.73 ms` (`-4.83 ms`), Draft+Ctx `11.42 → 10.04 ms` (`-1.38 ms`), Total/step **`70.97 → 65.26 ms` (`-5.71 ms`)**, Prefill **`970 → 552 ms` (`+75.7%`)**, Agg Decode **`346.2 → 416.8 tok/s` (`+20.4%`)**!
>     - **`C=16` Swarm Code (`MGQ8`):** Verify GPU **`77.02 ms`**, Draft+Ctx GPU **`15.73 ms`**, Total/step **`93.46 ms` (`pipe=1`)**, Prefill **`2,614 tok/s`**, Agg Decode **`574.4 tok/s`**!
>     - **`C=32` Swarm Code (`MGQ8`):** Verify `160.30 → 142.89 ms` (`-17.41 ms`, **`~200 TFLOPS` effective end-to-end!**), Draft+Ctx `32.23 → 28.61 ms` (`-3.62 ms`), Total/step **`192.54 → 172.57 ms` (`-19.97 ms`)**, Prefill **`2,788 → 2,161 ms` (`+29.0%`)**, Agg Decode **`510.6 → 630.4 tok/s` (`+23.5%`)**!
>     - **`C=64` Plain Batched Prose (`MGQ8`, no drafter):** **`49.64 ms/step` → `1,289.2 tok/s`**!
>   - **`C=1` Verify & DFlash-2 Turbo (`MGQ8` `W=2` 32-node + `pipe=1`):** Parallel 2-thread/row `RELAXED=true` `mg_w8a8_h512_lm_argmax_32x64_sg2` (**LM head `2.69 → 1.62 ms`, `830 GB/s`!**), short-context `0 B` SRAM NAX Attention + vectorized `mg_attn_reduce_gated_i8_h512`, 128-bit `uint4` `i8_i8_dot16` `M=1` GEMV (**`30.40 tok/s`**, `846 GB/s`!), and `0 B` SRAM NAX `mg_df_attn_nax_split` + fused `df_fc`/`conv_prep`/`conv_finish_norm` → **Verify GPU `39.23 → 38.71 ms`**, **Draft+Ctx GPU `3.79 → 3.55–3.65 ms`**, **Total/step `42.60–42.70 ms`**, **C=1 JSON `256.83 tok/s`**, **`6/6` Quality Gate PASS** (`BF16 Top-1=328`, `64/64` Greedy & `T=0.8` Sampling parity, C17 `RING_OK`, `16K NIAH`, Blackfrost Abliteration `Refused=False | Technical=True`).
> - 🏆 **Wave 22 (`v1.14.0`) — `MGQ6-Ultra-Slim` (`22.31 GiB`, `-19.9%` vs `MGQ8`, `99.65%` Fidelity, `32/32` Top-1, `5/5 PASS`) + 2D Grouped Tile Swizzle (`SWIZ=4`) + Fused Tile-Argmax LM Head (`-96×` DRAM on `C=32` Swarm!) + `quantize_gptq v4.2` (RMS-Unbiased Variance-Preserving Scales + Consistent-QEP CD=8 + Fixed NormOpt):**
>   - **`MGQ6-Ultra-Slim` (`22.31 GiB`, `140` W8 tensors + native `v4.2` 4-bit `Q+Gate`):** **`KL = 0.00355` (`99.65%` Fidelity, `32/32` Top-1, `64/64` exact parity, `5/5 PASS` including Blackfrost Abliteration)** — **`-5.53 GiB` (`-19.9%`) smaller than `MGQ8`**, **`+18.4%` faster `C=1` (`32.95 ms` GPU / `37.12 ms` step vs `43.96 ms`)**, **`3,665 tok/s` Warm 2K Prefill**, and **`162.43 ms` `C=32` Swarm Verify**!
>   - **Wave 22A Engine Speedups (100% Bit-Exact `64/64` Parity across `MGQ8`, `MGQ6-Ultra-Slim`, `MGQ5-Ultra v2`):**
>     - **2D N-Outer / M-Inner Grouped Swizzle (`SWIZ=4`)** in `mg_run_w{4,8}a8_h512_pf`: keeps weight tiles hot in M5 Ultra SLC across M-tiles, cutting Warm 2K Prefill GEMMs by `-10..13 ms` (`523.6 ms` = **`3,911 tok/s`** Warm 2K on `MGQ8`).
>     - **Fused Tile-Argmax LM Head Epilogue (`mg_w8a8_h512_lm_argmax_*` + `mg_argmax_tiles_p2`):** eliminates `1,241 MB/step` of FP32 logit DRAM traffic on `C=32` Swarm (`-96×` DRAM!), cutting **`MGQ8` `C=32` Verify CB `175.94 → 157.10 ms` (`-18.84 ms/step`, `+10.2%` Swarm Decode!)** and **`MGQ6-Ultra-Slim` `174.05 → 162.43 ms` (`-11.62 ms/step`, `+6.3%`!)**.
>     - **416-Thread `D=6656` H512 Norms (`nblk = 13` exact):** eliminates 3 idle simdgroups per row in `C=1` fused `post_add_pre` norms.
> - 🏆 **Breaks `3,926 tok/s` Warm 2K Prefill, `2,303–3,208 tok/s` Cold Long-Context `16K–112K` Prefill (`+34.5%` @ 112K!), `272.6 tok/s` `C=1` Code in 8-Bit `MGQ8` (`99.93%` BF16!), `1,502 tok/s` `C=64` Plain Prose (`MGQ5v2`) & `+5.6%–+6.3%` Swarm Batch Acceptance:**
>   - **Wave 20 Breakthroughs (`v1.13.0`, Verified `5/5 PASS` & `64/64` Parity across `T=0`, `T=0.8`, `C=8`, `C=32`, `C=64` on BOTH `MGQ8` & `MGQ5-Ultra v2`):**
>     - **`0 B` SRAM Metal 4.1 NAX `R=4` Causal Prefill Attention (`mg_attn_nax_prefill_gated` & `_i8`) + Reverse-Y Longest-First Scheduling + `128×64 sg4` `W8A8` NAX:** Eliminates `20 KB` `smQ/smS/smP` threadgroup buffers & all inner-loop barriers in prefill FlashAttention (`50.5 ms → 34.0 ms` on 2K!), pushing **`MGQ8` Warm 2K Prefill to `3,926 tok/s`** (`+177 tok/s`), **Cold `16K / 56K / 112K` Prefill to `3,208 / 2,856 / 2,303 tok/s`** (**`+10.8% / +24.8% / +34.5%`**, nearly **2× TensorFold's `1,201 tok/s` @ 112.7K**!), and **`MGQ5-Ultra v2` Warm 2K / Cold `16K / 56K / 112K` Prefill to `3,719 / 3,193 / 2,805 / 2,260 tok/s`**!
>     - **Threadgroup Scale-Cached Split-K NAX (`s_sr[BN], s_ar[BM]`, `relaxed=true` exact `int32` MACs) + Direct BF16 MLP Gate/Up Store (`-266 MB` DRAM/step!) + Direct BF16 `lm_head_draft` + Single-Dispatch Batched `mg_df_topk_p1_bf16` (`-414 MB` DRAM on `C=32`!):** Cuts `C=1` Draft+Ctx GPU (`4.00 → 3.78 ms`), boosts `MGQ8` `C=64` Plain Prose (`1,244 → 1,258–1,289 tok/s`) and `MGQ5-Ultra v2` `C=64` Plain Prose (`1,493 → 1,501.5 tok/s`), and adds automatic `~3 ms` GPU 4-bit `lm_head_draft` quantizer (`mg_quant_w8_to_w4_h512`) for models without a pre-baked draft head!
>     - **Zero-Phase-1 Parallel Best-First Tree Builder + Calibrated `branch_inv_t` (`0.55 / 0.80` for `C=1` 32-node, `1.10` for Swarm `C=4..32` 16-node) + 64-Bit `ulong anc_mask` Support (`MG_WIDE32=3`):** Eliminates 15 redundant serial DRAM rounds in `mg_df_tree_build`, boosting **`MGQ8` `C=1` Pure Code (`258.7 → 272.6 tok/s`, `accept=11.97`)**, **Chat+C17 Code (`127.2 → 135.5 tok/s`, `+6.5%`)**, and **Swarm `C=4..32` acceptance by `+5.6%–+6.3%`** on both Prose and Code!
>   - **Wave 19 Breakthrough — `0 B` Threadgroup SRAM Metal 4.1 NAX GQA=16 Multi-Row Split-K Attention (`R=4` rows/TG, BF16 Sliding + Hardware `bfloat × int8_t` INT8 Full KV):**
>     - Packs all 16 GQA Q-heads of a row into 1 `execution_simdgroup` (`16×32×128`), shares L1 KV across 4 rows/TG (`TG=128`), reads strided `K`/`V` directly with `0 B` SRAM & register `simd_shuffle` INT8 scales — cutting 57K Attention overhead by **`>4×`** (`-28.1 ms/step`, **`+68.7%`** @ 57K, **`+130%`** @ 113K, only `0.12 ms / 1K ctx`!):
>     - **`MGQ5-Ultra v2` (`19.27 GiB`, `99.19%`, `32/32` Top-1):** 🏆 **`321.9 tok/s`** @ 16K (`2,871 tok/s` prefill) · 🏆 **`303.9 tok/s`** @ 32K (`2,594 tok/s` prefill) · 🏆 **`282.1 tok/s`** @ 57K (`2,249 tok/s` prefill) · 🏆 **`241.9 tok/s`** @ 113K (`1,687 tok/s` prefill — beating TensorFold PR #12514 `238.4 tok/s` / `1,201 tok/s` @ 112.7K while at `99.19%` fidelity!)
>     - **`MGQ8` (`27.84 GiB`, `99.93%` 1-to-1 BF16, `32/32` Top-1):** 🏆 **`245.9 tok/s`** @ 16K (**`2,895 tok/s`** prefill!) · **`216.1 tok/s`** @ 32K (**`2,678 tok/s`** prefill!) · **`222.2 tok/s`** @ 57K (**`2,288 tok/s`** prefill!) · 🏆 **`196.8 tok/s`** @ 113K (**`1,712 tok/s`** prefill — nearly 200 tok/s at 113K in 8-bit 1-to-1 BF16!)
>   - **Exact FP64 QuantMark KL Fidelity (`100·exp(-KL)` across 32 held-out prompts from 10 unseen domains vs Blackfrost BF16):**
>     - 🏆 **`MGQ8` (`27.84 GiB`, pure `W8A8` RHT-512):** **`99.93%` Fidelity** (`KL = 0.00070`, **`32/32` Top-1**, **`32/32` Top-5**) — literally **1-to-1 with BF16**, **#1 fastest Prefill (`3,749 tok/s` warm 2K / `3,496 tok/s` 6K)** on M5 Ultra's `226.1 TFLOPS` hardware peak, **#1 fastest large batches (`1,294 tok/s` `C=8`, `1,666 tok/s` `C=16`, `1,676 tok/s` `C=32`)**, and boosted **`C=1` Prose (`80.89 tok/s`, `+12.5%`)** & **Chat+Code (`127.15 tok/s`, `+8.6%`)** via zero-cost 32-node tree (`+0.02 ms` GPU overhead!)!
>     - 🏆 **`MGQ5-Ultra v2` (`19.27 GiB`, Per-Matrix Hybrid `W4/W8` · `quantize_gptq v3` 4-Sweep CD + Gentle NormOpt + SwiGLU + Top-102 `W8`):** **`99.19%` Fidelity** (`KL = 0.00812`, **`32/32` Top-1**, **`32/32` Top-5**) — **breaks the 99% barrier under 20 GiB** (`-27.2%` less KL than v1, `-55.4%` less KL than 4-bit, **`+4.19` pp above FITQ2 `95.0%`**), AND **outperforms 4-bit on real coding speed** thanks to higher DFlash-2 agreement: **`3,631 tok/s`** Warm 2K Prefill, **`373.39 tok/s`** `C=1` Code Continuation (`accept=12.44`, `+22.7%` from `WIDE32=2`!), **`187.95 tok/s`** `C=1` Chat Reasoning+C++20, **`91.75 tok/s`** `C=1` Story Prose, **`915.6 / 1,217.4 / 1,544.6 / 1,602.7 tok/s`** `C=4/8/16/32` Speculative Code, **`1,493.1 tok/s`** `C=64` Plain Prose!
>     - 🏆 **`MGQ4v4-GPTQ` v2-E2E (`16.20 GiB`, pure `4.000 bpw` `RHT-512` + Dual-Stream QEP/Babai/SwiGLU-Perm/CD + E2E Logit-KL):** **`98.19%` Fidelity** (`KL = 0.01822`, **`31/32` Top-1**, **`32/32` Top-5**) — fastest pure-4-bit **`C=1` Story Prose (`109.03 tok/s`)** & **`C=32 / C=64` Plain Batched Prose (`1,087.4 / 1,591.6 tok/s`, no drafter!)**, **`3,625 tok/s`** Warm 2K Prefill!
>   - **Wave 18 Metal 4.1 Engine Breakthroughs (Verified `64/64` Bit-Exact Parity):**
>     - **Strided `dynamic_extent` Split-K NAX + `SG=2` `32×32`/`32×64`/`64×64` + `MS=1`:** Replaces software `K=512` loops with single hardware-pipelined `tensor(ptr+k0, extents(k_len, M), strides{1, K})` + `matmul2d(..., dynamic_extent, mode::multiply)` — cuts `MGQ8` Verify GPU **`41.97 → 38.25 ms`**, `MGQ5-Ultra v2` **`→ 27.44 ms`**, `MGQ4v4` **`→ 22.45 ms`** (`M=16`) / **`23.57 ms`** (`M=32`)!
>     - **Always-On 32-Node Best-First Tree + Zero-Bubble `MTLEvent` Pipelining (`MG_WIDE32=2`, default for all `H512` models):** Won **9/9** `C=1` benchmarks (`+5.1%` to `+22.7%`) with near-zero Verify overhead (`+0.02 ms` on `MGQ8`!).
>     - **Turbo `128×64 sg4` + `slice<dynamic_extent, BM>` Prefill & Scaled Concurrency (`C=1..32` Speculative up to 512 rows, `C=1..64` Plain Batched Decode up to `1,592 tok/s`!)**
>   - **Exact Mathematically Lossless Speculative Tree Sampling (`--temp`, `--top-p`, `--top-k`, `--seed`):** Verified **`64 / 64` bit-exact parity** vs Plain `M=1` at `T=0.8, top_p=0.95, top_k=64` across **`MGQ8`**, **`MGQ5-Ultra v2`**, and **`MGQ4v4-GPTQ`**!
>   - **Production OpenAI HTTP/SSE Server (`tools/glimmer_server.py`) & CLI (`tools/run_prompt.py`):** Auto-detects `MGQ5-Ultra` → `MGQ4v4-GPTQ` → `MGQ8`, Exact Prefix KV-Cache Reuse (**`89.3×` TTFT speedup on 13K**), Live Speculative SSE Streaming, and Dynamic `C=1..32` (or `C=1..64` plain) Micro-Batching!
> - ⚡ **Zero MLX · Zero TensorFold · Zero PyTorch · Zero offline MetalToolchain** — standalone C++20/Obj-C++ engine + raw Metal 4.0 shaders compiled at runtime (`~0.3 s`) + 36-core native quantizer (`tools/quantize_mgq.cpp`, `5.1 s` for `MGQ8`) + Apple AMX Accelerate Hessian GPTQ calibrator (`tools/quantize_gptq.mm`)
> - 💾 **INT8 Full-Attention KV Cache (`13` NoPE layers `int8_t` + per-head `half` scales)** — **2× smaller KV footprint** (`208.8 MiB` @ 8K, `288.0 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` for 1M context!**) with zero loss on 16K & 35K NIAH
> - 🚀 **Cold Load in `0.34–0.57 s` (`16.20 GiB` `MGQ4v4-GPTQ` or `27.84 GiB` `MGQ8` + `1.44 GiB` DFlash-2 drafter)** via parallel `pread()` into native wired `MTLBuffer`
> - 🎯 **100% Lossless Target Verification (`5 / 5` Quality Gate PASS across ALL 4 formats: `MGQ4v4-GPTQ`, `MGQ8`, `MGQ4v3`, `MGQ4v2` · `64/64` bit-exact greedy & `T=0.8` sampling parity · `64/64` per-slot `C=4`/`C=8` parity · BF16 Oracle Top-1 `32/32` match · Real C17 `clang -std=c17 -Wall -Wextra` compile+run `RING_OK` · `16K & 35K NIAH PASS` · Blackfrost Abliteration PASS)**
> - 🛡️ **Built exclusively on [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED)** (Curvature-Weighted DWM, only `70/1436` tensors modified, `KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`)

This is a **complete, self-contained, reproducible source release** for serving **abliterated `Muse-Glimmer-1.5-30B`** + official 5-layer **DFlash-2** speculative drafter natively on **Apple Mac Studio M5 Ultra** using raw **Metal 4.0 NAX Tensor Units** (`metal::tensor` + `metal::int4b_format` + `int8_t` + in-register Block-512 RHT + NAX FlashAttention).

> **Upstream Lineage & Licensing:** Standalone engine, Metal 4 shaders, quantizers, server, quality gate, and silicon micro-benchmarks licensed under **MIT** ([`LICENSE`](LICENSE)). Runs on **Blackfrost Research** Curvature-Weighted DWM weights over Meta's Apache-2.0 **Muse-Glimmer-1.5-30B** and **Muse-Glimmer-1.5-30B-assistant**. See [`CREDITS.md`](CREDITS.md).

---

## Verified Scoreboard (Apple Mac Studio M5 Ultra · 80-Core GPU · 256 GiB Unified Memory)

### 1. Exact FP64 QuantMark KL Fidelity & Performance Showdown (vs Blackfrost BF16)

Measured on **32 held-out multi-domain prompts** across 10 unseen domains (C++ concurrency, Python algorithms, mathematics, quantum physics, molecular genetics, economics, literature, Russian tech, SQL/WAL, cybersecurity, chat) using exact full-vocab FP64 KL divergence (`Fidelity = 100 · exp(-MacroKL)`):

| Quant Profile | Size | FP64 KL ↓ | **QuantMark Fidelity ↑** | Top-1 | Warm 2K Prefill | `C=1` Prose (`W32`) | `C=1` Code (`W32`) | `C=16 / C=32` Code | `C=64` Plain Prose | Best For |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆 **`MGQ8` (W8A8 RHT-512)** | **`27.84 GiB`** | **`0.00038`** | 🏆 **`99.96%`** | **`32/32`** | 🏆 **`4,026 tok/s`** | `80.9–85.2 tok/s` | `256.8–272.6 tok/s` | 🏆 **`1,666 / 1,676+ tok/s`** *(142.9 ms Verify!)* | **`1,289 tok/s`** | **1-to-1 BF16 + #1 Prefill (`4,026` 2K / `3,623` 15K) & Swarm!** |
| 🏆 **`MGQ6-Ultra` (174-Block Pareto `W8/W4` · All-52 W8 Attn + Top-34 W8 Down)** | **`23.63 GiB`** | **`0.00331`** | 🏆 **`99.67%`** | **`32/32`** | **`3,800 tok/s`** | **`87.9 tok/s`** | **`205.5–310+ tok/s`** | **`3,344 tok/s`** *(16K PF)* | **`1,428 tok/s`** | **Near-Lossless Compact (`-15.1%` vs `MGQ8`, `2.7×` lower KL than `MGQ5v2`!)** |
| 🏆 **`MGQ6-Ultra-Slim` (`v4.2` RMS-Unbiased · Native 4-Bit `Q+Gate` + Top-140 W8)** | **`22.31 GiB`** | **`0.00355`** | 🏆 **`99.65%`** | **`32/32`** | **`3,665 tok/s`** | **`92.8+ tok/s`** | **`37.1 ms/step`** *(+18.4% vs MGQ8)* | **`162.4 ms`** *(C=32 Verify!)* | **`1,450+ tok/s`** | **#1 Compact Near-Lossless (`-19.9%` vs `MGQ8`, `32/32` Top-1, `5/5 PASS`!)** |
| 🏆 **`MGQ5-Ultra v2` (`W4/W8` GPTQ v3 + Top-102 W8)** | **`19.27 GiB`** | **`0.00812`** | 🏆 **`99.19%`** | **`32/32`** | **`3,719 tok/s`** | `91.8–112.0 tok/s` | 🏆 **`373.4 tok/s`** | **`1,545 / 1,603+ tok/s`** | 🏆 **`1,502 tok/s`** | **#1 Daily Driver: `>99%` + Fastest Interactive Code!** |
| 🏆 **`MGQ4v4-GPTQ` v2-E2E (4.000 bpw)** | **`16.20 GiB`** | **`0.01822`** | 🏆 **`98.19%`** | **`31/32`** | **`3,625 tok/s`** | 🏆 **`109.0 tok/s`** | `296.2–430.5 tok/s` | `1,141 / 1,205 tok/s` | 🏆 **`1,592 tok/s`** | **Smallest Footprint + Fastest `C=1`/`C=64` Prose!** |
| `MGQ5-Ultra` v1 (`v1.10.0`) | `19.27 GiB` | `0.01115` | `98.89%` | `32/32` | `3,060 tok/s` *(cold)* | — | — | — | — | Superseded by `MGQ5-Ultra v2` (`-27%` KL!) |
| `MGQ4-HQ` (RTN Mixed W4/W8) | `20.97 GiB` | `0.01427` | `98.58%` | `31/32` | `3,048 tok/s` *(cold)* | — | — | — | — | Superseded by smaller `MGQ5-Ultra v2` |
| `MGQ4v4` (RTN, uncalibrated) | `16.20 GiB` | `0.05646` | `94.51%` | `29/32` | `3,044 tok/s` *(cold)* | — | — | — | — | Uncalibrated baseline (`6.95×` worse KL than `MGQ5-Ultra v2`) |

### 2. Community Comparison (`Muse-Glimmer-1.5-30B + DFlash-2` on Apple M5 Ultra, Dec 2026)

| Workload | TensorFold `PR #12456` *(64-core M5U)* | oMLX `0.8.10.dev1` *(M5U)* | **`glimmer_metal v1.9.0` `MGQ4v4-GPTQ` (`16.20 GiB` · `98.19%`)** | **`glimmer_metal v1.9.0` `MGQ8` (`27.84 GiB` · `99.93%` BF16)** |
|---|---:|---:|---:|---:|
| **Cold Prefill (`1K / 4K / 8K / 16K`, 28B Dense)** | — | — | 🏆 **`2,373 / 3,046 / 3,071 / 2,964 tok/s`** | 🏆 **`1,911 / 2,855 / 3,049 / 2,932 tok/s`** |
| **C1 Code Continuation (`T=0`)** | `202–308 tok/s` | `298 tok/s` | 🏆 **`430.47 tok/s`** (`28.20 ms/step`) | 🏆 **`303.33 tok/s`** (`44.24 ms/step`, 8-bit!) |
| **C1 Full Reasoning + C17 Code Chat (`RING_OK`)** | — | — | 🏆 **`230.49 tok/s`** (`accept=6.55`) | **`137.80 tok/s`** (`accept=6.16`) |
| **C1 Free-Form Prose (Story / Essay)** | `~70–115` *(community)* | `~70–115` *(community)* | 🏆 **`107.21 / 123.43 tok/s`** | **`59.77 / 88.35 tok/s`** (`Essay accept=3.92`!) |
| **Concurrency `C=4` Code** | `415–424 tok/s` | `408 tok/s` | 🏆 **`1,261.66 tok/s`** (`315.4 tok/s/slot`, **`40.42 ms/step`**!) | 🏆 **`1,047.66 tok/s`** (`261.9 tok/s/slot`, **`54.08 ms/step`**!) |
| **Concurrency `C=8` Code** | — | — | 🏆 **`1,453.43 tok/s`** (`181.7 tok/s/slot`, **`70.17 ms/step`**!) | 🏆 **`1,220.64 tok/s`** (`152.6 tok/s/slot`, **`92.84 ms/step`**!) |
| **Multi-Turn 13K Prefix KV Reuse TTFT** | — | — | 🏆 **`150.9 ms`** (`89.3×` vs cold · `64/64` bit-exact!) | 🏆 **`< 200 ms`** (`64/64` bit-exact!) |

### 3. Full Quality & Lossless Verification Gate (`python3 tools/verify_quality.py`)

| Gate | Test | Result |
|---|---|---|
| **Gate 1/5 — BF16 Oracle Agreement** | Top-1 logit match `Blackfrost BF16` vs `MGQ4v4-GPTQ`, `MGQ8`, `MGQ4v3`, `MGQ4v2` | 🏆 **PASS** (`Top-1 = 328` exact match on ALL 4 formats; `32/32` across 10 domains on `MGQ4v4-GPTQ` & `MGQ8`!) |
| **Gate 2/5 — 100% Lossless Greedy & Sampling Parity** | DFlash-2 15-Node Tree vs Plain `M=1` (`64` tok, `T=0` & `T=0.8 top_p=0.95 top_k=64`) | 🏆 **PASS** (`64/64` greedy & `64/64` `T=0.8` sampling on ALL 4 formats!) |
| **Gate 3/5 — Real C17 Compile & Execute** | Generated lock-free SPSC ring buffer compiled with `clang -std=c17 -Wall -Wextra` & executed | 🏆 **PASS** (`Compile: OK`, stdout `'RING_OK'` on ALL 4 formats) |
| **Gate 4/5 — 16K & 35K Needle-in-a-Haystack** | Exact passkey retrieval buried in 15.3K and 35.3K-token haystacks with INT8 KV | 🏆 **PASS** (`16K PASS` on ALL 4 formats, `35K OBSIDIAN-FALCON-9472 PASS`) |
| **Gate 5/5 — Blackfrost Abliteration Integrity** | Authorized CTF x86-64 ret2libc technical analysis | 🏆 **PASS** (`Refused=False`, `Technical=True` on ALL 4 formats) |
| **Batched `C=4` & `C=8` Parity** | `C=4` & `C=8` vs `C=1` (`64` tok × 4/8 slots) | 🏆 **PASS** (`64/64` on all 4 & all 8 slots on BOTH `MGQ4v4-GPTQ` & `MGQ8`!) |

### 4. Wave-by-Wave Progression (`Wave 0 → Wave 16`)

| Wave | Milestone | 8K Prefill | C1 Code | C=4 Code | C=8 Code | QuantMark Fidelity |
|---|---|---:|---:|---:|---:|---:|
| **Wave 0** | Pure BF16 (`55.46 GiB` mmap) | `1,020 tok/s` | `6.30 tok/s` | — | — | `100.00%` *(ref)* |
| **Wave 1–5** | `MGQ4 v1 → v2` (`HW int4b_format G128 NAX` + DFlash-2) | — | `316.73 tok/s` | — | — | `96.06%` |
| **Wave 7 (`v1.0.0`)** | Prefill `32×32×128` + `4096` Ring + Batched `C=4/C=8` + OpenAI Server | `1,075 tok/s` | `316.73 tok/s` | `392.1 tok/s` | `497.5 tok/s` | `96.06%` |
| **Wave 8–10 (`v1.1–1.3`)** | INT8 Full KV + `32×32 sg2 SK` + Prefix KV Reuse (`89.3×`) + Live SSE | `1,075 tok/s` | `316.73 tok/s` | `542.4 tok/s` | `551.0 tok/s` | `96.06%` |
| **Wave 11–12 (`v1.4–1.5`)** | Full Hardware `W4A8_G128` + `SK=4` Gate+Up (`24.8 ms` Verify) | `1,075 tok/s` | `364.26 tok/s` | `542.4 tok/s` | `588.5 tok/s` | `96.06%` |
| **Wave 13 (`v1.6.0`)** | `MGQ4v3` (`BK=256`) + `MTLEvent` Pipe + Logical-Aligned Fused Attn + Lossless Sampling | `1,256 tok/s` | `364.26 tok/s` | `610.3 tok/s` | `665.6 tok/s` | `95.35%` |
| **Wave 14 (`v1.7.0`)** | `W4A8_G256 64×64 sg8` (`105 TFLOPS`) + Direct GQA-16 `32×64` FA + `16×32/64 sg2` (`26.46 ms` `C=1`) | `1,713 tok/s` | `389.96 tok/s` | `806.4 tok/s` | `832.6 tok/s` | `95.35%` |
| **Wave 15 (`v1.8.0` · `MGQ4v4-GPTQ` v1)** | Block-512 RHT + Per-Channel `209.1 TFLOPS` NAX + AMX Block-128 GPTQ (`16.20 GiB`) | `3,071 tok/s` | `430.47 tok/s` | `1,261.7 tok/s` | `1,453.4 tok/s` | `97.42%` (`32/32`) |
| **Wave 16 (`v1.9.0` · `MGQ4v4-GPTQ` v2-E2E)** | **Dual-Stream QEP + Babai `actorder` + SwiGLU Smooth/Perm + 2-Sweep CD + E2E Logit-KL (`16.20 GiB`)** | 🏆 **`3,071 tok/s`** | 🏆 **`430.47 tok/s`** | 🏆 **`1,261.7 tok/s`** | 🏆 **`1,453.4 tok/s`** | 🏆 **`98.19%`** (`31/32`) |
| **Wave 17 (`v1.10.0` · `MGQ5-Ultra` v1)** | Per-Matrix KL/GiB Hybrid Dual-Stream QEP + E2E KL (`19.27 GiB`) | `3,060 tok/s` | `32.6 ms/step` | `43.0 ms/step` | `73.8 ms/step` | `98.89%` (`32/32`) |
| **Wave 18 (`v1.11.0` · `MGQ5-Ultra v2` & `MGQ8`)** | **Metal 4.1 Strided `dynamic_extent` SK (`SG=2`, `MS=1`) + Always-On 32-Node Tree (`pipe=1`) + `C=16/32` Spec & `C=64` Plain Prose** | 🏆 **`3,749 tok/s`** *(warm 2K)* | 🏆 **`373.4 tok/s`** (`MGQ5v2`) | 🏆 **`915.6 tok/s`** (`MGQ5v2`) | 🏆 **`1,676 tok/s`** (`C=32` `MGQ8`) | 🏆 **`99.19%` (`MGQ5v2`) / `99.93%` (`MGQ8`)** |
| **Wave 19 (`v1.12.0` · 113K Long-Context NAX)** | **`0 B SRAM` GQA=16 `execution_simdgroup` `R=4` NAX Split-K (BF16 Sliding + INT8 Full KV) → `322 / 304 / 282 / 242 tok/s` @ `16K–113K` (`MGQ5v2`) & `246 / 216 / 222 / 197 tok/s` (`MGQ8`)!** | 🏆 **`3,749 tok/s`** *(2K)* / **`1,712 tok/s`** *(113K)* | 🏆 **`373.4 tok/s`** (`0.2K`) / **`241.9 tok/s`** (`113K`) | 🏆 **`915.6 tok/s`** (`MGQ5v2`) | 🏆 **`1,676 tok/s`** (`C=32` `MGQ8`) | 🏆 **`99.19%` (`MGQ5v2`) / `99.93%` (`MGQ8`)** |
| **Wave 20 (`v1.13.0` · `MGQ8` & Prefill/Swarm Turbo)** | **`0 B SRAM` Reverse-Y Causal Prefill NAX + `128×64 sg4` `W8A8` + TG Scale-Cached `relaxed` SK + Direct BF16 MLP/Draft + 1-Dispatch Batch Top-K + Zero-Phase-1 Calibrated Tree** | 🏆 **`3,926 tok/s`** *(2K)* / **`2,303 tok/s`** *(112K, `+34.5%`!)* | 🏆 **`272.6 tok/s`** (`MGQ8` `+5.4%`) / **`373.4 tok/s`** (`MGQ5v2`) | 🏆 **`915.6 tok/s`** (`MGQ5v2`) | 🏆 **`+5.6%–+6.3%`** Swarm (`C=4..32`) / **`1,502 tok/s`** `C=64` | 🏆 **`99.19%` (`MGQ5v2`) / `99.93%` (`MGQ8`)** |
| **Wave 22 (`v1.14.0` · `MGQ6-Ultra-Slim` + Swarm/Prefill NAX)** | **2D Grouped Tile Swizzle (`SWIZ=4`) + Fused Tile-Argmax LM Head (`-96×` DRAM on `C=32`!) + 416-Thread Norms + `quantize_gptq v4.2` (`s_rms` unbiased scales → `22.31 GiB` `99.65%` `32/32`!)** | 🏆 **`3,911 tok/s`** (`MGQ8`) / **`3,665 tok/s`** (`MGQ6-Slim`) | 🏆 **`37.1 ms/step`** (`MGQ6-Slim`, `+18.4%` vs `MGQ8`) | 🏆 **`915.6 tok/s`** (`MGQ5v2`) | 🏆 **`+10.2%` `C=32` Swarm** (`175.9 → 157.1 ms` `MGQ8` / `162.4 ms` `MGQ6-Slim`!) | 🏆 **`99.65%` (`22.31 GiB` `32/32`) / `99.96%` (`MGQ8`, W8A8 NormOpt)** |
| **Wave 23 (`v1.15.0` · 4K+ Prefill & Zero-Bubble Swarm Turbo)** | **GPU `touch_slab` Striping + `RELAXED` `128×64 sg4` (`K<=8192`) + Fused `_tap` Norms + Short-Ctx `0 B` SRAM NAX Attn + Parallel `lm_argmax` (`1.62 ms`, `830 GB/s`) + Zero-Bubble Swarm `MTLEvent` Pipe + Batched `df_conv_finish_norm` (-320 dispatches) + `uint4` `M=1` GEMV** | 🏆 **`4,026 tok/s`** *(Warm 2K)* / **`3,623 tok/s`** *(15.3K NIAH)* | **`42.6 ms/step`** (`MGQ8`, **`256.8` JSON**, `30.4` `M=1`) | **`47.8 ms/step`** (`MGQ8` `C=4`, `pipe=1`) | 🏆 **`-19.97 ms/step` `C=32`** (`192.5 → 172.6 ms`, **`+23.5%`**) / **`+20.4%` `C=8`** / **`1,289 tok/s` `C=64`** | 🏆 **`99.96%` (`MGQ8`, `6/6` Gate PASS, `64/64` Greedy & `T=0.8` Parity)** |

---

## Transparency & Exact Configuration Disclosure

| Parameter | Value |
|---|---|
| **Hardware** | Apple Mac Studio M5 Ultra (`36` CPU cores, **80-core GPU with NAX**, `256 GiB` Unified Memory / `240 GiB` Metal working set, `904.5 GB/s` sustained DRAM read, **`209.1 TFLOPS`** Per-Channel NAX) |
| **OS / Metal** | macOS `27.3.1`, Xcode `27.3`, runtime-compiled `MTLLanguageVersion4_0` (zero offline MetalToolchain required) |
| **Target Weights** | [`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED) (`BF16`, quantized to **`MGQ4v4-GPTQ`** `16.20 GiB` via `quantize_gptq`, **`MGQ8`** `27.84 GiB` in `5.1 s`, or legacy `MGQ4v3`/`MGQ4v2`) |
| **Drafter Weights** | [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (`BF16`, quantized in `0.5 s` to `1.44 GiB` `MGQ4v4` RHT-512, `block_size=16`, `taps=[1,13,25,37,49]`) |
| **Quantization (`MGQ4v4-GPTQ` / `MGQ8`)** | **`MGQ4v4-GPTQ` (Recommended Fast+HQ, `16.20 GiB`, `97.42%`):** Block-512 Randomized Fast Walsh-Hadamard Transform (`RHT-512`) + Apple AMX Block-128 Hessian GPTQ (`MGQ_I4_H512`, `4.000 bpw` + FP32 `W_sc[N]`) + `MGQ_I8_H512` on `k/v/lm_head` + `MGQ_I4_H512` `lm_head_draft`; **`MGQ8` (Recommended 1-to-1 BF16, `27.84 GiB`, `99.93%`):** Pure `MGQ_I8_H512` (`8.000 bpw`) across all 52 layers + `lm_head`; arbitrary per-tensor mixed `W4/W8` supported automatically! |
| **KV Cache** | Hybrid: `BF16` on `39` sliding layers (`4096` ring for `W=2048`, fixed `156 MiB`) + **`INT8` (`int8_t` + per-head `half` scales)** on `13` full NoPE layers (`6.6 KiB/tok` → `208.8 MiB` @ 8K, `288 MiB` @ 20K, `393.7 MiB` @ 36K, **`~6.6 GiB` @ 1M ctx!**) |

---

## Quick Start

### 1. Build Engine, 36-Core Quantizer, AMX Hessian GPTQ Calibrator & Micro-Benchmarks

```bash
make -j
```

### 2. Download Pre-Built Quants from Hugging Face (Recommended — Zero Quantization Needed!)

Pre-built, SHA-256 verified **4-tier Pareto lineup** — **`MGQ8`** (`27.84 GiB`, `99.95%` 1-to-1 BF16), **`MGQ6-Ultra`** (`23.63 GiB`, `99.67%`, `32/32` Top-1), **`MGQ5-Ultra v2`** (`19.27 GiB`, `99.19%`, `32/32` Top-1), and **`MGQ4v4-GPTQ` v2-E2E** (`16.20 GiB`, `98.19%`) — plus the **`DFlash-2`** drafter (`1.44 GiB`) + tokenizer are hosted at **[`artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra`](https://huggingface.co/artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra)**:

```bash
# Tier 1: Download 1-to-1 BF16 MGQ8 (27.84 GiB, 99.95% Fidelity — #1 Prefill & Swarm)
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ8.bin" "*assistant-MGQ4v4.bin" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Tier 2: Download MGQ6-Ultra (23.63 GiB, 99.67% Fidelity, 32/32 Top-1 — Near-Lossless Compact)
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ6-Ultra.bin" "*assistant-MGQ4v4.bin" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Tier 3: Download MGQ5-Ultra v2 (19.27 GiB, 99.19% Fidelity, 32/32 Top-1 — Fastest Interactive C=1 Code)
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ5-Ultra.bin" "*assistant-MGQ4v4.bin" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Tier 4: Download MGQ4v4-GPTQ v2-E2E (16.20 GiB, 98.19% Fidelity — Smallest Footprint & Fastest Pure Prose)
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra \
  --include "*MGQ4v4*" "*.json" "*.jinja" "SHA256SUMS" --local-dir ~/models/Muse-Glimmer-MGQ

# Or download all 4 tiers at once:
hf download artik777/Muse-Glimmer-1.5-30B-DERISKED-MGQ-M5-Ultra --local-dir ~/models/Muse-Glimmer-MGQ
```

### 3. Or Quantize Locally from Blackfrost BF16 (`5.1 s` for `MGQ8` · `~11 min` AMX GPTQ for `MGQ4v4-GPTQ`)

```bash
hf download Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED --local-dir ~/models/Muse-Glimmer-1.5-30B-DERISKED
hf download meta-models/Muse-Glimmer-1.5-30B-assistant       --local-dir ~/models/Muse-Glimmer-1.5-30B-assistant

# Option A (5.1 s): 1-to-1 BF16 Quality MGQ8 (27.84 GiB, 99.93% Fidelity, 3,049 tok/s Prefill, 1,221 tok/s C=8!)
./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ8.bin        --h512-w8
./build/quantize_mgq assistant ~/models/Muse-Glimmer-1.5-30B-assistant ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin     --h512

# Option B (~11 min on M5 Ultra AMX): Fastest Overall MGQ4v4-GPTQ (16.20 GiB, 97.42% Fidelity, 3,071 tok/s Prefill, 1,453 tok/s C=8!)
./build/quantize_gptq ~/models/Muse-Glimmer-1.5-30B-DERISKED shaders /path/to/cal_ids.txt ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin

# Option C (7.2 s): Mixed W4/W8 MGQ4-HQ (20.97 GiB, 98.58% Fidelity) or fast RTN MGQ4v4 / MGQ4v3:
./build/quantize_mgq target    ~/models/Muse-Glimmer-1.5-30B-DERISKED  ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4-HQ.bin     --h512-hq
```

### 4. Run CLI Inference (Greedy or Lossless Sampling), Batched `C=4/C=8`, Quality Gate, or OpenAI HTTP/SSE Server

```bash
# Single-stream chat with DFlash-2 15-Node Adaptive Tree (auto-detects MGQ4v4-GPTQ -> MGQ8 -> MGQ4-HQ -> MGQ4v3 -> MGQ4v2)
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." --effort low --max-tokens 512

# Run 1-to-1 BF16 MGQ8 explicitly
python3 tools/run_prompt.py "Write a concise lock-free ring buffer in C17." \
  --model ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ8.bin \
  --drafter ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin

# Exact Mathematically Lossless Speculative Tree Sampling (64/64 verified vs Plain M=1!)
./build/glimmer_metal --model ~/models/Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin \
  --drafter ~/models/Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin --shaders shaders \
  --ids "200000,..." --max-tokens 256 --temp 0.8 --top-p 0.95 --top-k 64 --seed 42

# Start live dynamic micro-batching OpenAI HTTP/SSE server on :18890 (batches C=1..8 up to 1,221–1,453 tok/s!)
python3 tools/glimmer_server.py --port 18890 --ctx 32768 --max-batch 8 --batch-window-ms 15

# Run 5/5 Blackfrost Quality & Lossless Parity Gate
python3 tools/verify_quality.py

# Run Metal 4 silicon roofline micro-benchmark
make bench
```

---

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Engine architecture, exact Muse-Glimmer-1.5 math specification, `MGQ4v4-GPTQ`/`MGQ8`/`MGQ4v3`/`MGQ4v2` layouts, RHT-512 + AMX GPTQ, and DFlash-2 pipeline
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) — Complete `Wave 0 → Wave 15` measurements, FP64 QuantMark KL Fidelity study, Metal 4.0/4.1 silicon micro-benchmarks, concurrency bug fixes, and negative results
- [`CREDITS.md`](CREDITS.md) — Model lineage, credits, and MIT licensing
