# Credits & Upstream Lineage

This repository contains a standalone, from-scratch C++20 / Objective-C++ and raw Metal 4.0 (`MTLLanguageVersion4_0` + NAX `metal::tensor` / `metal::int4b_format`) inference engine for Apple Silicon (**Mac Studio M5 Ultra**, 80-core GPU, 256 GiB Unified Memory).

## Models & Weights

- **Base Architecture & DFlash-2 Drafter:** Meta (`meta-models/Muse-Glimmer-1.5-30B` and `meta-models/Muse-Glimmer-1.5-30B-assistant`, Apache-2.0) — hybrid 52-layer dense transformer (`39` sliding-window `W=2048` + `13` full-attention NoPE layers, `GQA=16`, `H=6656`, `I=19968`, `vocab=202,048`) with 5-layer DFlash-2 block-diffusion speculative drafter (`block_size=16`, `target_layer_ids=[1, 13, 25, 37, 49]`).
- **Abliterated / De-risked Base Weights:** **Blackfrost Research** ([`Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED`](https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED), Apache-2.0) — Curvature-Weighted DWM modifying only `70 / 1,436` tensors (`KL = 0.0106`, `DFLASH-2 READY`, HumanEval `99.39%`, SecEval `88.67%`, Cyber-10 `10/10`).

## Ecosystem References & Benchmarks

- **TensorFold (`PR #12456`)** and **oMLX (`0.8.10.dev1`)** — public Apple M5 Ultra community performance baselines for `Muse-Glimmer-1.5-30B + DFlash-2`.
- **FITQ 2.0 (`Morrowmake/fitq`)** — open-source trellis quantization reference tracked for future ultra-high-fidelity `3.75 bpw` comparison.

## Engine Code License

All original engine, shader, quantizer, and micro-benchmark source files in this repository are released under the **MIT License** ([`LICENSE`](LICENSE)).
