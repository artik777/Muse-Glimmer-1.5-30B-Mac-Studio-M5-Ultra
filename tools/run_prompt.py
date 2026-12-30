#!/usr/bin/env python3
"""Encode prompt using Blackfrost Muse-Glimmer-1.5 tokenizer & chat template, run glimmer_metal, decode reply."""
import argparse
import os
import subprocess
import sys
from transformers import AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_ROOT = os.path.expanduser("~/models")
BIN = os.path.join(REPO_ROOT, "build", "glimmer_metal")
SHADERS = os.path.join(REPO_ROOT, "shaders")

def _default_pair():
    candidates = [
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ5-Ultra.bin",  "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin", "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ8.bin",        "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ4-HQ.bin",     "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ4v3.bin",      "Muse-Glimmer-1.5-30B-assistant-MGQ4v3.bin"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin",      "Muse-Glimmer-1.5-30B-assistant-MGQ4v2.bin"),
    ]
    for m_name, d_name in candidates:
        mp = os.path.join(DEFAULT_MODEL_ROOT, m_name)
        dp = os.path.join(DEFAULT_MODEL_ROOT, d_name)
        if os.path.exists(mp) and os.path.exists(dp):
            return mp, dp
    return (
        os.path.join(DEFAULT_MODEL_ROOT, "Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin"),
        os.path.join(DEFAULT_MODEL_ROOT, "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin"),
    )

def main():
    def_model, def_drafter = _default_pair()
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="Write a concise lock-free ring buffer in C17.")
    ap.add_argument("--tokenizer", default=os.path.join(DEFAULT_MODEL_ROOT, "Muse-Glimmer-1.5-30B-DERISKED"))
    ap.add_argument("--model", default=def_model)
    ap.add_argument("--drafter", default=def_drafter)
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--effort", default="low", choices=["off", "low", "medium", "high", "xhigh"])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", action="store_true", help="Pass raw text without chat template")
    ap.add_argument("--top5", action="store_true")
    ap.add_argument("--ignore-eos", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if args.raw:
        ids = tok.encode(args.prompt, add_special_tokens=True)
    else:
        msgs = [{"role": "user", "content": args.prompt}]
        try:
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=args.effort
            )
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        # Note: Glimmer chat_template already emits BOS token; avoid duplicate BOS!
        ids = tok.encode(text, add_special_tokens=False)
        if not ids or ids[0] != 200000:
            ids = [200000] + ids

    ids_csv = ",".join(str(i) for i in ids)
    cmd = [BIN, "--shaders", SHADERS, "--model", args.model, "--ids", ids_csv, "--max-tokens", str(args.max_tokens), "--ctx", str(args.ctx)]
    if not args.no_draft and args.drafter:
        cmd += ["--drafter", args.drafter]
    if args.top5:
        cmd.append("--top5")
    if args.ignore_eos:
        cmd.append("--ignore-eos")
    if args.temp > 0.0:
        cmd += ["--temp", str(args.temp), "--top-p", str(args.top_p), "--top-k", str(args.top_k), "--seed", str(args.seed)]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    if proc.returncode != 0:
        sys.exit(proc.returncode)

    for line in proc.stdout.splitlines():
        if line.startswith("Generated IDs:"):
            gen_ids = [int(x) for x in line.split(":", 1)[1].strip().split()]
            print("\n=== Decoded Text (raw tokens) ===")
            print(tok.decode(gen_ids, skip_special_tokens=False))
            break

if __name__ == "__main__":
    main()
