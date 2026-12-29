#!/usr/bin/env python3
"""
Standalone OpenAI-compatible HTTP/SSE server for Muse-Glimmer-1.5-30B-DERISKED on Mac Studio M5 Ultra.
Uses a single persistent pre-warmed `build/glimmer_metal --worker` process (0 ms model load per request!).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions  (supports stream=true/false, max_tokens, reasoning_effort=low|medium|high|xhigh)
"""
import argparse
import http.server
import json
import os
import re
import subprocess
import threading
import time
import uuid
from transformers import AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = os.path.expanduser("~/models")

class GlimmerWorker:
    def __init__(self, bin_path, model_path, drafter_path, shader_dir, tokenizer_dir, max_ctx):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        cmd = [bin_path, "--worker", "--model", model_path, "--shaders", shader_dir, "--ctx", str(max_ctx)]
        if drafter_path:
            cmd += ["--drafter", drafter_path]
        print(f"[server] Launching persistent GPU worker: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("glimmer_metal worker exited unexpectedly")
            line = line.strip()
            print(f"[worker] {line}", flush=True)
            if line == "READY":
                break

    def generate(self, messages, max_tokens=512, reasoning_effort="low"):
        if reasoning_effort not in ("low", "medium", "high", "xhigh"):
            reasoning_effort = "low"
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
        )
        ids = self.tok.encode(text, add_special_tokens=False)
        if not ids or ids[0] != 200000:
            ids = [200000] + ids
        csv = ",".join(str(i) for i in ids)

        with self.lock:
            self.proc.stdin.write(f"{int(max_tokens)} 0 {csv}\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("Worker pipe closed")
                line = line.strip()
                if line.startswith("RESULT "):
                    parts = line.split(" ", 4)
                    ttft_ms = float(parts[1])
                    dec_tps = float(parts[2])
                    accept = float(parts[3])
                    gen_ids = [int(x) for x in parts[4].split(",") if x] if len(parts) > 4 else []
                    break
                elif line.startswith("ERROR "):
                    raise RuntimeError(line)

        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        reasoning, content = self._split_channels(raw)
        return {
            "prompt_tokens": len(ids),
            "completion_tokens": len(gen_ids),
            "ttft_ms": ttft_ms,
            "decode_tps": dec_tps,
            "mean_accept": accept,
            "reasoning_content": reasoning,
            "content": content,
        }

    @staticmethod
    def _split_channels(raw):
        # Muse-Glimmer channel format:
        #   " to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eom|>"
        reasoning = ""
        content = raw
        m_user = re.search(r"to=user<\|message\|>(.*)", raw, flags=re.S)
        m_self = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|$)", raw, flags=re.S)
        if m_self:
            reasoning = m_self.group(1).strip()
        if m_user:
            content = re.sub(r"(<\|eom\|>|<\|end\|>|<\|eot\|>).*$", "", m_user.group(1), flags=re.S).strip()
        elif m_self:
            content = ""
        else:
            content = re.sub(r"(<\|eom\|>|<\|end\|>|<\|eot\|>).*$", "", raw, flags=re.S).strip()
        return reasoning, content


def make_handler(worker, model_name):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name})
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_name, "object": "model", "owned_by": "blackfrost-artik777"}],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            msgs = req.get("messages", [])
            max_tok = int(req.get("max_tokens", req.get("max_completion_tokens", 512)))
            effort = req.get("reasoning_effort", "low")
            stream = bool(req.get("stream", False))

            res = worker.generate(msgs, max_tokens=max_tok, reasoning_effort=effort)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                msg = {"role": "assistant", "content": res["content"]}
                if res["reasoning_content"]:
                    msg["reasoning_content"] = res["reasoning_content"]
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "timings": {
                        "ttft_ms": res["ttft_ms"],
                        "decode_tok_s": res["decode_tps"],
                        "mean_accept": res["mean_accept"],
                    },
                })
                return

            # SSE streaming response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            def emit(delta, finish=None):
                chunk = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()

            emit({"role": "assistant"})
            if res["reasoning_content"]:
                emit({"reasoning_content": res["reasoning_content"]})
            if res["content"]:
                emit({"content": res["content"]})
            emit({}, finish="stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18890)
    ap.add_argument("--model", default=os.path.join(DEFAULT_MODELS, "Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2.bin"))
    ap.add_argument("--drafter", default=os.path.join(DEFAULT_MODELS, "Muse-Glimmer-1.5-30B-assistant-MGQ4v2.bin"))
    ap.add_argument("--tokenizer", default=os.path.join(DEFAULT_MODELS, "Muse-Glimmer-1.5-30B-DERISKED"))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--model-name", default="Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2")
    args = ap.parse_args()

    worker = GlimmerWorker(
        os.path.join(REPO_ROOT, "build", "glimmer_metal"),
        args.model, args.drafter, os.path.join(REPO_ROOT, "shaders"), args.tokenizer, args.ctx
    )
    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_name))
    print(f"[server] Listening on http://{args.host}:{args.port}/v1/chat/completions (model={args.model_name})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
