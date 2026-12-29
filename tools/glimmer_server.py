#!/usr/bin/env python3
"""
Standalone Dynamic Micro-Batching OpenAI-compatible HTTP/SSE server for
Muse-Glimmer-1.5-30B-DERISKED on Apple Mac Studio M5 Ultra.

Uses a single persistent pre-warmed `build/glimmer_metal --worker` process (0 ms cold load!)
with automatic C=1..8 dynamic micro-batching into `generate_batch_greedy` (up to 515–842 tok/s aggregate!).

Endpoints:
  GET  /health
  GET  /v1/stats
  GET  /v1/models
  POST /v1/chat/completions  (stream=true/false, max_tokens, reasoning_effort=low|medium|high|xhigh)
  POST /v1/completions       (raw prompt continuation, stream=true/false, max_tokens)
"""
import argparse
import collections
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


class PendingJob:
    __slots__ = ("ids", "max_tokens", "ignore_eos", "is_chat", "event", "result", "error")

    def __init__(self, ids, max_tokens, ignore_eos, is_chat):
        self.ids = ids
        self.max_tokens = int(max_tokens)
        self.ignore_eos = bool(ignore_eos)
        self.is_chat = bool(is_chat)
        self.event = threading.Event()
        self.result = None
        self.error = None


class GlimmerWorker:
    def __init__(self, bin_path, model_path, drafter_path, shader_dir, tokenizer_dir,
                 max_ctx, max_batch=8, batch_window_ms=15.0):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.max_batch = max(1, min(8, int(max_batch)))
        self.batch_window_s = max(0.0, float(batch_window_ms) / 1000.0)

        cmd = [bin_path, "--worker", "--model", model_path, "--shaders", shader_dir, "--ctx", str(max_ctx)]
        if drafter_path:
            cmd += ["--drafter", drafter_path]
        print(f"[server] Launching persistent GPU worker (max_batch={self.max_batch}, window={batch_window_ms:.0f}ms): {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("glimmer_metal worker exited unexpectedly")
            line = line.strip()
            print(f"[worker] {line}", flush=True)
            if line == "READY":
                break

        self.queue = collections.deque()
        self.cond = threading.Condition()
        self.stats_lock = threading.Lock()
        self.stats = {
            "total_requests": 0,
            "total_batches": 0,
            "total_completion_tokens": 0,
            "last_batch_size": 0,
            "last_agg_decode_tok_s": 0.0,
            "peak_agg_decode_tok_s": 0.0,
        }
        self._stop = False
        self.thread = threading.Thread(target=self._dispatch_loop, daemon=True)
        self.thread.start()

    def get_stats(self):
        with self.stats_lock:
            return dict(self.stats)

    def _dispatch_loop(self):
        while not self._stop:
            with self.cond:
                while not self.queue and not self._stop:
                    self.cond.wait()
                if self._stop:
                    return
                # Brief micro-batch coalescing window when concurrent requests arrive
                if self.max_batch > 1 and self.batch_window_s > 0.0 and len(self.queue) < self.max_batch:
                    deadline = time.monotonic() + self.batch_window_s
                    while len(self.queue) < self.max_batch:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        self.cond.wait(timeout=rem)
                batch = []
                while self.queue and len(batch) < self.max_batch:
                    batch.append(self.queue.popleft())

            try:
                if len(batch) == 1:
                    self._run_single(batch[0])
                else:
                    self._run_batch(batch)
            except Exception as e:
                for job in batch:
                    job.error = e
                    job.event.set()

    def _run_single(self, job):
        csv = ",".join(str(i) for i in job.ids)
        self.proc.stdin.write(f"{job.max_tokens} {1 if job.ignore_eos else 0} {csv}\n")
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

        with self.stats_lock:
            self.stats["total_requests"] += 1
            self.stats["total_batches"] += 1
            self.stats["total_completion_tokens"] += len(gen_ids)
            self.stats["last_batch_size"] = 1
            self.stats["last_agg_decode_tok_s"] = dec_tps
            self.stats["peak_agg_decode_tok_s"] = max(self.stats["peak_agg_decode_tok_s"], dec_tps)

        job.result = self._format_output(job, gen_ids, ttft_ms, dec_tps, dec_tps, accept, 1)
        job.event.set()

    def _run_batch(self, batch):
        max_tok = max(j.max_tokens for j in batch)
        ignore_eos = any(j.ignore_eos for j in batch)
        semi_csv = ";".join(",".join(str(i) for i in j.ids) for j in batch)
        self.proc.stdin.write(f"BATCH {max_tok} {1 if ignore_eos else 0} {semi_csv}\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Worker pipe closed")
            line = line.strip()
            if line.startswith("BATCH_RESULT "):
                parts = line.split(" ", 6)
                c = int(parts[1])
                prefill_ms = float(parts[2])
                agg_tps = float(parts[3])
                slot_tps = float(parts[4])
                accept = float(parts[5])
                slot_csvs = parts[6].split(";") if len(parts) > 6 else [""] * c
                break
            elif line.startswith("ERROR "):
                raise RuntimeError(line)

        tot_comp = 0
        for s, job in enumerate(batch):
            raw_csv = slot_csvs[s] if s < len(slot_csvs) else ""
            gen_ids = [int(x) for x in raw_csv.split(",") if x][:job.max_tokens]
            tot_comp += len(gen_ids)
            job.result = self._format_output(job, gen_ids, prefill_ms, slot_tps, agg_tps, accept, len(batch))
            job.event.set()

        with self.stats_lock:
            self.stats["total_requests"] += len(batch)
            self.stats["total_batches"] += 1
            self.stats["total_completion_tokens"] += tot_comp
            self.stats["last_batch_size"] = len(batch)
            self.stats["last_agg_decode_tok_s"] = agg_tps
            self.stats["peak_agg_decode_tok_s"] = max(self.stats["peak_agg_decode_tok_s"], agg_tps)

    def _format_output(self, job, gen_ids, ttft_ms, slot_tps, agg_tps, accept, batch_size):
        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        if job.is_chat:
            reasoning, content = self._split_channels(raw)
        else:
            reasoning, content = "", self.tok.decode(gen_ids, skip_special_tokens=True)
        return {
            "prompt_tokens": len(job.ids),
            "completion_tokens": len(gen_ids),
            "ttft_ms": ttft_ms,
            "decode_tps": slot_tps,
            "agg_decode_tps": agg_tps,
            "batch_size": batch_size,
            "mean_accept": accept,
            "reasoning_content": reasoning,
            "content": content,
        }

    def generate_chat(self, messages, max_tokens=512, reasoning_effort="low", ignore_eos=False):
        if reasoning_effort not in ("low", "medium", "high", "xhigh"):
            reasoning_effort = "low"
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
        )
        ids = self.tok.encode(text, add_special_tokens=False)
        if not ids or ids[0] != 200000:
            ids = [200000] + ids
        return self._submit(ids, max_tokens, ignore_eos, is_chat=True)

    def generate_raw(self, prompt, max_tokens=256, ignore_eos=False):
        ids = self.tok.encode(prompt, add_special_tokens=True)
        return self._submit(ids, max_tokens, ignore_eos, is_chat=False)

    def _submit(self, ids, max_tokens, ignore_eos, is_chat):
        job = PendingJob(ids, max_tokens, ignore_eos, is_chat)
        with self.cond:
            self.queue.append(job)
            self.cond.notify_all()
        job.event.wait()
        if job.error is not None:
            raise job.error
        return job.result

    @staticmethod
    def _split_channels(raw):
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
                self._send_json(200, {"status": "ok", "model": model_name, "max_batch": worker.max_batch})
            elif self.path == "/v1/stats":
                self._send_json(200, worker.get_stats())
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_name, "object": "model", "owned_by": "blackfrost-artik777"}],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            max_tok = int(req.get("max_tokens", req.get("max_completion_tokens", 512)))
            ignore_eos = bool(req.get("ignore_eos", False))
            stream = bool(req.get("stream", False))
            created = int(time.time())

            if self.path == "/v1/completions":
                prompt = req.get("prompt", "")
                res = worker.generate_raw(prompt, max_tokens=max_tok, ignore_eos=ignore_eos)
                cid = f"cmpl-{uuid.uuid4().hex[:16]}"
                self._send_json(200, {
                    "id": cid,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": res["content"], "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                    },
                    "timings": {
                        "batch_size": res["batch_size"],
                        "ttft_ms": res["ttft_ms"],
                        "decode_tok_s": res["decode_tps"],
                        "agg_decode_tok_s": res["agg_decode_tps"],
                        "mean_accept": res["mean_accept"],
                    },
                })
                return

            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return

            msgs = req.get("messages", [])
            effort = req.get("reasoning_effort", "low")
            res = worker.generate_chat(msgs, max_tokens=max_tok, reasoning_effort=effort, ignore_eos=ignore_eos)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"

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
                        "batch_size": res["batch_size"],
                        "ttft_ms": res["ttft_ms"],
                        "decode_tok_s": res["decode_tps"],
                        "agg_decode_tok_s": res["agg_decode_tps"],
                        "mean_accept": res["mean_accept"],
                    },
                })
                return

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
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--batch-window-ms", type=float, default=15.0)
    ap.add_argument("--model-name", default="Muse-Glimmer-1.5-30B-DERISKED-MGQ4v2")
    args = ap.parse_args()

    worker = GlimmerWorker(
        os.path.join(REPO_ROOT, "build", "glimmer_metal"),
        args.model, args.drafter, os.path.join(REPO_ROOT, "shaders"), args.tokenizer,
        args.ctx, max_batch=args.max_batch, batch_window_ms=args.batch_window_ms,
    )
    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_name))
    print(f"[server] Listening on http://{args.host}:{args.port}/v1/chat/completions (max_batch={args.max_batch})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
