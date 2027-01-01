#!/usr/bin/env python3
"""
Standalone Dynamic Micro-Batching + Prefix KV-Reuse + Live SSE-Streaming + Native Tool-Calling
OpenAI HTTP server for Muse-Glimmer-1.5-30B-DERISKED on Apple Mac Studio M5 Ultra.

Features:
  - Zero cold load via persistent `build/glimmer_metal --worker`
  - Automatic Exact Prefix KV-Cache Reuse on multi-turn & long-context requests (up to 89x lower TTFT!)
  - Real-time chunk-by-chunk SSE streaming (~35 ms inter-chunk latency via STREAM protocol!)
  - Full OpenAI `tools` / `<atem:function_calls>` tool-calling (streaming & non-streaming, Pi-ready!)
  - Dynamic C=1..32 micro-batching into `generate_batch_greedy` (up to 1,676 tok/s aggregate!)

Endpoints:
  GET  /health
  GET  /v1/stats
  GET  /v1/models
  POST /v1/chat/completions  (stream=true/false, tools, max_tokens, reasoning_effort, chat_template_kwargs)
  POST /v1/completions       (raw prompt continuation, stream=true/false, max_tokens)
"""
import argparse
import collections
import html
import http.server
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from transformers import AutoTokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = os.path.expanduser("~/models")

_MSG_HDR_RE = re.compile(r"(?:<\|start\|>assistant)?\s*to=([^\s<]+)<\|message\|>", flags=re.S)
_INVOKE_RE = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', flags=re.S)
_PARAM_RE = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', flags=re.S)


def _normalize_messages(messages):
    """Normalize OpenAI messages for Muse-Glimmer's chat_template.jinja (dict tool_call arguments)."""
    out = []
    for m in messages:
        nm = dict(m)
        tcs = nm.get("tool_calls")
        if tcs:
            ntcs = []
            for tc in tcs:
                ntc = dict(tc)
                fn = dict(ntc.get("function") or {})
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except Exception:
                        fn["arguments"] = {"raw": args}
                elif not isinstance(args, dict):
                    fn["arguments"] = {}
                ntc["function"] = fn
                ntcs.append(ntc)
            nm["tool_calls"] = ntcs
        out.append(nm)
    return out


def _build_tool_param_types(tools):
    """Map tool_name -> {param_name: schema_type} for accurate ATEM parameter coercion."""
    schema_map = {}
    if not tools:
        return schema_map
    for t in tools:
        if isinstance(t, dict) and t.get("type") == "namespace":
            ns = t.get("name", "")
            for m in t.get("tools") or []:
                fn = m.get("function", m) if isinstance(m, dict) else {}
                name = f"{ns}.{fn.get('name', '')}" if ns else fn.get("name", "")
                props = (fn.get("parameters") or {}).get("properties") or {}
                schema_map[name] = {k: v.get("type", "string") for k, v in props.items() if isinstance(v, dict)}
        elif isinstance(t, dict):
            fn = t.get("function", t)
            name = fn.get("name", "")
            props = (fn.get("parameters") or {}).get("properties") or {}
            schema_map[name] = {k: v.get("type", "string") for k, v in props.items() if isinstance(v, dict)}
    return schema_map


def _coerce_param(val, ptype):
    if ptype == "string":
        return val
    s = val.strip()
    if ptype in ("integer", "number", "boolean", "array", "object") or isinstance(ptype, list):
        try:
            return json.loads(s)
        except Exception:
            if ptype == "boolean":
                if s.lower() == "true":
                    return True
                if s.lower() == "false":
                    return False
            return val
    return val


def _parse_atem_calls(body, param_types=None):
    calls = []
    for m in _INVOKE_RE.finditer(body):
        fn_name = html.unescape(m.group(1)).strip()
        inner = m.group(2)
        ptypes = (param_types or {}).get(fn_name, {})
        args = {}
        for pm in _PARAM_RE.finditer(inner):
            pk = html.unescape(pm.group(1))
            pv = pm.group(2)
            args[pk] = _coerce_param(pv, ptypes.get(pk, "string"))
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": fn_name, "arguments": json.dumps(args, ensure_ascii=False)},
        })
    return calls


def _strip_end_tokens(text):
    return re.sub(r"(<\|eom\|>|<\|eot\|>|<\|end\|>).*$", "", text, flags=re.S)


def parse_glimmer_turn(raw, param_types=None):
    """Parse full Muse-Glimmer multi-channel turn into (reasoning, content, tool_calls)."""
    matches = list(_MSG_HDR_RE.finditer(raw))
    if not matches:
        return "", _strip_end_tokens(raw).strip(), []

    reasoning_parts = []
    content_parts = []
    tool_calls = []

    for i, m in enumerate(matches):
        recip = m.group(1).strip()
        start = m.end()
        end = matches[i + 1].start() if (i + 1) < len(matches) else len(raw)
        body = _strip_end_tokens(raw[start:end])

        if recip == "self":
            reasoning_parts.append(body)
        elif recip in ("user", "commentary"):
            if "<atem:function_calls>" in body:
                before, _, rest = body.partition("<atem:function_calls>")
                if before.strip():
                    content_parts.append(before)
                tool_calls.extend(_parse_atem_calls(rest, param_types))
            else:
                content_parts.append(body)
        else:
            # Tool recipient (e.g. to=bash, to=read, etc.)
            parsed = _parse_atem_calls(body, param_types)
            if parsed:
                tool_calls.extend(parsed)
            elif body.strip() and "<atem:" not in body:
                content_parts.append(body)

    reasoning = "\n".join(p for p in reasoning_parts if p)
    content = "\n".join(p for p in content_parts if p)
    return reasoning, content, tool_calls


def parse_glimmer_stream_visible(raw):
    """Extract only safe-to-stream (reasoning, visible_content) from partial raw output."""
    matches = list(_MSG_HDR_RE.finditer(raw))
    if not matches:
        # Hold back while channel header (" to=self<|message|>") is still arriving
        stripped = raw.lstrip()
        if not stripped or stripped.startswith(("to", "t", "<|")):
            return "", ""
        return "", _strip_end_tokens(raw)

    r_parts = []
    c_parts = []
    for i, m in enumerate(matches):
        recip = m.group(1).strip()
        start = m.end()
        is_last = (i + 1 == len(matches))
        end = matches[i + 1].start() if not is_last else len(raw)
        body = raw[start:end]
        # Strip complete end tokens; on the last open chunk, hold back any trailing partial `<|...` or `<atem:...`
        body = _strip_end_tokens(body)
        if is_last:
            for marker in ("<|", "<atem:"):
                idx = body.rfind(marker)
                if idx != -1 and (marker == "<atem:" or len(body) - idx <= 12):
                    body = body[:idx]
            if body.endswith("<"):
                body = body[:-1]
        if recip == "self":
            r_parts.append(body)
        elif recip in ("user", "commentary"):
            if "<atem:" in body:
                body = body.split("<atem:", 1)[0]
            c_parts.append(body)

    return "\n".join(p for p in r_parts if p), "\n".join(p for p in c_parts if p)


class PendingJob:
    __slots__ = ("ids", "max_tokens", "ignore_eos", "is_chat", "param_types", "stream_q", "event", "result", "error")

    def __init__(self, ids, max_tokens, ignore_eos, is_chat, param_types=None, stream_q=None):
        self.ids = ids
        self.max_tokens = int(max_tokens)
        self.ignore_eos = bool(ignore_eos)
        self.is_chat = bool(is_chat)
        self.param_types = param_types or {}
        self.stream_q = stream_q  # if set, receives live ("chunk", [ids]) and ("done", meta) tuples!
        self.event = threading.Event()
        self.result = None
        self.error = None


class GlimmerWorker:
    def __init__(self, bin_path, model_path, drafter_path, shader_dir, tokenizer_dir,
                 max_ctx, max_batch=8, batch_window_ms=15.0):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir)
        self.max_ctx = int(max_ctx)
        self.max_batch = max(1, min(64 if not drafter_path else 32, int(max_batch)))
        self.batch_window_s = max(0.0, float(batch_window_ms) / 1000.0)

        cmd = [bin_path, "--worker", "--model", model_path, "--shaders", shader_dir, "--ctx", str(max_ctx)]
        if drafter_path:
            cmd += ["--drafter", drafter_path]
        print(f"[server] Launching persistent GPU worker (ctx={max_ctx}, max_batch={self.max_batch}, window={batch_window_ms:.0f}ms): {' '.join(cmd)}", flush=True)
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
            "total_cached_prefix_tokens": 0,
            "last_batch_size": 0,
            "last_agg_decode_tok_s": 0.0,
            "peak_agg_decode_tok_s": 0.0,
        }
        self._stop = False
        self.thread = threading.Thread(target=self._dispatch_loop, daemon=True)
        self.thread.start()

    def shutdown(self):
        self._stop = True
        with self.cond:
            self.cond.notify_all()
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except Exception:
                    self.proc.kill()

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
                if self.queue[0].stream_q is not None:
                    job = self.queue.popleft()
                    batch = [job]
                else:
                    if self.max_batch > 1 and self.batch_window_s > 0.0 and len(self.queue) < self.max_batch:
                        deadline = time.monotonic() + self.batch_window_s
                        while len(self.queue) < self.max_batch:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            self.cond.wait(timeout=rem)
                    batch = []
                    while self.queue and len(batch) < self.max_batch:
                        if self.queue[0].stream_q is not None and batch:
                            break
                        batch.append(self.queue.popleft())
                    # Keep batched M_tot = C*16 divisible by 32 (even C) for full H512 NAX path
                    if len(batch) > 1 and (len(batch) % 2 == 1):
                        self.queue.appendleft(batch.pop())

            try:
                if len(batch) == 1 and batch[0].stream_q is not None:
                    self._run_stream(batch[0])
                elif len(batch) == 1:
                    self._run_single(batch[0])
                else:
                    self._run_batch(batch)
            except Exception as e:
                for job in batch:
                    job.error = e
                    if job.stream_q is not None:
                        job.stream_q.put(("error", str(e)))
                    job.event.set()

    def _run_stream(self, job):
        csv = ",".join(str(i) for i in job.ids)
        self.proc.stdin.write(f"STREAM {job.max_tokens} {1 if job.ignore_eos else 0} {csv}\n")
        self.proc.stdin.flush()
        gen_count = 0
        ttft_ms = dec_tps = accept = 0.0
        cached_toks = 0
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Worker pipe closed")
            line = line.strip()
            if line.startswith("CHUNK "):
                chunk_ids = [int(x) for x in line[6:].split(",") if x]
                gen_count += len(chunk_ids)
                job.stream_q.put(("chunk", chunk_ids))
            elif line.startswith("DONE "):
                parts = line.split(" ")
                ttft_ms = float(parts[1])
                dec_tps = float(parts[2])
                accept = float(parts[3])
                cached_toks = int(parts[4]) if len(parts) > 4 else 0
                break
            elif line.startswith("ERROR "):
                raise RuntimeError(line)

        with self.stats_lock:
            self.stats["total_requests"] += 1
            self.stats["total_batches"] += 1
            self.stats["total_completion_tokens"] += gen_count
            self.stats["total_cached_prefix_tokens"] += cached_toks
            self.stats["last_batch_size"] = 1
            self.stats["last_agg_decode_tok_s"] = dec_tps
            self.stats["peak_agg_decode_tok_s"] = max(self.stats["peak_agg_decode_tok_s"], dec_tps)

        job.stream_q.put(("done", {
            "prompt_tokens": len(job.ids),
            "cached_prefix_tokens": cached_toks,
            "completion_tokens": gen_count,
            "ttft_ms": ttft_ms,
            "decode_tps": dec_tps,
            "mean_accept": accept,
        }))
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
                parts = line.split(" ", 5)
                ttft_ms = float(parts[1])
                dec_tps = float(parts[2])
                accept = float(parts[3])
                cached_toks = int(parts[4])
                gen_ids = [int(x) for x in parts[5].split(",") if x] if len(parts) > 5 else []
                break
            elif line.startswith("ERROR "):
                raise RuntimeError(line)

        with self.stats_lock:
            self.stats["total_requests"] += 1
            self.stats["total_batches"] += 1
            self.stats["total_completion_tokens"] += len(gen_ids)
            self.stats["total_cached_prefix_tokens"] += cached_toks
            self.stats["last_batch_size"] = 1
            self.stats["last_agg_decode_tok_s"] = dec_tps
            self.stats["peak_agg_decode_tok_s"] = max(self.stats["peak_agg_decode_tok_s"], dec_tps)

        job.result = self._format_output(job, gen_ids, ttft_ms, dec_tps, dec_tps, accept, 1, cached_toks)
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
            job.result = self._format_output(job, gen_ids, prefill_ms, slot_tps, agg_tps, accept, len(batch), 0)
            job.event.set()

        with self.stats_lock:
            self.stats["total_requests"] += len(batch)
            self.stats["total_batches"] += 1
            self.stats["total_completion_tokens"] += tot_comp
            self.stats["last_batch_size"] = len(batch)
            self.stats["last_agg_decode_tok_s"] = agg_tps
            self.stats["peak_agg_decode_tok_s"] = max(self.stats["peak_agg_decode_tok_s"], agg_tps)

    def _format_output(self, job, gen_ids, ttft_ms, slot_tps, agg_tps, accept, batch_size, cached_toks):
        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        if job.is_chat:
            reasoning, content, tool_calls = parse_glimmer_turn(raw, job.param_types)
        else:
            reasoning, content, tool_calls = "", self.tok.decode(gen_ids, skip_special_tokens=True), []
        return {
            "prompt_tokens": len(job.ids),
            "cached_prefix_tokens": cached_toks,
            "completion_tokens": len(gen_ids),
            "ttft_ms": ttft_ms,
            "decode_tps": slot_tps,
            "agg_decode_tps": agg_tps,
            "batch_size": batch_size,
            "mean_accept": accept,
            "reasoning_content": reasoning,
            "content": content,
            "tool_calls": tool_calls,
        }

    def encode_chat(self, messages, reasoning_effort="low", tools=None, enable_thinking=True):
        if reasoning_effort not in ("low", "medium", "high", "xhigh"):
            reasoning_effort = "low"
        norm_msgs = _normalize_messages(messages)
        kwargs = dict(tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort)
        if tools:
            kwargs["tools"] = tools
        text = self.tok.apply_chat_template(norm_msgs, **kwargs)
        if enable_thinking is False and not tools:
            text += " to=user<|message|>"
        ids = self.tok.encode(text, add_special_tokens=False)
        if not ids or ids[0] != 200000:
            ids = [200000] + ids
        return ids

    def generate_chat(self, messages, max_tokens=2048, reasoning_effort="low",
                      tools=None, enable_thinking=True, ignore_eos=False):
        ids = self.encode_chat(messages, reasoning_effort=reasoning_effort, tools=tools, enable_thinking=enable_thinking)
        ptypes = _build_tool_param_types(tools)
        return self._submit(ids, max_tokens, ignore_eos, is_chat=True, param_types=ptypes)

    def stream_chat(self, messages, max_tokens=2048, reasoning_effort="low",
                    tools=None, enable_thinking=True, ignore_eos=False):
        q = queue.Queue()
        ids = self.encode_chat(messages, reasoning_effort=reasoning_effort, tools=tools, enable_thinking=enable_thinking)
        ptypes = _build_tool_param_types(tools)
        job = PendingJob(ids, max_tokens, ignore_eos, is_chat=True, param_types=ptypes, stream_q=q)
        with self.cond:
            self.queue.append(job)
            self.cond.notify_all()
        return q, ptypes, (enable_thinking is False and not tools)

    def generate_raw(self, prompt, max_tokens=256, ignore_eos=False):
        ids = self.tok.encode(prompt, add_special_tokens=True)
        return self._submit(ids, max_tokens, ignore_eos, is_chat=False)

    def _submit(self, ids, max_tokens, ignore_eos, is_chat, param_types=None):
        job = PendingJob(ids, max_tokens, ignore_eos, is_chat, param_types=param_types)
        with self.cond:
            self.queue.append(job)
            self.cond.notify_all()
        job.event.wait()
        if job.error is not None:
            raise job.error
        return job.result


def _extract_thinking_opts(req):
    ctk = req.get("chat_template_kwargs") or {}
    enable_thinking = ctk.get("enable_thinking", ctk.get("thinking", True))
    effort = ctk.get("reasoning_effort") or req.get("reasoning_effort")
    if enable_thinking is False:
        return False, "low"
    effort_map = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
    return True, effort_map.get(str(effort).lower() if effort else "high", "high")


def make_handler(worker, model_name):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": model_name, "ctx": worker.max_ctx, "max_batch": worker.max_batch, "prefix_kv_reuse": True})
            elif self.path == "/v1/stats":
                self._send_json(200, worker.get_stats())
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_name,
                        "object": "model",
                        "owned_by": "blackfrost-artik777",
                        "max_model_len": worker.max_ctx,
                    }],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 8192)
            ignore_eos = bool(req.get("ignore_eos", False))
            stream = bool(req.get("stream", False))
            stream_opts = req.get("stream_options") or {}
            include_usage = bool(stream_opts.get("include_usage", False))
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
                        "prompt_tokens_details": {"cached_tokens": res["cached_prefix_tokens"]},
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
            tools = req.get("tools") or None
            enable_thinking, effort = _extract_thinking_opts(req)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"

            if not stream:
                try:
                    res = worker.generate_chat(
                        msgs, max_tokens=max_tok, reasoning_effort=effort,
                        tools=tools, enable_thinking=enable_thinking, ignore_eos=ignore_eos,
                    )
                except Exception as e:
                    self._send_json(500, {"error": {"message": str(e)}})
                    return
                msg = {"role": "assistant", "content": res["content"] if res["content"] else (None if res["tool_calls"] else "")}
                if res["reasoning_content"]:
                    msg["reasoning_content"] = res["reasoning_content"]
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                finish = "tool_calls" if res["tool_calls"] else "stop"
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": res["cached_prefix_tokens"]},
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

            # TRUE LIVE SSE STREAMING (~35-44 ms per speculative chunk, full tool_calls + usage support!)
            try:
                sq, ptypes, forced_user_prefix = worker.stream_chat(
                    msgs, max_tokens=max_tok, reasoning_effort=effort,
                    tools=tools, enable_thinking=enable_thinking, ignore_eos=ignore_eos,
                )
            except Exception as e:
                self._send_json(500, {"error": {"message": str(e)}})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def emit(delta, finish=None, extra=None):
                chunk = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if extra:
                    chunk.update(extra)
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            emit({"role": "assistant"})
            all_ids = []
            prev_reasoning = ""
            prev_content = ""
            prefix_str = " to=user<|message|>" if forced_user_prefix else ""
            while True:
                kind, payload = sq.get()
                if kind == "chunk":
                    all_ids.extend(payload)
                    raw = prefix_str + worker.tok.decode(all_ids, skip_special_tokens=False)
                    r_now, c_now = parse_glimmer_stream_visible(raw)
                    if len(r_now) > len(prev_reasoning):
                        emit({"reasoning_content": r_now[len(prev_reasoning):]})
                        prev_reasoning = r_now
                    if len(c_now) > len(prev_content):
                        emit({"content": c_now[len(prev_content):]})
                        prev_content = c_now
                elif kind == "done":
                    raw = prefix_str + worker.tok.decode(all_ids, skip_special_tokens=False)
                    r_fin, c_fin, tool_calls = parse_glimmer_turn(raw, ptypes)
                    if len(r_fin) > len(prev_reasoning):
                        emit({"reasoning_content": r_fin[len(prev_reasoning):]})
                    if len(c_fin) > len(prev_content):
                        emit({"content": c_fin[len(prev_content):]})
                    for idx, tc in enumerate(tool_calls):
                        emit({"tool_calls": [{
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }]})
                    finish = "tool_calls" if tool_calls else "stop"
                    usage_obj = {
                        "prompt_tokens": payload["prompt_tokens"],
                        "completion_tokens": payload["completion_tokens"],
                        "total_tokens": payload["prompt_tokens"] + payload["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": payload["cached_prefix_tokens"]},
                    }
                    emit({}, finish=finish, extra={"timings": payload})
                    if include_usage:
                        uchunk = {
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [], "usage": usage_obj,
                        }
                        self.wfile.write(f"data: {json.dumps(uchunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    break
                elif kind == "error":
                    emit({}, finish="error", extra={"error": payload})
                    break
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main():
    candidates = [
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ8.bin",        "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin", "Muse-Glimmer-1.5-30B-DERISKED-MGQ8"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ5-Ultra.bin",  "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin", "Muse-Glimmer-1.5-30B-DERISKED-MGQ5-Ultra"),
        ("Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ.bin", "Muse-Glimmer-1.5-30B-assistant-MGQ4v4.bin", "Muse-Glimmer-1.5-30B-DERISKED-MGQ4v4-GPTQ"),
    ]
    def_m = os.path.join(DEFAULT_MODELS, candidates[0][0])
    def_d = os.path.join(DEFAULT_MODELS, candidates[0][1])
    def_n = candidates[0][2]
    for m_name, d_name, tag in candidates:
        mp = os.path.join(DEFAULT_MODELS, m_name)
        dp = os.path.join(DEFAULT_MODELS, d_name)
        if os.path.exists(mp) and os.path.exists(dp):
            def_m, def_d, def_n = mp, dp, tag
            break

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18890)
    ap.add_argument("--model", default=def_m)
    ap.add_argument("--drafter", default=def_d)
    ap.add_argument("--tokenizer", default=os.path.join(DEFAULT_MODELS, "Muse-Glimmer-1.5-30B-DERISKED"))
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--batch-window-ms", type=float, default=15.0)
    ap.add_argument("--model-name", default=def_n)
    args = ap.parse_args()

    worker = GlimmerWorker(
        os.path.join(REPO_ROOT, "build", "glimmer_metal"),
        args.model, args.drafter, os.path.join(REPO_ROOT, "shaders"), args.tokenizer,
        args.ctx, max_batch=args.max_batch, batch_window_ms=args.batch_window_ms,
    )
    srv = http.server.ThreadingHTTPServer((args.host, args.port), make_handler(worker, args.model_name))

    def _sig_handler(signum, frame):
        print(f"[server] Received signal {signum}, shutting down cleanly...", flush=True)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    print(f"[server] Listening on http://{args.host}:{args.port}/v1/chat/completions (model={args.model_name}, ctx={args.ctx}, max_batch={args.max_batch}, live_sse=True, tools=True, prefix_kv_reuse=True)", flush=True)
    try:
        srv.serve_forever()
    finally:
        worker.shutdown()


if __name__ == "__main__":
    main()
