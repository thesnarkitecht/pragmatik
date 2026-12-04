"""OpenAI-compatible server for ERNIE 5.5 Flash on the Mac tensor-parallel engine.

Launch one process per Mac (mlx.launch); rank 0 serves HTTP:
  POST /v1/chat/completions   (stream or not; tools; reasoning_content; chat_template_kwargs)
  POST /v1/completions        (raw prompt text)
  GET  /v1/models, /health

Every rank runs the same generation loop in lock step. Rank 0 broadcasts each job (prompt token ids,
max tokens) and, once per speculative cycle, a stop flag (client gone or stop string seen). Idle
ranks wait on a heartbeat broadcast every 100 ms so no GPU kernel spins on the network for long.

Decoding is greedy with DSpark speculation (temperature / top_p are accepted and ignored).
Prompt reuse: the cache is snapshotted at each prompt end; a new prompt that extends a snapshot's
tokens only reads its new suffix (agents resend the whole conversation every turn).
"""
import argparse
import fcntl
import json
import os
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
import numpy as np

from .model import Cache, step, commit
from .spec import GAMMA, prefill_spec
from .prompt_lookup import PromptLookup
from .run import build, load_dr
from .protocol.encoding_ernie import render_chat, MISSING
from .protocol.decoding_ernie import parse_completion, CompletionParseError

MODEL_ID = "ERNIE-5.5-Flash-Preview"
END_ID, MASK_ID_TOK, THINK_END_ID, CALL_ID = 8, 2, 20, 17
HDR = 8                                   # broadcast header: [cmd, n_prompt, max_new, reserved...]
CMD_IDLE, CMD_JOB, CMD_QUIT = 0, 1, 2


# ----------------------------------------------------------------------------- engine (all ranks)

class Engine:
    def __init__(self):
        lock_dir = os.path.expanduser("~/.cache/hexa")
        os.makedirs(lock_dir, exist_ok=True)
        self._lock = open(os.path.join(lock_dir, "ernie-inference.lock"), "a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError("Another ERNIE server or latency benchmark is using this Mac") from None
        # Return unused GPU buffers to macOS while keeping active weights and KV resident.
        mx.set_cache_limit(8 * 1024 ** 3)
        self.cfg, self.comm, self.m = build()
        self.dr = load_dr(self.cfg, self.comm, self.m)
        self.snaps = []                   # [(tokens, pos, layers, draft, anchor)] of one buffer lineage
        self.system_snap = None

    def bcast(self, arr):
        """rank 0's float32 array to everyone (others pass zeros of the same shape)."""
        return np.array(self.comm.sum(mx.array(arr, dtype=mx.float32))) if self.comm.size > 1 else np.asarray(arr, np.float32)

    # --- prompt reading with reuse
    def _snapshot(self, cache, tokens, anchor):
        self.snaps.append((list(tokens), cache.pos, [dict(l) for l in cache.layers], list(cache.draft), anchor))
        self.snaps = self.snaps[-4:]

    def _restore(self, s):
        tokens, pos, layers, draft, anchor = s
        c = Cache(self.cfg)
        c.pos = pos
        c.layers = [dict(l) for l in layers]
        c.draft = list(draft)
        return c, anchor

    def prefill(self, prompt):
        best = None
        candidates = ([self.system_snap] if self.system_snap is not None else []) + self.snaps
        for s in candidates:
            n = len(s[0])
            if n <= len(prompt) and prompt[:n] == s[0] and (best is None or n > len(best[0])):
                best = s
        m, dr = self.m, self.dr
        if best is None:
            self.snaps = []                                     # new buffer lineage
            self.system_snap = None
            # Drop references to the old KV buffers before allocating a fresh lineage.
            candidates.clear()
            s = None
            cache = Cache(self.cfg)
            # The template starts with the system instructions and tool schemas,
            # followed by END. Save that exact boundary for sibling questions.
            boundary = 0
            if len(prompt) > 2048 and prompt[0] == MASK_ID_TOK and END_ID in prompt:
                boundary = prompt.index(END_ID) + 1
            if 2048 <= boundary < len(prompt):
                first = prefill_spec(m, dr, cache, prompt[:boundary])
                self._snapshot(cache, prompt[:boundary], first)
                self.system_snap = self.snaps.pop()
                anchor = prefill_spec(m, dr, cache, prompt[boundary:])
            else:
                anchor = prefill_spec(m, dr, cache, prompt)
            reused = 0
        else:
            # anything newer than this snapshot shares its in-place buffers past its end: drop it
            self.snaps = [s for s in self.snaps if s[1] <= best[1]]
            cache, anchor = self._restore(best)
            reused = len(best[0])
            rest = prompt[reused:]
            if rest:
                anchor = prefill_spec(m, dr, cache, rest)
        self._snapshot(cache, prompt, anchor)
        return cache, anchor, reused

    def generate(self, prompt, max_new, on_tokens, stop_check):
        """Speculative greedy generation. on_tokens(list) is called on rank 0 per cycle; stop_check()
        (rank 0) returns True to stop early. Every rank returns the generated ids."""
        # Hermes sends small independent title requests in between main-agent turns.
        # Keep the agent's cache alive while servicing one bounded auxiliary job.
        if (len(prompt) + max_new <= 2048 and self.snaps and len(self.snaps[-1][0]) >= 2048):
            saved = self.snaps, self.system_snap
            self.snaps, self.system_snap = [], None
            try:
                return self._generate(prompt, max_new, on_tokens, stop_check)
            finally:
                self.snaps, self.system_snap = saved
        return self._generate(prompt, max_new, on_tokens, stop_check)

    def _generate(self, prompt, max_new, on_tokens, stop_check):
        m, dr = self.m, self.dr
        cache, anchor, reused = self.prefill(prompt)
        gen = [int(anchor.item())]
        if self.comm.rank == 0:
            on_tokens(gen[:], reused)
        lookup = PromptLookup(prompt, GAMMA)
        while len(gen) < max_new and gen[-1] not in (END_ID, MASK_ID_TOK):
            flag = self.bcast(np.array([1.0 if (self.comm.rank == 0 and stop_check()) else 0.0]))
            if flag[0] > 0:
                break
            p = cache.pos
            d = dr.propose_block(cache, anchor, gen, lookup)
            out, caps = step(m, mx.concatenate([anchor.reshape(1).astype(mx.int32), d]), cache, capture=True)
            mx.eval(out, d)
            o, dd = np.array(out), np.array(d)
            k = 0
            while k < GAMMA and dd[k] == o[k]:
                k += 1
            new = [int(t) for t in dd[:k]] + [int(o[k])]
            # stop at the first end token inside the accepted run
            for j, t in enumerate(new):
                if t in (END_ID, MASK_ID_TOK):
                    new = new[:j + 1]
                    break
            new = new[:max_new - len(gen)]
            # Only inputs through the penultimate emitted token belong to
            # conversation history, including when EOS cuts a verified block.
            consumed = len(new)
            commit(m, cache, consumed)
            dr.append_ctx(cache, caps[:consumed], p)
            gen.extend(new)
            anchor = out[consumed - 1:consumed]
            if self.comm.rank == 0:
                on_tokens(new, None)
        if len(gen) > 1:
            self._snapshot(cache, prompt + gen[:-1], anchor)
        return gen

    def select_ane(self, enabled):
        if self.dr.ane_enabled != enabled:
            self.snaps = []
            self.system_snap = None
        self.dr.ane_enabled = enabled
        self.dr.ane_blocks = 0

    def ane_receipts(self):
        if self.dr.ane_enabled:
            counts = self.comm.gather(mx.array([[self.dr.ane_blocks]], dtype=mx.float32))
            return [int(n) for n in np.asarray(counts).ravel()]
        return []

    def follower_loop(self):
        while True:
            h = self.bcast(np.zeros(HDR, np.float32))
            cmd = int(h[0])
            if cmd == CMD_QUIT:
                return
            if cmd == CMD_JOB:
                n, max_new = int(h[1]), int(h[2])
                toks = self.bcast(np.zeros(n, np.float32)).astype(np.int64).tolist()
                self.select_ane(bool(h[3]))
                self.generate(toks, max_new, None, None)
                self.ane_receipts()


# ----------------------------------------------------------------------------- rank 0: jobs and HTTP

class Job:
    def __init__(self, tokens, max_new):
        self.tokens, self.max_new = tokens, max_new
        self.q = queue.Queue()
        self.cancel = False
        self.stop_hit = False


def leader_loop(eng, jobs):
    while True:
        try:
            job = jobs.get(timeout=0.1)
        except queue.Empty:
            eng.bcast(np.array([CMD_IDLE] + [0] * (HDR - 1), np.float32))
            continue
        if job is None:
            eng.bcast(np.array([CMD_QUIT] + [0] * (HDR - 1), np.float32))
            return
        eng.bcast(np.array([CMD_JOB, len(job.tokens), job.max_new, int(job.ane_draft)] + [0] * (HDR - 4), np.float32))
        eng.bcast(np.array(job.tokens, np.float32))
        t0 = time.time()
        try:
            eng.select_ane(job.ane_draft)
            gen = eng.generate(job.tokens, job.max_new, lambda toks, reused: job.q.put(("tok", toks, reused)),
                               lambda: job.cancel or job.stop_hit)
            job.ane_blocks = eng.ane_receipts()
            job.q.put(("done", gen, time.time() - t0))
        except Exception as e:                                  # keep serving; report to the client
            job.q.put(("error", repr(e), 0))


class Tok:
    def __init__(self, path):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(path)

    def encode_rendered(self, rendered):
        ids = []
        for s in rendered.segments:
            ids += self.t.encode(s.text, add_special_tokens=False).ids
        return ids

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)


def make_handler(jobs, tok, args, rank_count=1):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            print("[http]", fmt % a, flush=True)

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                info = {"id": MODEL_ID, "object": "model", "owned_by": "hexa", "tensor_parallel_size": rank_count}
                if args.max_context:
                    info["max_model_len"] = args.max_context
                self._json(200, {"object": "list", "data": [info]})
            elif self.path.startswith("/health"):
                self._json(200, {"status": "ok", "tensor_parallel_size": rank_count})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except Exception as e:
                return self._json(400, {"error": {"message": f"bad json: {e}"}})
            if not isinstance(body,dict) or type(body.get("ane_draft",False)) is not bool:
                return self._json(400, {"error":{"message":"ane_draft must be a boolean"}})
            if body.get("model", MODEL_ID) != MODEL_ID:
                return self._json(404, {"error": {"type": "invalid_request_error", "code": "model_not_found",
                                                  "message": f"This endpoint serves {MODEL_ID}"}})
            self.ane_draft = body.get("ane_draft",False)
            self.ane_blocks = []
            path = self.path.rstrip("/")
            if path in ("/v1/chat/completions", "/chat/completions"):
                return self.chat(body)
            if path in ("/v1/completions", "/completions"):
                return self.completion(body)
            self._json(404, {"error": {"message": "not found"}})

        # --- shared streaming machinery
        def _run(self, tokens, max_new, stops, emit):
            """Queue a job and feed (event, payload) to emit(); returns (gen ids, seconds, reused)."""
            job = Job(tokens, max_new)
            job.ane_draft = self.ane_draft
            jobs.put(job)
            gen, reused = [], 0
            text_sent = ""
            while True:
                kind, a, b = job.q.get()
                if kind == "error":
                    raise RuntimeError(a)
                if kind == "done":
                    self.ane_blocks = job.ane_blocks
                    return gen, b, reused
                if b is not None:
                    reused = b
                gen.extend(a)
                if emit is not None:
                    try:
                        emit(gen)
                    except (BrokenPipeError, ConnectionResetError):
                        job.cancel = True
                if stops:
                    txt = tok.decode(gen)
                    if any(s in txt for s in stops):
                        job.stop_hit = True

        def _sse(self, obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()

        def _fits_context(self, prompt, max_new):
            if max_new > 0 and prompt and (not args.max_context or len(prompt) + max_new <= args.max_context):
                return True
            self._json(400, {"error": {"type": "invalid_request_error", "message":
                       f"Received {len(prompt)} prompt tokens and {max_new} requested output tokens. "
                       f"Both must be positive and their sum must fit the context limit ({args.max_context or 'unlimited'})."}})
            return False

        def _sse_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def chat(self, body):
            msgs = body.get("messages") or []
            tools = body.get("tools") or None
            kw = dict(body.get("chat_template_kwargs") or {})
            if "reasoning_effort" in body and "reasoning_effort" not in kw:
                kw["reasoning_effort"] = body["reasoning_effort"]
            if kw.get("reasoning_effort") == "none" and kw.get("enable_thinking") is not True:
                kw["enable_thinking"] = False
                kw.pop("reasoning_effort")
            try:
                rendered = render_chat(msgs, tools, add_generation_prompt=True,
                                       enable_thinking=kw.get("enable_thinking"),
                                       reasoning_effort=kw.get("reasoning_effort", MISSING),
                                       options={k: v for k, v in kw.items() if k not in ("enable_thinking", "reasoning_effort")} or None)
            except Exception as e:
                return self._json(400, {"error": {"message": f"cannot render messages: {e}"}})
            prompt = tok.encode_rendered(rendered)
            max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or args.max_tokens)
            if not self._fits_context(prompt, max_new):
                return
            stops = body.get("stop") or []
            stops = [stops] if isinstance(stops, str) else stops
            rid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream"))
            think_open = rendered.text.endswith("<ernie:think>")
            state = {"sent_r": "", "sent_c": "", "tool": False}

            def split(ids):
                """(reasoning text, content text, inside tool block) of the ids so far."""
                ids = list(ids)
                r_ids, c_ids = (ids, []) if think_open else ([], ids)
                if think_open and THINK_END_ID in ids:
                    j = ids.index(THINK_END_ID)
                    r_ids, c_ids = ids[:j], ids[j + 1:]
                tool = CALL_ID in c_ids
                if tool:
                    c_ids = c_ids[:c_ids.index(CALL_ID)]
                c_ids = [t for t in c_ids if t not in (END_ID, MASK_ID_TOK)]
                r_ids = [t for t in r_ids if t not in (END_ID, MASK_ID_TOK)]
                return tok.decode(r_ids), tok.decode(c_ids), tool

            def emit(gen):
                r, c, tool = split(gen)
                delta = {}
                # hold back a trailing replacement char (incomplete UTF-8) and partial stop strings
                if r.endswith("�"):
                    r = r[:-1]
                if c.endswith("�"):
                    c = c[:-1]
                if len(r) > len(state["sent_r"]):
                    delta["reasoning_content"] = r[len(state["sent_r"]):]
                    state["sent_r"] = r
                if len(c) > len(state["sent_c"]):
                    delta["content"] = c[len(state["sent_c"]):]
                    state["sent_c"] = c
                if delta:
                    self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                               "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

            if stream:
                self._sse_start()
                self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                           "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            try:
                gen, secs, reused = self._run(prompt, max_new, stops, emit if stream else None)
            except Exception as e:
                if stream:
                    self._sse({"error": {"message": str(e)}}); self.wfile.write(b"data: [DONE]\n\n")
                    return
                return self._json(500, {"error": {"message": str(e)}})
            # final parse (tool calls) with the official decoder
            finish = "stop" if gen and gen[-1] in (END_ID, MASK_ID_TOK) else "length"
            r_txt, c_txt, _ = split(gen)
            calls = []
            try:
                parsed = parse_completion(tok.decode(gen), rendered=rendered, tools=tools,
                                          argument_mode="schema" if tools else "raw", allow_incomplete=True)
                calls = parsed.get("tool_calls") or []
                r_txt, c_txt = parsed.get("reasoning_content", r_txt), parsed.get("content", c_txt)
            except CompletionParseError as e:
                print("[serve] parse:", e, flush=True)
            for s in stops:
                if s in c_txt:
                    c_txt = c_txt[:c_txt.index(s)]
                    finish = "stop"
            if calls:
                finish = "tool_calls"
            usage = {"prompt_tokens": len(prompt), "completion_tokens": len(gen), "total_tokens": len(prompt) + len(gen),
                     "prompt_tokens_details": {"cached_tokens": reused}}
            print(f"[serve] {len(prompt)} prompt ({reused} reused), {len(gen)} generated in {secs:.1f}s "
                  f"= {len(gen) / max(secs, 1e-9):.1f} tok/s incl. prefill", flush=True)
            if stream:
                if calls:
                    self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                               "choices": [{"index": 0, "delta": {"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]},
                                            "finish_reason": None}]})
                self._sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            msg = {"role": "assistant", "content": c_txt or (None if calls else "")}
            if r_txt:
                msg["reasoning_content"] = r_txt
            if calls:
                msg["tool_calls"] = calls
            self._json(200, {"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                             "metrics":{"ane_blocks_by_rank":self.ane_blocks},
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})

        def completion(self, body):
            prompt_txt = body.get("prompt") or ""
            prompt = tok.encode(prompt_txt if isinstance(prompt_txt, str) else prompt_txt[0])
            max_new = int(body.get("max_tokens") or 256)
            if not self._fits_context(prompt, max_new):
                return
            stops = body.get("stop") or []
            stops = [stops] if isinstance(stops, str) else stops
            rid = "cmpl-" + uuid.uuid4().hex[:24]
            stream = bool(body.get("stream"))
            sent = {"t": ""}

            def emit(gen):
                t = tok.decode([g for g in gen if g not in (END_ID, MASK_ID_TOK)])
                if t.endswith("�"):
                    t = t[:-1]
                if len(t) > len(sent["t"]):
                    self._sse({"id": rid, "object": "text_completion", "model": MODEL_ID,
                               "choices": [{"index": 0, "text": t[len(sent["t"]):], "finish_reason": None}]})
                    sent["t"] = t
            if stream:
                self._sse_start()
            gen, secs, reused = self._run(prompt, max_new, stops, emit if stream else None)
            text = tok.decode([g for g in gen if g not in (END_ID, MASK_ID_TOK)])
            for s in stops:
                if s in text:
                    text = text[:text.index(s)]
            finish = "stop" if gen and gen[-1] in (END_ID, MASK_ID_TOK) else "length"
            if stream:
                self._sse({"id": rid, "object": "text_completion", "model": MODEL_ID,
                           "choices": [{"index": 0, "text": "", "finish_reason": finish}]})
                self.wfile.write(b"data: [DONE]\n\n")
                return
            self._json(200, {"id": rid, "object": "text_completion", "model": MODEL_ID,
                             "metrics":{"ane_blocks_by_rank":self.ane_blocks},
                             "choices": [{"index": 0, "text": text, "finish_reason": finish}],
                             "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(gen)}})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--max-context", type=int, default=0, help="combined prompt and output token limit (0 disables)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--tokenizer", default=os.path.expanduser("~/ernie-mlx/tokenizer.json"))
    args = ap.parse_args()
    eng = Engine()
    if eng.comm.rank != 0:
        eng.follower_loop()
        return
    tok = Tok(os.path.expanduser(args.tokenizer))
    jobs = queue.Queue()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(jobs, tok, args, eng.comm.size))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[serve] {MODEL_ID} ready on http://{args.host}:{args.port}/v1", flush=True)
    try:
        leader_loop(eng, jobs)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
