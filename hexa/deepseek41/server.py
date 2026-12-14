"""Loopback HTTP benchmark server for greedy, text-only DeepSeek V4.1 inference."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time
import uuid

import mlx.core as mx
from tokenizers.decoders import DecodeStream

from .generate import BENCHMARK_PROFILES, SERVING_PROFILES, TextDecoder
from .model import load_text
from .revision import ENGINE_REVISION


def serve_decoder(decoder, port=8217, *, profile="adaptive", context=100000, benchmark_profiles=False, ranks=1):
    decoder.set_profile(profile)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [{"id": decoder.model_id, "object": "model",
                                    "owned_by": "deepseek-ai", "max_model_len": context, "context_length": context,
                                    "tensor_parallel_size": ranks, "kernel_profile": profile,
                                    "kernel_revision": ENGINE_REVISION}]})
            else:
                self.reply(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.reply(404, {"error": "Unknown endpoint"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4_000_000:
                    raise ValueError("Invalid request length")
                req = json.loads(self.rfile.read(size))
                if not isinstance(req, dict):
                    raise ValueError("Expected a JSON object")
                if req.get("model") != decoder.model_id or req.get("temperature", 0) != 0:
                    raise ValueError("Select the listed model and temperature 0 for greedy inference")
                messages = req["messages"]
                if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) and m.get("role") in
                        ("user", "system", "assistant") and isinstance(m.get("content"), str)
                        for m in messages):
                    raise ValueError("Expected text chat messages")
                if (req.get("tools") or req.get("stop") or req.get("n", 1) != 1
                        or req.get("logprobs") or req.get("top_p", 1) != 1):
                    raise ValueError("This benchmark endpoint supports one plain text completion")
                count = req.get("max_completion_tokens", req.get("max_tokens", 128))
                cache_key = req.get("prompt_cache_key")
                if cache_key is not None and (not isinstance(cache_key, str) or not 1 <= len(cache_key) <= 128):
                    raise ValueError("prompt_cache_key must be a string of 1 to 128 characters")
                ids = decoder.prompt_ids(messages)
                if type(count) is not int or count <= 0 or count + len(ids) > context:
                    raise ValueError("Request exceeds the context budget or has an invalid output length")
                trial = req.get("benchmark_kernel")
                if trial is not None and (not benchmark_profiles or trial not in BENCHMARK_PROFILES):
                    raise ValueError("Kernel selection is available only in benchmark mode")
                if trial == "verified3_phases" and ranks != 1:
                    raise ValueError("Phase timing requires a single-rank benchmark server")
                selected = profile if trial is None else trial
                if "draft_length" in req:
                    width = req["draft_length"]
                    if type(width) is not int or width not in (0, 2, 3, 5) or trial is not None:
                        raise ValueError("Select draft_length 0, 2, 3 or 5 independently of a benchmark profile")
                    selected = {0: "compiled", 2: "verified2", 3: "verified3", 5: "verified5"}[width]
                decoder.set_profile(selected)
            except (KeyError, TypeError, ValueError, AssertionError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            chat_id = "chatcmpl-" + uuid.uuid4().hex
            created = int(time.time())
            stream = bool(req.get("stream"))
            def event(delta, reason=None):
                packet = {"id": chat_id, "created": created, "model": decoder.model_id, "object": "chat.completion.chunk",
                          "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
                self.wfile.write(("data: " + json.dumps(packet) + "\n\n").encode())
                self.wfile.flush()
            started = time.perf_counter()
            emitted = []
            reason = "length"
            generation = None
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    event({"role": "assistant"})
                incremental = DecodeStream(skip_special_tokens=False)
                generation = decoder.tokens(ids, count, cache_key=cache_key)
                for token in generation:
                    emitted.append(token)
                    if len(emitted) == 1:
                        first = time.perf_counter()
                    if token == decoder.eos:
                        reason = "stop"
                        break
                    if stream:
                        piece = incremental.step(decoder.tokenizer, token)
                        if piece:
                            event({"content": piece})
                end = time.perf_counter()
                if stream:
                    event({}, reason)
                    if isinstance(req.get("stream_options"), dict) and req["stream_options"].get("include_usage"):
                        usage = {"prompt_tokens": len(ids), "completion_tokens": len(emitted),
                                 "total_tokens": len(ids) + len(emitted),
                                 "prompt_tokens_details": {"cached_tokens": decoder.cached_tokens}}
                        packet = {"id": chat_id, "created": created, "model": decoder.model_id, "object": "chat.completion.chunk",
                                  "choices": [], "usage": usage}
                        self.wfile.write(("data: " + json.dumps(packet) + "\n\n").encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                visible = emitted[:-1] if reason == "stop" else emitted
                text = decoder.tokenizer.decode(visible, skip_special_tokens=False)
                result = {"id": chat_id, "created": created, "object": "chat.completion", "model": decoder.model_id,
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                       "finish_reason": reason}],
                          "usage": {"prompt_tokens": len(ids), "completion_tokens": len(emitted),
                                    "prompt_tokens_details": {"cached_tokens": decoder.cached_tokens},
                                    "total_tokens": len(ids) + len(emitted)}}
                if benchmark_profiles:
                    result["benchmark"] = {"first_s": first-started, "decode_s": end-first, "ids": emitted,
                                           "accepted": decoder.accepted, "proposed": decoder.proposed}
                    if selected == "verified3_phases":
                        result["benchmark"]["phase_s"] = decoder.phase_times
                self.reply(200, result)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                if not stream:
                    self.reply(500, {"error": str(exc)})
                raise
            finally:
                if generation is not None:
                    generation.close()

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Serving {decoder.model_id} on loopback port {port}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=8217)
    parser.add_argument("--context", type=int, default=100000)
    parser.add_argument("--profile", choices=SERVING_PROFILES, default="adaptive")
    parser.add_argument("--benchmark-profiles", action="store_true")
    args = parser.parse_args()
    mx.set_cache_limit(512 * 1024**2)
    mx.set_memory_limit(min(mx.device_info()["max_recommended_working_set_size"], 410 * 1024**3))
    model = load_text(args.checkpoint, lambda n, total: print(f"Loaded {n}/{total} layers", flush=True))
    # Keep the trained target, plus head/draft/cache headroom, resident between submissions.
    mx.set_wired_limit(min(mx.device_info()["max_recommended_working_set_size"],
                           mx.get_active_memory() + 20 * 1024**3))
    serve_decoder(TextDecoder(model, args.checkpoint), args.port, profile=args.profile, context=args.context,
                 benchmark_profiles=args.benchmark_profiles)


if __name__ == "__main__":
    main()
