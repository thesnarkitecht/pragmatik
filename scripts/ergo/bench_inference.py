"""Measure greedy Python/text completion on two Macs with the original Amazon Ergo weights."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import shlex
import secrets
import statistics
import subprocess
import sys
import time

from tokenizers import Tokenizer


class Worker:
    def __init__(self, host, first, end, ssh, remote):
        # Only the user's home is expanded by the remote shell. All other arguments are quoted.
        command = f'exec caffeinate -is "$HOME/hexa-venv/bin/python" -u "$HOME"/{shlex.quote(remote)}/worker.py {first} {end}'
        self.proc = subprocess.Popen([ssh, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                                      "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", host, command],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.host = host

    def receive(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.host} closed the benchmark connection")
        reply = json.loads(line)
        size = reply.pop("bytes")
        payload = self.proc.stdout.read(size)
        if len(payload) != size:
            raise EOFError(f"Truncated response from {self.host}")
        return reply, payload

    def start(self, op, body=b"", **attrs):
        self.proc.stdin.write(json.dumps(dict(op=op, **attrs)).encode() + b"\n")
        self.proc.stdin.write(body)
        self.proc.stdin.flush()

    def request(self, op, body=b"", **attrs):
        self.start(op, body, **attrs)
        return self.receive()

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        self.proc.stdout.close()


def trial(workers, prompt_ids, mode, draft_length, max_tokens, stops, direct, progress=False):
    first, last = workers
    router = "mlx" if mode == "mlx" else "metal"
    use_draft = mode == "dspark"
    for worker in workers:
        worker.request("reset", router=router, draft=use_draft)

    def forward(ids, all_logits=False):
        attrs = dict(rows=len(ids), draft=use_draft, all_logits=all_logits)
        first.start("forward", tokens=ids, **attrs)
        if direct:
            last.start("forward", **attrs)
            first.receive()
            reply, _ = last.receive()
        else:
            _, payload = first.receive()
            reply, _ = last.request("forward", body=payload, **attrs)
        return reply["tokens"]

    start = time.perf_counter()
    for pos in range(0, len(prompt_ids), 64):
        first_id = forward(prompt_ids[pos:pos + 64])[-1]
    first_at = time.perf_counter()
    out = [first_id]
    if progress:
        print(f"{mode} first token {first_id} in {first_at-start:.3f} s", file=sys.stderr, flush=True)
    next_report = 8
    steps = []
    proposed = accepted = 0
    while len(out) < max_tokens and out[-1] not in stops:
        before = time.perf_counter()
        if use_draft and max_tokens - len(out) > 1:
            length = min(draft_length, max_tokens - len(out) - 1)
            proposal, _ = last.request("propose", anchor=out[-1], length=length)
            ids = proposal["tokens"]
            checked = forward([out[-1], *ids], all_logits=True)
            matched = next((i for i, (a,b) in enumerate(zip(ids, checked)) if a != b), len(ids))
            new = [*ids[:matched], checked[matched]]
            proposed += len(ids)
            accepted += matched
            if len(ids) != matched:
                for worker in workers:
                    worker.request("trim", count=len(ids) - matched)
        else:
            new = forward([out[-1]])
        for token in new:
            out.append(token)
            if token in stops:
                break
        steps.append(1000 * (time.perf_counter() - before))
        if progress and len(out) >= next_report:
            rate = (len(out)-1)/(time.perf_counter()-first_at)
            print(f"{mode} k={draft_length}: {len(out)} generated, {rate:.2f} decode tok/s", file=sys.stderr, flush=True)
            next_report = (len(out)//8+1)*8
    end = time.perf_counter()
    return {"mode": mode, "draft_length": draft_length if use_draft else 0, "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(out), "ttft_s": round(first_at-start, 4),
            "decode_tok_s": round((len(out)-1)/(end-first_at), 3) if len(out)>1 else None,
            "total_s": round(end-start, 4), "steps": len(steps),
            "p50_step_ms": round(statistics.median(steps), 2) if steps else None,
            "p95_step_ms": round(sorted(steps)[math.ceil(.95*len(steps))-1], 2) if steps else None,
            "draft_proposed": proposed, "draft_accepted": accepted, "ids": out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hosts", nargs=2, required=True, metavar=("FIRST", "LAST"))
    p.add_argument("--direct-link", nargs=4, metavar=("FIRST_IF", "FIRST_IP", "LAST_IF", "LAST_IP"),
                   help="send residuals and draft features over this direct Thunderbolt IPv4 link")
    p.add_argument("--split", type=int, default=21)
    p.add_argument("--ssh", default="ssh")
    p.add_argument("--remote-dir", default="ergo-bench")
    p.add_argument("--model", type=Path, default=Path.home() / "models/Ergo")
    default_prompt = "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n    "
    p.add_argument("--prompt", action="append", help="raw completion prefix; repeat for multiple tasks")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--modes", nargs="+", choices=["metal", "dspark"], default=["metal", "dspark"])
    p.add_argument("--draft-length", type=int, choices=range(1,9), nargs="+", default=[8])
    p.add_argument("--reference-jsonl", type=Path, help="compare output IDs to a previously measured greedy control")
    p.add_argument("--progress", action="store_true", help="show TTFT and interim decode rate on stderr")
    p.add_argument("--trials", type=int, default=2)
    args = p.parse_args()
    if not (1 <= args.split < 64 and args.tokens >= 2 and args.trials >= 1):
        p.error("Use a split from 1 to 63, at least two output tokens and at least one trial")
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    config = json.loads((args.model / "generation_config.json").read_text())
    stops = config["eos_token_id"]
    stops = {stops} if isinstance(stops, int) else set(stops)
    prompts = args.prompt or [default_prompt]
    tokenized = [[config["bos_token_id"], *tokenizer.encode(text, add_special_tokens=False).ids] for text in prompts]
    if any(len(ids) + args.tokens > 1048576 for ids in tokenized):
        p.error("Prompt and generation must fit the checkpoint context window")
    references = {}
    if args.reference_jsonl:
        saved = [json.loads(line) for line in args.reference_jsonl.read_text().splitlines()]
        if saved[0].get("prompts") != prompts or saved[0].get("prepend_bos") is not True:
            p.error("Saved control uses different prompts or tokenization")
        for row in saved[1:]:
            if row["mode"] in ("mlx", "metal") and row["prompt_index"] not in references:
                ref = row["ids"]
                if len(ref) < args.tokens and ref[-1] not in stops:
                    p.error("Saved control is shorter than the requested output")
                references[row["prompt_index"]] = ref[:args.tokens]
        if len(references) != len(prompts):
            p.error("Saved control must cover every benchmark prompt")
    mismatches = 0
    with ExitStack() as stack:
        start = time.perf_counter()
        workers = []
        for host, first, end in zip(args.hosts, [0,args.split], [args.split,64]):
            worker = Worker(host, first, end, args.ssh, args.remote_dir)
            stack.callback(worker.close)
            workers.append(worker)
        for worker in workers:
            ready, _ = worker.receive()
            if not ready.get("ready"):
                raise RuntimeError(f"{worker.host} failed during setup")
        if args.direct_link:
            fi, fa, li, la = args.direct_link
            first, last = workers
            nonce = secrets.token_hex(32)
            addr, _ = last.request("listen", interface=li, ip=la)
            first.request("connect", interface=fi, ip=fa, peer_ip=la, port=addr["port"], nonce=nonce)
            last.request("accept", peer_ip=fa, nonce=nonce)
        print(json.dumps({"hosts": args.hosts, "split": args.split, "load_s": round(time.perf_counter()-start, 2),
                          "prompts": prompts, "prepend_bos": True,
                          "transport": ("direct Thunderbolt TCP" if args.direct_link else "SSH relay"), "sampling": "greedy"}), flush=True)
        variants = [(m, k) for m in args.modes for k in (args.draft_length if m == "dspark" else [0])]
        for i in range(args.trials):
            for mode, length in (variants if i % 2 == 0 else list(reversed(variants))):
                for index, ids in enumerate(tokenized):
                    result = trial(workers, ids, mode, length, args.tokens, stops, bool(args.direct_link), args.progress)
                    tokens = result["ids"]
                    result["text"] = tokenizer.decode(tokens, skip_special_tokens=False)
                    result["trial"] = i + 1
                    result["prompt_index"] = index
                    ref = references.get(index)
                    result["matches_first_sequence"] = (ref == tokens) if ref is not None else None
                    if ref is None:
                        references[index] = tokens
                    elif ref != tokens:
                        result["first_different_token"] = next((j for j, (a, b) in enumerate(zip(ref, tokens))
                                                                if a != b), min(len(ref), len(tokens)))
                        mismatches += 1
                    print(json.dumps(result), flush=True)
    if mismatches:
        raise SystemExit(f"{mismatches} greedy sequences differed from their first run. See the mismatch positions.")


if __name__ == "__main__":
    main()
