"""Measure fresh-prompt prefill and fixed-length DSpark decode on every JACCL rank.

Launch with mlx.launch, like hexa.ernie.run. Inputs are a JSON object mapping
case names to token-ID arrays (or reference records containing prompt_tokens).
Rank zero prints one JSON record per trial. The decode window excludes the
first token, includes the final verification pass, and charges only tokens
actually requested. EOS is treated as a token for fixed-work comparisons.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from hexa.ernie.model import Cache, commit, step
from hexa.ernie.serve import Engine
from hexa.ernie.prompt_lookup import PromptLookup
from hexa.ernie.spec import GAMMA, prefill_spec


def run_case(engine, prompt, length, chunk, prefix=0):
    model, draft = engine.m, engine.dr
    engine.snaps = []
    engine.system_snap = None
    mx.reset_peak_memory()
    if prefix:
        # Use the serving code on a fresh lineage, then time the continuation.
        engine.prefill(prompt[:prefix])
    start = time.perf_counter()
    if prefix:
        cache, anchor, reused = engine.prefill(prompt)
        if reused != prefix:
            raise RuntimeError(f"expected {prefix} cached tokens, got {reused}")
    else:
        cache = Cache(engine.cfg)
        anchor = prefill_spec(model, draft, cache, prompt, chunk=chunk)
    tokens = [anchor.item()]
    first = time.perf_counter()
    passes = 0
    lookup = PromptLookup(prompt, GAMMA)
    while len(tokens) < length:
        pos = cache.pos
        guesses = draft.propose_block(cache, anchor, tokens, lookup)
        output, hidden = step(model, mx.concatenate([anchor, guesses]), cache, capture=True)
        mx.eval(output, guesses)
        verified = output.tolist()
        accepted = next((i for i, t in enumerate(guesses.tolist()) if t != verified[i]), guesses.size)
        count = min(accepted + 1, length - len(tokens))
        tokens.extend(verified[:count])
        commit(model, cache, count)
        draft.append_ctx(cache, hidden[:count], pos)
        anchor = output[count - 1:count]
        passes += 1
    end = time.perf_counter()
    return dict(prompt_tokens=len(prompt), reused_tokens=prefix, output_tokens=len(tokens), passes=passes,
                prefill_seconds=first - start, decode_seconds=end - first,
                prefill_tps=(len(prompt) - prefix) / (first - start),
                decode_tps=(len(tokens) - 1) / (end - first),
                peak_active_bytes=mx.get_peak_memory(), allocator_cache_bytes=mx.get_cache_memory(),
                token_sha256=hashlib.sha256(np.asarray(tokens, dtype="<i4").tobytes()).hexdigest(),
                token_ids=tokens)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, action="append", required=True)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--tokens", type=int, default=129)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--prefix", type=int, default=0, help="seed a serving snapshot with this many prompt tokens")
    args = ap.parse_args()
    if args.prefix < 0 or (args.prefix and args.chunk != 512):
        ap.error("prefix trials use the server chunk of 512 and need a nonnegative prefix")
    if args.tokens < 2 or args.chunk < 1 or args.repeat < 1:
        ap.error("need at least two output tokens, a positive chunk and a positive repeat count")
    cases = {}
    for path in args.inputs:
        cases.update(json.loads(path.expanduser().read_text()))
    prompts = {name: row.get("prompt_tokens") if isinstance(row, dict) else row
               for name, row in cases.items()}
    if any(not prompts.get(name) or args.prefix >= len(prompts[name]) for name in args.cases):
        ap.error("each prompt needs at least one token after the prefix")
    engine = Engine()
    run_case(engine, prompts[args.cases[0]][:32], 17, args.chunk)
    for trial in range(args.repeat):
        for name in args.cases:
            record = run_case(engine, prompts[name], args.tokens, args.chunk, args.prefix)
            if engine.comm.rank == 0:
                print(json.dumps(dict(case=name, trial=trial + 1, chunk=args.chunk, **record)), flush=True)


if __name__ == "__main__":
    main()
