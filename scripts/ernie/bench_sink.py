"""Time sparse MLA attention with and without fused sink normalization on an idle M3 Ultra."""
import argparse
import json
import random
import statistics
import time
from unittest.mock import patch

import mlx.core as mx

from hexa.ernie import sparse_attention as sa


def reference(scores, sinks):
    sink = sinks[None, :, None]
    maximum = mx.maximum(mx.max(scores, axis=-1, keepdims=True), sink)
    exp = mx.exp(scores - maximum)
    return exp / (mx.sum(exp, axis=-1, keepdims=True) + mx.exp(sink - maximum))


def measure(context, heads, rows, trials, seed):
    mx.random.seed(seed)
    rng = random.Random(seed)
    selected = 2176
    keys = mx.random.normal((context, 576))
    sinks = mx.random.normal((heads,))
    inputs = []
    for _ in range(4):
        q = mx.random.normal((heads, rows, 576))
        ids = mx.random.randint(0, context, (rows, selected)).astype(mx.int32)
        mask = mx.where(mx.arange(selected)[None] < selected-1-mx.arange(rows)[:, None], 0., -1e30)
        inputs.append((q, keys, ids, mask, sinks, 576**-0.5, 512))
    mx.eval(keys, sinks, [(op[0], op[2], op[3]) for op in inputs])
    methods = {"baseline": reference, "fused": sa._sink_probs}

    def sample(method):
        with patch.object(sa, "_sink_probs", methods[method]):
            start = time.perf_counter_ns()
            mx.eval([sa.selected_attention(*op) for op in inputs])
            return (time.perf_counter_ns() - start) / (1000 * len(inputs))

    with patch.object(sa, "_sink_probs", reference):
        baseline = sa.selected_attention(*inputs[0])
    difference = mx.max(mx.abs(baseline - sa.selected_attention(*inputs[0]))).item()
    if not difference < 1e-5:
        raise ValueError(f"Maximum absolute error {difference}")
    for _ in range(5):
        for method in methods:
            sample(method)
    timings = {method: [] for method in methods}
    for _ in range(trials):
        order = list(methods)
        rng.shuffle(order)
        for method in order:
            timings[method].append(round(sample(method), 3))
    print(json.dumps({"seed": seed, "cache_tokens": context, "rows": rows, "heads": heads,
                      "selected": selected, "trials": trials, "max_abs_error": difference,
                      "us": {method: statistics.median(x) for method, x in timings.items()},
                      "wins": sum(b < a for a, b in zip(timings["baseline"], timings["fused"])),
                      "raw_us": timings}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[325, 462])
    ap.add_argument("--trials", type=int, default=21)
    args = ap.parse_args()
    mx.set_cache_limit(96 * 1024**2)
    for seed in args.seeds:
        for context, heads, rows in ((8192, 8, 7), (32768, 16, 7), (8192, 8, 1), (32768, 16, 1)):
            measure(context, heads, rows, args.trials, seed)
