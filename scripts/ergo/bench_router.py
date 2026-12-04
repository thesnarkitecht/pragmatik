"""Compare the stock MLX and fused Metal routers using logits from trained Ergo gates."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import mlx.core as mx

from hexa.ernie.st import Checkpoint
from kernels import metal_routes, mlx_routes


def measure(source, layer, rows, trials, seed):
    prefix = f"layers.{layer}.feed_forward."
    gate = mx.array(source.get(prefix + "gate_kernel")).view(mx.bfloat16).astype(mx.float32)
    bias = mx.array(source.get(prefix + "router_bias"))
    logits = [mx.random.normal((rows, 8192), dtype=mx.bfloat16).astype(mx.float32) @ gate for _ in range(12)]
    mx.eval(logits, bias)
    methods = {"mlx": mx.compile(mlx_routes), "metal": mx.compile(metal_routes)}
    for z, b in [(v, bias) for v in logits] + [(mx.zeros_like(logits[0]), mx.zeros_like(bias))]:
        a, w = methods["mlx"](z, b)
        ids, weights = methods["metal"](z, b)
        if not (mx.array_equal(a, ids).item() and mx.array_equal(w, weights).item()):
            raise ValueError(f"Router mismatch for layer {layer} with {rows} rows")
    rng = random.Random(seed)
    timings = {m: [] for m in methods}
    for i in range(trials + 4):
        sequence = list(methods)
        rng.shuffle(sequence)
        for name in sequence:
            start = time.perf_counter_ns()
            mx.eval([methods[name](x, bias) for x in logits])
            elapsed = (time.perf_counter_ns() - start) / (1000 * len(logits))
            if i >= 4:
                timings[name].append(elapsed)
    return {"layer": layer, "rows": rows, "trials": trials, "device": mx.device_info()["device_name"],
            "median_us": {n: round(statistics.median(v), 2) for n, v in timings.items()},
            "paired_metal_wins": sum(a < b for a, b in zip(timings["metal"], timings["mlx"])),
            "ids_and_bf16_weights_match": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 46])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 5, 8])
    parser.add_argument("--trials", type=int, default=25)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.trials < 1 or not all(1 <= i < 64 for i in args.layers):
        parser.error("Choose positive rows and trials and trained MoE layer IDs from 1 through 63")
    mx.random.seed(53)
    source = Checkpoint(str(args.model))
    for i in args.layers:
        for rows in args.rows:
            print(json.dumps(measure(source, i, rows, args.trials, 53)), flush=True)
