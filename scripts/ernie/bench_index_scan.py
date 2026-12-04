"""Compare materialized BF16 index keys with rounding FP32 cache keys inside the Metal kernel."""
import argparse
import json
import random
import statistics
import time

import mlx.core as mx

from hexa.ernie.sparse_attention import index_scores


def measure(context, rows, seed, trials):
    mx.random.seed(seed)
    rng = random.Random(seed)
    # Each call scans a different cache. Include the conversion cost on every baseline scan.
    cases = [(mx.random.normal((rows, 64, 128)), mx.random.normal((rows, 64)) / 90.5,
              mx.random.normal((context, 128))) for _ in range(4)]
    mx.eval([v for case in cases for v in case])

    def scan(case, materialize):
        q, weights, keys = case
        return index_scores(q, weights, keys.astype(mx.bfloat16) if materialize else keys)

    for case in cases:
        if not mx.array_equal(scan(case, True), scan(case, False)).item():
            raise RuntimeError("Index scores differ from the materialized BF16 reference")
    times = {k: [] for k in ("materialized", "direct")}
    for trial in range(-5, trials):
        order = list(times)
        rng.shuffle(order)
        for method in order:
            start = time.perf_counter_ns()
            mx.eval([scan(case, method == "materialized") for case in cases])
            elapsed = (time.perf_counter_ns() - start) / (1000 * len(cases))
            if trial >= 0:
                times[method].append(round(elapsed, 3))
    print(json.dumps({"context": context, "local_query_rows": rows, "seed": seed, "trials": trials,
                      "median_us": {k: statistics.median(v) for k, v in times.items()},
                      "direct_wins": sum(d < b for b, d in zip(times["materialized"], times["direct"])),
                      "scores_identical": True, "raw_us": times}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=21)
    ap.add_argument("--seeds", type=int, nargs="+", default=[721, 322])
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("Use a positive number of trials")
    mx.set_memory_limit(700 * 1024**2)
    mx.set_cache_limit(96 * 1024**2)
    for seed in args.seeds:
        for context in (4096, 8192, 16384, 32768):
            for rows in (1, 2):
                measure(context, rows, seed, args.trials)
