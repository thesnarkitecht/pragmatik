"""Measure Ergo's largest four-way attention slice on a single Apple GPU."""
import argparse
import gc
import json
import statistics
import time

import mlx.core as mx


def measure(context, query_tokens, trials):
    # Alternate between two cache allocations for each independent query.
    caches = []
    for _ in range(2):
        k = mx.random.normal((1, 2, context, 128), dtype=mx.bfloat16)
        v = mx.random.normal(k.shape, dtype=mx.bfloat16)
        mx.eval(k, v)
        caches.append((k, v))
    qs = [mx.random.normal((1, 16, query_tokens, 128), dtype=mx.bfloat16)
          for _ in range(trials + 3)]
    mx.eval(*qs)
    elapsed = []
    for i, q in enumerate(qs):
        start = time.perf_counter()
        k, v = caches[i % 2]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5,
                    mask="causal" if query_tokens > 1 else None, force_fused=True)
        mx.eval(out)
        elapsed.append(1000 * (time.perf_counter() - start))
    if not mx.all(mx.isfinite(out)).item():
        raise ValueError("Nonfinite attention output")
    return {"context": context, "query_tokens": query_tokens,
            "median_ms": round(statistics.median(elapsed[3:]), 3),
            "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, nargs="+",
                        default=[512, 16384, 65536, 131072, 1048576])
    parser.add_argument("--query-tokens", type=int, default=1)
    parser.add_argument("--trials", type=int, default=11)
    args = parser.parse_args()
    if args.trials < 1 or any(n < args.query_tokens or args.query_tokens < 1 for n in args.context):
        parser.error("Use positive lengths, with query length at most the context length")
    mx.random.seed(190)
    mx.set_memory_limit(8 * 1024**3)
    mx.set_cache_limit(128 * 1024**2)
    for n in args.context:
        print(json.dumps(measure(n, args.query_tokens, args.trials)), flush=True)
        gc.collect()
        mx.clear_cache()
