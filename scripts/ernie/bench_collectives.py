"""Time dependent JACCL all-reduces at ERNIE decode and verification message sizes."""
import argparse
import json
import math
import random
import socket
import time

import mlx.core as mx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--chain", type=int, default=12)
    parser.add_argument("--seed", type=int, default=781)
    args = parser.parse_args()
    if args.trials < 1 or not 1 <= args.chain <= 24:
        parser.error("Use positive trials and a chain length between 1 and 24")
    group = mx.distributed.init(backend="jaccl", strict=True)
    size, rank = group.size(), group.rank()
    if size != args.ranks:
        raise RuntimeError(f"Expected {args.ranks} ranks, initialized {size}")
    mx.set_cache_limit(32 * 1024**2)
    # FP32 model tensors with 4096, 6144 or 8192 elements per row, and one or eight rows.
    sizes_kib = (16, 24, 32, 128, 192, 256)
    inputs = {k: mx.full((k * 256,), rank + 1, dtype=mx.float32) for k in sizes_kib}
    barrier = mx.ones(1)
    mx.eval(*inputs.values(), barrier)
    expected = (size * (size + 1) // 2) * size ** (args.chain - 1)

    def sample(kib):
        mx.eval(mx.distributed.all_sum(barrier, group=group))
        value = inputs[kib]
        start = time.perf_counter_ns()
        for _ in range(args.chain):
            value = mx.distributed.all_sum(value, group=group)
        mx.eval(value)
        elapsed_us = (time.perf_counter_ns() - start) / (1000 * args.chain)
        if not math.isclose(value[0].item(), expected, rel_tol=1e-5):
            raise RuntimeError("Incorrect chained reduction")
        return elapsed_us

    times = {k: [] for k in sizes_kib}
    rng = random.Random(args.seed)
    for trial in range(-2, args.trials):
        order = list(sizes_kib)
        rng.shuffle(order)
        for kib in order:
            us = sample(kib)
            if trial >= 0:
                times[kib].append(round(us, 2))
    print(json.dumps({"rank": rank, "host": socket.gethostname(), "size": size,
                      "chain": args.chain, "us_by_kib": times}), flush=True)


if __name__ == "__main__":
    main()
