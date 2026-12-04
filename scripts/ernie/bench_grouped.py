"""Measure ERNIE's grouped HCA projection and sigmoid gate on an idle Mac."""
import argparse
import json
import random
import statistics
import time

import mlx.core as mx

from hexa.ernie.kernels import Gemv8


def measure(groups, trials, matrices, seed):
    mx.random.seed(seed)
    rng = random.Random(seed)
    kernel = Gemv8()
    rows, outputs, width = 7, 1024, 4096
    operands = []
    for _ in range(matrices):
        x = mx.random.normal((rows, groups, width))
        w, s = mx.quantize(mx.random.normal((groups, outputs, width)) * 0.015625, mode="mxfp8")
        gate = mx.random.normal((rows, groups, outputs))
        operands.append((x, w, s, gate))
    mx.eval(operands)

    @mx.compile
    def stock(x, w, s, gate):
        y = mx.gather_qmm(x.transpose(1, 0, 2), w, s, rhs_indices=mx.arange(groups),
                          group_size=32, bits=8, mode="mxfp8").transpose(1, 0, 2)
        return y * mx.sigmoid(gate)

    @mx.compile
    def separate(x, w, s, gate):
        return kernel.mxfp8(x, w, s) * mx.sigmoid(gate)

    @mx.compile
    def fused(x, w, s, gate):
        return kernel.mxfp8(x, w, s, gate)

    methods = {"stock_mlx": stock, "separate_gate": separate, "fused_gate": fused}

    def sample(fn):
        start = time.perf_counter_ns()
        mx.eval([fn(*op) for op in operands])
        return (time.perf_counter_ns() - start) / matrices / 1000

    ref = stock(*operands[0])
    for fn in methods.values():
        err = mx.max(mx.abs(fn(*operands[0]) - ref)).item()
        if err > 1e-4:
            raise ValueError(f"maximum absolute error {err}")
        sample(fn)
    for _ in range(12):
        sample(separate)
    samples = {name: [] for name in methods}
    for _ in range(trials):
        order = list(methods)
        rng.shuffle(order)
        for name in order:
            samples[name].append(round(sample(methods[name]), 3))
    print(json.dumps({"groups": groups, "rows": rows, "input_width": width, "outputs_per_group": outputs,
                      "distinct_matrices": matrices, "unit": "microseconds/projection",
                      "medians": {name: statistics.median(values) for name, values in samples.items()},
                      "trials": samples}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", type=int, default=[1, 2, 2, 1])
    parser.add_argument("--trials", type=int, default=19)
    parser.add_argument("--matrices", type=int, default=32)
    args = parser.parse_args()
    mx.set_cache_limit(96 * 1024**2)
    for i, groups in enumerate(args.groups):
        measure(groups, args.trials, args.matrices, 185 + i)
