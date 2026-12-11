"""Compare synchronized Metal kernel timings and exact output bits on Apple Silicon."""
import argparse
import json
from pathlib import Path
import statistics
import time

import mlx.core as mx
from mlx_vlm.models.deepseek_v41.language import DeepseekV41SwiGLU

from hexa.deepseek41.kernels import WeightedSwiGLU, head_logits
from hexa.ernie.st import Checkpoint


def compare(name, inputs, reference, native, bits, repeats):
    samples = {"reference": [], "native": []}
    compared = 0
    for i, args in enumerate(inputs):
        mx.eval(*args)
        expected, actual = reference(*args), native(*args)
        if not mx.array_equal(expected.view(bits), actual.view(bits)).item():
            raise ValueError(f"{name} output mismatch on input {i}")
        compared += actual.size
        for trial in range(repeats):
            ops = [("reference", reference), ("native", native)]
            for profile, op in (ops if (i + trial) % 2 == 0 else reversed(ops)):
                start = time.perf_counter_ns()
                mx.eval(op(*args))
                samples[profile].append((time.perf_counter_ns() - start) / 1000)
    print(json.dumps(dict(kernel=name, elements_compared=compared, comparisons_passed=True,
                          samples_per_path=len(samples["native"]),
                          median_us={k: statistics.median(v) for k, v in samples.items()})), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()
    mx.random.seed(1017)
    ck = Checkpoint(a.checkpoint)
    weight = mx.array(ck.get("head.weight")).view(mx.bfloat16)
    fp32 = weight.astype(mx.float32)
    mx.eval(weight, fp32)
    compare("vocabulary", ((mx.random.normal((1, 1, weight.shape[1])).astype(mx.bfloat16),)
                           for _ in range(16)), lambda x: x.astype(mx.float32) @ fp32.T,
            lambda x: head_logits(x, weight), mx.uint32, 3)
    for rows in (3, 4):
        inputs = ((mx.random.normal((1, rows, weight.shape[1])).astype(mx.bfloat16),) for _ in range(12))
        def separate(x):
            return mx.concatenate([head_logits(x[:, i:i+1], weight) for i in range(x.shape[1])], axis=1)
        compare(f"vocabulary_{rows}", inputs, separate, lambda x: head_logits(x, weight), mx.uint32, 3)
    reference, native = DeepseekV41SwiGLU(10.0), WeightedSwiGLU(10.0)
    for rows in (6, 36, 384):
        shape = (rows, 1, 2304)
        inputs = (((mx.random.normal(shape) * 4).astype(mx.bfloat16),
                   (mx.random.normal(shape) * 7).astype(mx.bfloat16), mx.random.uniform(shape=(rows, 1, 1)))
                  for _ in range(32))
        compare(f"weighted_swiglu_{rows}", inputs, reference, native, mx.uint16, 5)


if __name__ == "__main__":
    main()
