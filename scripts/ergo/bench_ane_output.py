"""Time the owned copy from real Ergo ANE output layouts, including finite validation."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np
from hexa.ernie.ane_packing import native_library, unpack_output

def numpy_output(port):
    out = np.array(port.T, order="C", copy=True)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite reference output")
    return out


def copy_trials():
    if not native_library():
        raise SystemExit("The native layout conversion is unavailable")
    rng = np.random.default_rng(48)
    for rows in (8, 32):
        ports = [rng.normal(size=(10240, rows)).astype(np.float16) for _ in range(4)]
        samples = {"numpy": [], "native": []}
        for trial in range(44):
            port = ports[trial%4]
            order = ("native","numpy") if trial%2 else ("numpy","native")
            for method in order:
                start = perf_counter_ns()
                if method == "numpy":
                    out = numpy_output(port)
                else:
                    out = unpack_output(port)
                elapsed = (perf_counter_ns()-start)/1000
                if not np.array_equal(port.T.view(np.uint16),out.view(np.uint16)):
                    raise RuntimeError("Output bits changed")
                if trial >= 4:
                    samples[method].append(elapsed)
        print(json.dumps(dict(rows=rows, width=10240, bit_exact=True, samples_us=samples,
                              median_us={k:median(v) for k,v in samples.items()})),flush=True)


def projection_trials(path):
    from unittest.mock import patch
    import mlx.core as mx
    from ane_runtime import ANEContext
    w = mx.load(str(path))
    weights = mx.concatenate([w[f"layers.{i}.self_attn.{k}_proj.weight"] for i in range(5) for k in ("k","v")])
    mx.eval(weights)
    started = perf_counter_ns()
    context = ANEContext(weights)
    context.warm()
    print(json.dumps(dict(warmed_rows=sorted(context.programs), setup_s=(perf_counter_ns()-started)/1e9)),flush=True)
    mx.random.seed(48)
    for rows in sorted(context.programs):
        inputs = [mx.random.normal((rows,8192),dtype=mx.bfloat16) for _ in range(4)]
        ready = mx.array([0])
        mx.eval(inputs,ready)
        samples = {"numpy": [], "native": []}
        for trial in range(24):
            order = ("native","numpy") if trial%2 else ("numpy","native")
            outputs = []
            for method in order:
                with patch("ane_runtime.unpack_output", unpack_output if method == "native" else numpy_output):
                    start = perf_counter_ns()
                    y = context.project(inputs[trial%4], [ready])
                    mx.eval(y)
                    elapsed = (perf_counter_ns()-start)/1000
                outputs.append(y)
                if trial >= 4:
                    samples[method].append(elapsed)
            if not mx.array_equal(*outputs).item():
                raise RuntimeError("The trained projection output changed")
        print(json.dumps(dict(rows=rows, bit_exact=True, samples_us=samples,
                              median_us={k:median(v) for k,v in samples.items()})),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Time the entire trained DSpark projection on the ANE")
    args = parser.parse_args()
    if args.weights:
        projection_trials(args.weights)
    else:
        copy_trials()
