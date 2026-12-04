"""Time the trained DSpark context key/value projections on Metal and Core ML."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import mlx.core as mx
import numpy as np


def measure(weights, rows, layers, trials):
    names = [f"layers.{i}.self_attn.{kv}_proj.weight" for i in range(layers) for kv in ("k", "v")]
    w = mx.concatenate([weights[name] for name in names])
    mx.eval(w)
    # A static [N,C,H,W] convolution maps sequence positions to W and features to C.
    kernel = np.asarray(w.astype(mx.float16)).reshape(-1, 8192, 1, 1)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1,8192,1,rows), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def project(x):
        return mb.conv(x=x, weight=kernel, name="context_kv")

    unit = ct.ComputeUnit.CPU_AND_NE
    model = ct.convert(project, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       compute_precision=ct.precision.FLOAT16, compute_units=unit)
    plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=unit)
    ops = plan.model_structure.program.functions["main"].block.operations
    placement = {}
    for op in ops:
        if op.operator_name != "const":
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            key = f"{op.operator_name}:{op.outputs[0].name}"
            placement[key] = type(usage.preferred_compute_device).__name__ if usage else None
    if not placement:
        raise RuntimeError(f"Core ML compute plan is missing the projection: {[(op.operator_name,op.outputs) for op in ops]}")
    def coreml(x):
        # Include representation changes, CPU visibility and returning to the MLX graph.
        features = np.ascontiguousarray(np.asarray(x.astype(mx.float16)).T.reshape(1,8192,1,rows))
        y = model.predict({"x": features})["context_kv"]
        return mx.array(np.ascontiguousarray(y.reshape(-1,rows).T)).astype(mx.bfloat16)

    def metal(x):
        return x @ w.T

    mx.random.seed(718)
    batch = [mx.random.normal((rows,8192), dtype=mx.bfloat16) for _ in range(4)]
    mx.eval(batch)
    ref = metal(batch[0]).astype(mx.float32)
    observed = coreml(batch[0]).astype(mx.float32)
    error = mx.sqrt(mx.sum((ref-observed)**2) / mx.sum(ref**2)).item()
    if not 0 <= error < 0.02:
        raise ValueError(f"Core ML output differs from trained BF16 projection: relative RMS {error}")
    samples = {"metal": [], "coreml": []}
    rng = random.Random(43)
    for i in range(trials+4):
        x = batch[i % len(batch)]
        order = list(samples)
        rng.shuffle(order)
        for name in order:
            start = time.perf_counter_ns()
            mx.eval(metal(x) if name == "metal" else coreml(x))
            if i >= 4:
                samples[name].append((time.perf_counter_ns()-start)/1e6)
    return {"device": mx.device_info()["device_name"], "rows": rows, "draft_layers": layers,
            "projection": [8192, layers*2048], "coreml_plan": placement, "relative_rms": error,
            "trials": trials, "median_ms": {k: round(statistics.median(v),4) for k,v in samples.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("draft", type=Path, help="official DSpark safetensors or its K/V subset")
    p.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--layers", type=int, choices=range(1,6), default=5)
    p.add_argument("--trials", type=int, default=21)
    args = p.parse_args()
    if min(args.rows) < 1 or args.trials < 1:
        p.error("Rows and trials must be positive")
    weights = mx.load(str(args.draft))
    for rows in args.rows:
        print(json.dumps(measure(weights, rows, args.layers, args.trials)), flush=True)
