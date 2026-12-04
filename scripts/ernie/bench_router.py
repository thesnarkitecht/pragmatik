"""Compare expert routing and a compiled rank-local MoE block using a trained layer shard."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time
from unittest.mock import patch

import mlx.core as mx

from hexa.ernie import model, routing


def load_block(path, rank, size):
    arrays, meta = mx.load(str(path), return_metadata=True)
    layer = model.unflatten_layer(arrays, json.loads(meta["lin"]), int(path.stem[5:]))
    if "router" not in layer:
        raise ValueError(f"{path} is not a mixture-of-experts layer")
    # Use the real shard's group count when packing the layer. The local Comm leaves
    # the partial output on this GPU, so timings exclude inter-rank reductions.
    engine = model.Ernie.__new__(model.Ernie)
    engine.cfg = model.Config(Path(model.__file__).parent)
    if "ernie_rank" in meta and "ernie_size" in meta:
        rank, size = int(meta["ernie_rank"]), int(meta["ernie_size"])
    elif rank is None or size is None:
        raise ValueError("Legacy shards require --rank and --size")
    part = model.layout(engine.cfg, rank, size)
    engine.G = part.groups[1] - part.groups[0]
    engine.comm = model.Comm()
    engine.P = {"layers": [layer]}
    engine._prep_decode()
    return engine, layer


def samples(methods, inputs, rng, trials):
    timings = {name: [] for name in methods}
    for i in range(trials + 5):
        order = list(methods)
        rng.shuffle(order)
        for name in order:
            start = time.perf_counter_ns()
            mx.eval([methods[name](x) for x in inputs])
            us = (time.perf_counter_ns() - start) / (1000 * len(inputs))
            if i >= 5:
                timings[name].append(round(us, 3))
    return {"median_us": {name: statistics.median(v) for name, v in timings.items()},
            "fused_wins": sum(f < b for b, f in zip(timings["mlx"], timings["fused"])),
            "raw_us": timings}


def measure(engine, layer, rows, seed, trials, compare="routing"):
    rng = random.Random(seed)
    mx.random.seed(seed)
    xs = [mx.random.normal((rows, engine.cfg.hidden)) for _ in range(4)]
    logits = [layer["router"](x) for x in xs]
    mx.eval(xs, logits)
    routes = {}
    blocks = {}
    def mlx_combine(y, weights, shared):
        return mx.concatenate([mx.sum(y * weights[:, :, None], axis=1), shared], axis=-1)

    if compare == "combine":
        attribute = "combine_experts"
        methods = {"mlx": mlx_combine, "fused": routing.combine_experts}
    else:
        attribute = "expert_routes"
        methods = {"mlx": routing._mlx_routes, "fused": routing.expert_routes}
    for name, operation in methods.items():
        if compare == "routing":
            routes[name] = mx.compile(lambda z, op=operation: op(z, layer["e_bias"], layer["e_scale"], 10))
        # Trace a distinct compiled MoE graph with each implementation.
        with patch.object(model, attribute, operation):
            blocks[name] = model.moe_c(engine, layer.copy())
            mx.eval([blocks[name](x) for x in xs])
    if routes:
        for z in logits:
            ref, result = routes["mlx"](z), routes["fused"](z)
            if not all(mx.array_equal(a, b).item() for a, b in zip(ref, result)):
                raise ValueError("Expert IDs or normalized weights differ")
    delta = max(mx.max(mx.abs(blocks["mlx"](x) - blocks["fused"](x))).item() for x in xs)
    if delta != 0:
        raise ValueError(f"Rank-local block outputs differ by {delta}")
    result = {"seed": seed, "rows": rows, "trials": trials, "block_max_abs_error": delta}
    if routes:
        result["router"] = samples(routes, logits, rng, trials)
    result["moe"] = samples(blocks, xs, rng, trials)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("layer", type=Path, help="a native shard, e.g. ~/models/ernie55-tp6/rank4/layer01.safetensors")
    ap.add_argument("--rank", type=int, help="rank for legacy shards without metadata")
    ap.add_argument("--size", type=int, help="world size for legacy shards without metadata")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 7, 8], choices=range(1, 9))
    ap.add_argument("--seeds", type=int, nargs="+", default=[451, 729])
    ap.add_argument("--trials", type=int, default=31)
    ap.add_argument("--compare", choices=("routing", "combine"), default="routing")
    args = ap.parse_args()
    mx.set_cache_limit(96 * 1024**2)
    engine, layer = load_block(args.layer.expanduser(), args.rank, args.size)
    for seed in args.seeds:
        for rows in args.rows:
            print(json.dumps(measure(engine, layer, rows, seed, args.trials, args.compare)), flush=True)
