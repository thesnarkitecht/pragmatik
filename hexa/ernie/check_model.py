"""Check known next-token predictions across physical ranks with one trunk layer resident at a time."""
import argparse
import gc
import json
import os
from pathlib import Path
import socket

import mlx.core as mx

from . import model
from .layout import filenames, layout, resolve_shards
from .st import Checkpoint

# Greedy response of the native four-Mac HTTP service to "The capital of France is".
PROMPT = [2029, 10301, 1507, 13573, 1543]
EXPECTED = [16943, 1229, 1726]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True, type=int)
    args = parser.parse_args()
    mx.set_cache_limit(128 * 1024**2)
    mx.set_memory_limit(8 * 1024**3)
    comm = model.Comm(mx.distributed.init(backend="jaccl", strict=True))
    if comm.size != args.size:
        raise RuntimeError(f"Expected {args.size} ranks, initialized {comm.size}")
    cfg = model.Config(Path(model.__file__).parent)
    names = filenames(cfg.n_layer)[:-1]
    root = os.environ.get("ERNIE_SHARD_ROOT", "~/models")
    dirs, donors = resolve_shards(root, cfg, comm.rank, comm.size, names)
    ck = None if dirs else Checkpoint(os.path.expanduser(os.environ.get(
        "ERNIE_CHECKPOINT", "~/models/ERNIE-5.5-Flash-Preview")))
    select = model.slice_tp4(donors, layout(cfg, comm.rank, comm.size)) if donors else model._merge

    def load_file(name):
        files = [mx.load(str(d / name), return_metadata=True) for d in dirs]
        return {k: select(k, [a[k] for a, _ in files]) for k in files[0][0]}, files[0][1]

    if dirs:
        params, _ = load_file(names[0])
        params["lm_head"] = model.Lin(params.pop("lm_head.w"))
        params["layers"] = []
    else:
        params = model.load_rank(ck, cfg, comm.rank, comm.size, layers=[], log=None)
    engine = model.Ernie(cfg, params, comm)
    ids = PROMPT + EXPECTED[:-1]
    count = len(ids)
    x = params["embed"][mx.array(ids)].astype(mx.float32)
    residual = mx.zeros((count, cfg.hc, cfg.hidden))
    coeff = mx.broadcast_to(engine.pc0, (count, 20))
    pos = mx.arange(count)
    hca_cs, mla_cs = model._rope_cs(pos, engine.f_hca), model._rope_cs(pos, engine.f_mla)
    engine._masks = {}
    for i in range(cfg.n_layer):
        if dirs:
            arrays, metadata = load_file(names[i + 1])
            layer = model.unflatten_layer(arrays, json.loads(metadata["lin"]), i)
            del arrays
        else:
            layer = model.load_rank(ck, cfg, comm.rank, comm.size, layers=[i], log=None,
                                    include_globals=False)["layers"][0]
        params["layers"] = [layer]
        engine._prep_decode()
        state = {}
        model._ensure_step_state(engine, state, layer, 0)
        residual, xn, coeff = engine.hcf(x, residual, coeff, layer["hc_attn_fn"], layer["hc_attn_scale"],
                                         layer["hc_attn_base"], layer["attn_norm"])
        if cfg.is_mla(i):
            x = model.mla_step(engine, xn, layer, state, 0, mla_cs)
        else:
            x = model.hca_step(engine, xn, layer, state, 0, hca_cs)
        residual, xn, coeff = engine.hcf(x, residual, coeff, layer["hc_ffn_fn"], layer["hc_ffn_scale"],
                                         layer["hc_ffn_base"], layer["ffn_norm"])
        x = engine.dense(xn, layer) if i < cfg.n_dense else engine.moe(xn, layer)
        mx.eval(x, residual, coeff)
        params["layers"] = []
        del state, layer, xn
        if ck is not None:
            ck.release_mappings()
        gc.collect()
    _, features, _ = engine.hcf(x, residual, coeff, params["hc_head_fn"], params["hc_head_scale"],
                                params["hc_head_base"], params["norm"], head=True)
    predictions = [engine._head(features[i:i+1])[0].item() for i in range(len(PROMPT)-1, count)]
    print(json.dumps({"rank": comm.rank, "host": socket.gethostname(), "layers": cfg.n_layer,
                      "prompt_tokens": PROMPT, "predictions": predictions, "expected": EXPECTED,
                      "peak_mlx_gib": round(mx.get_peak_memory() / 2**30, 2)}), flush=True)
    if predictions != EXPECTED:
        raise RuntimeError(f"Expected {EXPECTED}, received {predictions}")


if __name__ == "__main__":
    main()
