"""Compare a real seven-token verification block on sharded and unsharded ERNIE layer zero."""
import argparse
import json
import os
from pathlib import Path

import mlx.core as mx

from hexa.ernie import model
from hexa.ernie.st import Checkpoint


def run_layer(cfg, ck, comm, x):
    params = model.load_rank(ck, cfg, comm.rank, comm.size, layers=[0], include_globals=False, log=None)
    params["hc_head_fn"] = model.f32(ck, "model.mhc_contract.hc_head_fn")
    m = model.Ernie(cfg, params, comm)
    layer = params["layers"][0]
    m._masks = {}
    state = {}
    model._ensure_step_state(m, state, layer, 0)
    rows = x.shape[0]
    residual = mx.zeros((rows, cfg.hc, cfg.hidden))
    coeff = mx.broadcast_to(m.pc0, (rows, 20))
    residual, normed, coeff = m.hcf(x, residual, coeff, layer["hc_attn_fn"], layer["hc_attn_scale"],
                                    layer["hc_attn_base"], layer["attn_norm"])
    y = model.hca_step(m, normed, layer, state, 0, model._rope_cs(mx.arange(rows), m.f_hca))
    residual, normed, coeff = m.hcf(y, residual, coeff, layer["hc_ffn_fn"], layer["hc_ffn_scale"],
                                    layer["hc_ffn_base"], layer["ffn_norm"])
    ff = m.dense(normed, layer)
    mx.eval(y, ff)
    return mx.stack([y, ff])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="~/models/ERNIE-5.5-Flash-Preview")
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--backend", choices=["ring", "jaccl"], default="ring")
    args = ap.parse_args()
    mx.set_cache_limit(128 * 1024**2)
    cfg = model.Config(Path(model.__file__).parent)
    ck = Checkpoint(os.path.expanduser(args.source))
    comm = model.Comm(mx.distributed.init(backend=args.backend, strict=True))
    if comm.size != args.size:
        raise RuntimeError(f"Expected {args.size} ranks, initialized {comm.size}")
    mx.random.seed(1004)
    x = mx.random.normal((7, cfg.hidden)) * 0.05
    actual = run_layer(cfg, ck, comm, x)
    oracle = run_layer(cfg, ck, model.Comm(), x) if comm.rank == 0 else mx.zeros_like(actual)
    expected = comm.sum(oracle)
    delta = actual - expected
    rel = mx.sqrt(mx.mean(delta**2, axis=(1, 2)) / mx.mean(expected**2, axis=(1, 2)))
    worst = mx.max(comm.gather(rel[None, :]), axis=0).tolist()
    if comm.rank == 0:
        print(json.dumps({"ranks": comm.size, "layer": 0, "rows": 7, "attention_relative_rms": worst[0],
                          "ffn_relative_rms": worst[1]}), flush=True)
    if not all(e < 1e-4 for e in worst):
        raise RuntimeError(f"Layer outputs disagree with the unsharded reference: {worst}")


if __name__ == "__main__":
    main()
