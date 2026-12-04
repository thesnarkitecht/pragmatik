"""Check actual Metal kernels and rank collectives against unsharded operations, without weights."""
import argparse
import json
from pathlib import Path
import socket

import mlx.core as mx

from .kernels import Gemv8
from .layout import layout
from .model import Config
from .sparse_attention import selected_attention


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("ring", "jaccl"), required=True)
    ap.add_argument("--expect", type=int, required=True)
    args = ap.parse_args()
    group = mx.distributed.init(backend=args.backend, strict=True)
    rank, size = group.rank(), group.size()
    if size != args.expect or not mx.metal.is_available():
        raise RuntimeError(f"Expected {args.expect} ranks with Metal, initialized {size}")
    mx.set_cache_limit(32 * 1024**2)
    cfg = Config(Path(__file__).parent)
    part = layout(cfg, rank, size)
    a, b = part.expert
    g0, g1 = part.groups
    heads = part.heads[1] - part.heads[0]
    mx.random.seed(5517)
    # Every rank builds the same small, unsharded oracle, including the same scale bytes.
    x = mx.random.normal((3, 2048))
    w, s = mx.quantize(mx.random.normal((64, 2048)) * 0.03125, mode="mxfp8")
    kernel = Gemv8()
    local = kernel.mxfp8(x[:, a:b], w[:, a//4:b//4], s[:, a//32:b//32])
    total = mx.distributed.all_sum(local, group=group)
    ref = x @ mx.dequantize(w, s, mode="mxfp8", dtype=mx.float32).T
    gx = mx.random.normal((3, cfg.o_groups, 256))
    gw, gs = mx.quantize(mx.random.normal((cfg.o_groups, 64, 256)) * 0.03125, mode="mxfp8")
    gate = mx.random.normal((3, cfg.o_groups, 64))[:, g0:g1]
    gy = kernel.mxfp8(gx[:, g0:g1], gw[g0:g1], gs[g0:g1], gate)
    gref = mx.einsum("tgi,gni->tgn", gx[:, g0:g1], mx.dequantize(gw[g0:g1], gs[g0:g1], mode="mxfp8", dtype=mx.float32))
    gref = gref * mx.sigmoid(gate)
    ew, es = mx.quantize(mx.random.normal((2, 64, 2048)) * 0.03125, mode="mxfp4")
    ids = mx.array([0, 1, 0])
    expert = mx.gather_qmm(x[:, None, a:b], ew[..., a//8:b//8], es[..., a//32:b//32],
                           rhs_indices=ids, mode="mxfp4", group_size=32, bits=4)
    eref = mx.einsum("tk,tnk->tn", x, mx.dequantize(ew, es, mode="mxfp4", dtype=mx.float32)[ids])
    etotal = mx.distributed.all_sum(expert[:, 0], group=group)
    q = mx.random.normal((heads, 2, 576))
    selected = cfg.idx_topk + cfg.window
    keys = mx.random.normal((selected, 576))
    indices = mx.broadcast_to(mx.arange(selected), (2, selected))
    mask = mx.zeros((2, selected))
    sinks = mx.zeros((heads,))
    att = selected_attention(q, keys, indices, mask, sinks, 576**-0.5, 512)
    dots = (q @ keys.T) * 576**-0.5
    probs = mx.softmax(mx.pad(dots, [(0, 0), (0, 0), (0, 1)]), axis=-1)[..., :-1]
    pairs = [(total, ref), (gy, gref), (etotal, eref), (att, probs @ keys[:, :512])]
    errors = mx.stack([mx.max(mx.abs(actual - expected)) for actual, expected in pairs])
    gathered = mx.distributed.all_gather(errors[None], group=group)
    errors = mx.max(gathered, axis=0).tolist()
    print(json.dumps({"rank": rank, "host": socket.gethostname(), "heads": heads, "expert_width": b-a,
                      "max_abs_errors_across_ranks": dict(zip(["fp8_sum", "grouped_mma", "fp4_sum", "sparse_attention"], errors))}), flush=True)
    if not all(e < 0.001 for e in errors):
        raise RuntimeError(f"Kernel or collective disagreed with unsharded reference: {errors}")


if __name__ == "__main__":
    main()
