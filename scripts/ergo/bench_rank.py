"""Time official Ergo weight slices on one Mac. This does not run distributed inference."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import mlx.core as mx
import numpy as np

from hexa.ernie.st import Checkpoint


def timings(func, inputs):
    samples = []
    for x in inputs:
        start = time.perf_counter()
        out = func(x)
        mx.eval(out)
        samples.append(1000 * (time.perf_counter() - start))
    if not mx.all(mx.isfinite(out)).item():
        raise ValueError("Nonfinite benchmark result")
    return round(statistics.median(samples[4:]), 3)


def measure(root, ranks, prefill_rows, compare_placement):
    # Benchmark the largest attention rank. Expert columns are split on MXFP4 groups.
    source = Checkpoint(str(root))
    rope_theta = json.loads((root / "config.json").read_text())["rope_theta"]
    hidden, head_dim = 8192, 128
    kv_heads = math.ceil(8 / ranks)
    q_heads = 8 * kv_heads
    q_size, kv_size = q_heads * head_dim, kv_heads * head_dim
    expert_width = 32 * math.ceil(4096 / (32 * ranks))
    shared_width = 32 * math.ceil(8192 / (32 * ranks))
    dense_width = 32 * math.ceil(32768 / (32 * ranks))

    def array(name, select=(), transpose=False, packed=False):
        raw = source.get(name)
        if transpose:
            raw = raw.T
        data = np.ascontiguousarray(raw[select])
        if packed:
            data = data.view(np.uint32)
        arr = mx.array(data)
        if source.info(name)[0] == "BF16":
            arr = arr.view(mx.bfloat16)
        return arr

    prefix = "layers.2."
    def layer(name, *args, **kwargs):
        return array(prefix + name, *args, **kwargs)

    wqkv = "attention.wqkv.weight"
    qkv = mx.concatenate([layer(wqkv, slice(0, q_size)),
                          layer(wqkv, slice(hidden, hidden + kv_size)),
                          layer(wqkv, slice(hidden + 1024, hidden + 1024 + kv_size))])
    wo = layer("attention.wo.weight", (slice(None), slice(q_size)))
    qnorm, knorm = (layer("attention." + x + "_norm.weight") for x in ("q", "k"))
    gate = layer("feed_forward.gate_kernel").astype(mx.float32)
    bias = layer("feed_forward.router_bias")
    up = layer("feed_forward.up_proj", (slice(None), slice(expert_width)), packed=True)
    us = layer("feed_forward.up_proj_scale", (slice(None), slice(expert_width)))
    down = layer("feed_forward.down_proj", (..., slice(expert_width // 2)), packed=True)
    ds = layer("feed_forward.down_proj_scale", (..., slice(expert_width // 32)))
    expert_norm = layer("feed_forward.expert_output_norm.scale")
    shared_up = layer("feed_forward.shared_up_proj", slice(shared_width), transpose=True)
    shared_down = layer("feed_forward.shared_down_proj", (slice(None), slice(shared_width)), transpose=True)
    shared_norm = layer("feed_forward.shared_expert_output_norm.scale")
    pre_attn = layer("attention_norm.weight")
    post_attn = layer("post_attention_norm.weight")
    pre_ffn = layer("ffn_norm.weight")
    post_ffn = layer("post_ffn_norm.weight")
    def residual_scales(name):
        w = layer(name)
        g = mx.sigmoid(w)
        return g, mx.sqrt(1 + g) * mx.exp(-0.5 * mx.logaddexp(0, w))
    attn_g, attn_r = residual_scales("post_attention_residual.scale")
    ffn_g, ffn_r = residual_scales("post_ffn_residual.scale")
    dense_up = array("layers.0.feed_forward.up.weight", slice(dense_width))
    dense_down = array("layers.0.feed_forward.down.weight", (slice(None), slice(dense_width)))
    head = array("output.weight", slice(math.ceil(262144 / ranks)))
    cache_shape = (1, kv_heads, 511, head_dim)
    keys, values = (mx.random.normal(cache_shape, dtype=mx.bfloat16) for _ in range(2))
    xs = [mx.random.normal((1, hidden), dtype=mx.bfloat16) for _ in range(25)]
    mx.eval(qkv, wo, qnorm, knorm, gate, bias, up, us, down, ds, expert_norm, shared_up,
            shared_down, shared_norm, pre_attn, post_attn, pre_ffn, post_ffn,
            attn_g, attn_r, ffn_g, ffn_r, dense_up, dense_down, head, keys, values, *xs)
    source.release_mappings()

    def rms(a, w):
        return mx.fast.rms_norm(a.astype(mx.float32), w, 1e-12).astype(a.dtype)

    @mx.compile
    def attention(x):
        projected = x @ qkv.T
        q, k, v = mx.split(projected, [q_size, q_size + kv_size], axis=-1)
        q = rms(q.reshape(1, q_heads, 1, head_dim), qnorm)
        k = rms(k.reshape(1, kv_heads, 1, head_dim), knorm)
        q = mx.fast.rope(q, head_dim, traditional=True, base=rope_theta, scale=1, offset=511)
        k = mx.fast.rope(k, head_dim, traditional=True, base=rope_theta, scale=1, offset=511)
        all_k = mx.concatenate([keys, k], axis=2)
        all_v = mx.concatenate([values, v.reshape(1, kv_heads, 1, head_dim)], axis=2)
        y = mx.fast.scaled_dot_product_attention(q, all_k, all_v, scale=head_dim**-.5)
        return y.reshape(1, q_size) @ wo.T

    @mx.compile
    def feedforward(x):
        scores = mx.sigmoid(x.astype(mx.float32) @ gate)
        ids = mx.argpartition(-(scores + bias), kth=7, axis=-1)[..., :8]
        weights = mx.take_along_axis(scores, ids, axis=-1)
        weights = (2.828427 * weights / weights.sum(axis=-1, keepdims=True)).astype(x.dtype)
        expert_ids = ids.reshape(-1)
        rows = x.shape[0]
        sorted_routes = rows > 1
        if sorted_routes:
            order = mx.argsort(expert_ids)
            inverse = mx.argsort(order)
            expert_ids = expert_ids[order]
            inputs = x[order // 8]
        else:
            inputs = x
        y = mx.gather_qmm(inputs[:, None, :], up, us, rhs_indices=expert_ids,
                          sorted_indices=sorted_routes, mode="mxfp4", bits=4, group_size=32)
        y = mx.square(mx.maximum(y, 0))
        y = mx.gather_qmm(y, down, ds, rhs_indices=expert_ids, sorted_indices=sorted_routes,
                          mode="mxfp4", bits=4, group_size=32).squeeze(-2)
        # In real TP ranks must combine partial down projections before these norms.
        y = mx.fast.rms_norm(y.astype(mx.float32), None, 1e-12)
        y = (y * expert_norm[expert_ids]).astype(x.dtype)
        if sorted_routes:
            y = y[inverse]
        y = y.reshape(rows, 8, hidden)
        shared = mx.square(mx.maximum(x @ shared_up.T, 0)) @ shared_down.T
        return (y.astype(mx.float32) * weights[..., None]).sum(axis=1) + rms(shared, shared_norm)

    @mx.compile
    def dense(x):
        return mx.square(mx.maximum(x @ dense_up.T, 0)) @ dense_down.T

    @mx.compile
    def logits(x):
        return x @ head.T

    @mx.compile
    def project_attention(x):
        projected = x @ qkv.T
        return projected[:, :q_size] @ wo.T, projected[:, q_size:]

    def eight_layers(x):
        # Dependent blocks share weights. Use one host synchronization per eight layers.
        for _ in range(8):
            a = attention(rms(x.astype(mx.float32), pre_attn).astype(mx.bfloat16))
            x = attn_r * x + attn_g * rms(a.astype(mx.float32), post_attn)
            f = feedforward(rms(x, pre_ffn).astype(mx.bfloat16))
            x = ffn_r * x + ffn_g * rms(f.astype(mx.float32), post_ffn)
        return x

    ms = {name: timings(fn, xs) for name, fn in [("attention_512", attention),
          ("routed_and_shared_mlp", feedforward), ("dense_first_mlp", dense),
          ("lm_head", logits), ("eight_dependent_blocks", eight_layers)]}
    checks = {}
    if prefill_rows:
        batch = [mx.random.normal((prefill_rows, hidden), dtype=mx.bfloat16) for _ in range(10)]
        mx.eval(*batch)
        ms[f"routed_and_shared_mlp_rows_{prefill_rows}"] = timings(feedforward, batch)
        # Use both projections. Keep the K/V rows observable without running attention.
        proj_samples = []
        for x in batch:
            start = time.perf_counter()
            projected, kv = project_attention(x)
            mx.eval(projected, kv)
            proj_samples.append(1000 * (time.perf_counter() - start))
        ms[f"attention_projections_rows_{prefill_rows}"] = round(statistics.median(proj_samples[4:]), 3)
        indices = [0, prefill_rows // 2, prefill_rows - 1]
        ref = mx.concatenate([feedforward(batch[0][i:i+1]) for i in indices])
        actual = feedforward(batch[0])[mx.array(indices)]
        relative = mx.sqrt(mx.sum((actual - ref)**2) / mx.sum(ref**2)).item()
        if not 0 <= relative < 0.03:
            raise ValueError(f"Batched routing disagrees with individual rows: {relative}")
        checks["batch_relative_rms_error"] = round(relative, 5)
    placement = {}
    if compare_placement:
        # The EP rank owns whole experts. The TP rank owns part of every expert.
        # Both measurements start with selected routes and exclude the shared MLP.
        n_local = math.ceil(256 / ranks)
        ep_weights = [layer("feed_forward." + name, slice(n_local), packed=packed)
                      for name, packed in [("up_proj", True), ("up_proj_scale", False),
                                           ("down_proj", True), ("down_proj_scale", False)]]
        ep_norm = expert_norm[:n_local]
        mx.eval(*ep_weights, ep_norm)
        rng = np.random.default_rng(19)
        @mx.compile
        def routed(x, ids, mix, u, su, d, sd, norm):
            y = mx.gather_qmm(x[:, None, :], u, su, rhs_indices=ids,
                              mode="mxfp4", bits=4, group_size=32)
            y = mx.gather_qmm(mx.square(mx.maximum(y, 0)), d, sd, rhs_indices=ids,
                              mode="mxfp4", bits=4, group_size=32).squeeze(-2)
            y = mx.fast.rms_norm(y.astype(mx.float32), None, 1e-12)
            y = (y * norm[ids]).astype(x.dtype)
            return (y.astype(mx.float32) * mix[:, None]).sum(axis=0)

        for label, count, available, arrays, norm in [
            ("tp_eight", 8, 256, [up, us, down, ds], expert_norm),
            *[(f"ep_{count}", count, n_local, ep_weights, ep_norm) for count in (2, 3, 4, 5, 6, 8)],
        ]:
            inputs = []
            for x in xs:
                ids = mx.array(rng.choice(available, count, replace=False).astype(np.uint32))
                mix = mx.array(rng.uniform(.05, .8, count).astype(np.float32))
                mx.eval(ids, mix)
                inputs.append((x, ids, mix))
            placement[label] = timings(lambda args: routed(*args, *arrays, norm), inputs)
        x, ids, mix = inputs[-1]
        combined = routed(x, ids, mix, *ep_weights, ep_norm)
        first = routed(x, ids[:3], mix[:3], *ep_weights, ep_norm)
        rest = routed(x, ids[3:], mix[3:], *ep_weights, ep_norm)
        relative = mx.sqrt(mx.sum((first + rest - combined)**2) / mx.sum(combined**2)).item()
        if not 0 <= relative < 0.002:
            raise ValueError(f"Splitting whole expert outputs changed their sum: {relative}")
        checks["split_expert_sum_relative_error"] = relative
    return {"device": mx.device_info()["device_name"], "tp_shape": ranks,
            "expert_width": expert_width, "shared_width": shared_width,
            "q_heads": q_heads, "kv_heads": kv_heads, "milliseconds": ms,
            "routed_placement_ms": placement, "checks": checks,
            "peak_GiB": round(mx.get_peak_memory() / 1024**3, 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--ranks", choices=(4, 6), type=int, required=True)
    parser.add_argument("--prefill-rows", choices=(0, 128, 256, 512), type=int, default=0)
    parser.add_argument("--expert-placement", action="store_true",
                        help="compare a tensor slice with complete experts on one rank")
    args = parser.parse_args()
    mx.random.seed(19)
    mx.set_cache_limit(256 * 1024**2)
    mx.set_memory_limit(10 * 1024**3)
    print(json.dumps(measure(args.snapshot, args.ranks, args.prefill_rows, args.expert_placement)), flush=True)
