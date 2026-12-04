"""Inference on a contiguous range of Ergo layers, directly from the Amazon MXFP4 files."""
import json
import sys
from pathlib import Path

import mlx.core as mx

from hexa.ernie.st import Checkpoint
from kernels import metal_routes, mlx_routes, normalize_and_mix


MAX_VERIFY_ROWS = 64


def rms(x, weight):
    return mx.fast.rms_norm(x.astype(mx.float32), weight, 1e-12).astype(x.dtype)


def relu2(x):
    return mx.square(mx.maximum(x, 0))


def residual_scales(w):
    gate = mx.sigmoid(w)
    return gate, mx.sqrt(1 + gate) * mx.exp(-0.5 * mx.logaddexp(0, w))


def pack_layer(source, index):
    prefix = f"layers.{index}."
    weights = {}
    names = source.names(prefix)
    # MLX reads each shard directly into unified memory. A NumPy copy of every
    # multi-gigabyte expert tensor adds page faults and doubles the staging traffic.
    shards = {f: mx.load(str(Path(source.path) / f)) for f in {source.where[n] for n in names}}
    for name in names:
        key = name[len(prefix):]
        value = shards[source.where[name]][name]
        if key in ("feed_forward.up_proj", "feed_forward.down_proj"):
            value = value.view(mx.uint32)
        if key in ("feed_forward.shared_up_proj", "feed_forward.shared_down_proj"):
            value = mx.contiguous(value.T)
        if key == "feed_forward.gate_kernel":
            value = value.astype(mx.float32)
        if key.startswith(("post_attention_residual", "post_ffn_residual")):
            weights[key], weights[key + "_skip"] = residual_scales(value)
        else:
            weights[key] = value
    mx.eval(list(weights.values()))
    source.release_mappings()
    return weights


def attention(x, w, previous, offset, local, window, rope_theta, project=None):
    fused = (project(x, w["attention.wqkv.weight"]).astype(mx.bfloat16)
             if project else x @ w["attention.wqkv.weight"].T)
    y, cache = attention_values(fused, w, previous, offset, local, window, rope_theta)
    return (project(y, w["attention.wo.weight"]) if project else y @ w["attention.wo.weight"].T), cache


def attention_values(fused, w, previous, offset, local, window, rope_theta):
    """Attention for one independent conversation, following a possibly shared QKV projection."""
    rows = fused.shape[0]
    q_size = w["attention.wo.weight"].shape[1]
    kv_size = q_size // 8
    q, k, v = mx.split(fused, [q_size, q_size+kv_size], axis=-1)
    def heads(a, count):
        return a.reshape(1, rows, count, 128).transpose(0, 2, 1, 3)
    q = rms(heads(q, q_size//128), w["attention.q_norm.weight"])
    k = rms(heads(k, kv_size//128), w["attention.k_norm.weight"])
    v = heads(v, kv_size//128)
    if local:
        q = mx.fast.rope(q, 128, traditional=True, base=rope_theta, scale=1, offset=offset)
        k = mx.fast.rope(k, 128, traditional=True, base=rope_theta, scale=1, offset=offset)
    if previous is not None:
        k = mx.concatenate([previous[0], k], axis=2)
        v = mx.concatenate([previous[1], v], axis=2)
    # Retain the complete preceding attention window if every verification row is rejected.
    # Slice the attention view separately so even one query obeys the local window.
    full_length = k.shape[2]
    length = min(full_length, window + rows - 1) if local else full_length
    keys, values = k[:, :, -length:], v[:, :, -length:]
    mask = "causal" if rows > 1 else None
    if local and rows > 1 and length > window:
        qpos = mx.arange(offset, offset + rows)[:, None]
        kpos = mx.arange(offset + rows - length, offset + rows)[None, :]
        mask = (kpos <= qpos) & (kpos > qpos - window)
    y = mx.fast.scaled_dot_product_attention(q, keys, values, scale=128**-0.5, mask=mask)
    keep = min(full_length, window + min(rows, MAX_VERIFY_ROWS)) if local else full_length
    cache = (k[:, :, -keep:], v[:, :, -keep:])
    y = y.transpose(0, 2, 1, 3).reshape(rows, q_size)
    return y, cache


def feedforward(x, w, router, fused_mix=False):
    if "feed_forward.up.weight" in w:
        return relu2(x @ w["feed_forward.up.weight"].T) @ w["feed_forward.down.weight"].T
    logits = x.astype(mx.float32) @ w["feed_forward.gate_kernel"]
    ids, mix = router(logits, w["feed_forward.router_bias"])
    flat = ids.reshape(-1)
    gather = dict(group_size=32, bits=4, mode="mxfp4")
    rows = x.shape[0]
    if rows >= 8:
        order = mx.argsort(flat)
        routes = flat[order]
        inputs = x[order // 8]
        gather["sorted_indices"] = True
    else:
        routes = flat
        inputs = x if rows == 1 else mx.repeat(x, 8, axis=0)
    def project(a, name):
        return mx.gather_qmm(a, w["feed_forward." + name], w["feed_forward." + name + "_scale"],
                             rhs_indices=routes, **gather)
    y = project(relu2(project(inputs[:, None, :], "up_proj")), "down_proj").squeeze(1)
    shared = relu2(x @ w["feed_forward.shared_up_proj"].T) @ w["feed_forward.shared_down_proj"].T
    if fused_mix:
        inverse = mx.argsort(order) if rows >= 8 else mx.arange(rows * 8, dtype=mx.uint32)
        return normalize_and_mix(y, shared, ids, mix, inverse, w["feed_forward.expert_output_norm.scale"],
                                 w["feed_forward.shared_expert_output_norm.scale"])
    y = (mx.fast.rms_norm(y.astype(mx.float32), None, 1e-12)
         * w["feed_forward.expert_output_norm.scale"][routes]).astype(x.dtype)
    if rows >= 8:
        y = y[mx.argsort(order)]
    routed = (y.reshape(rows, 8, -1) * mix.astype(mx.float32)[:, :, None]).sum(axis=1).astype(x.dtype)
    return routed + rms(shared, w["feed_forward.shared_expert_output_norm.scale"])


@mx.compile
def compiled_metal_ffn(x, weights):
    return feedforward(x, weights, metal_routes, fused_mix=True)


class Stage:
    def __init__(self, root, first, end, before_layer=None):
        self.first, self.end = first, end
        self.source = Checkpoint(str(root))
        cfg = json.loads((Path(root) / "config.json").read_text())
        expected = {"model_type": "ergo", "num_hidden_layers": 64, "hidden_size": 8192,
                    "num_experts": 256, "num_experts_per_tok": 8, "num_dense_blocks": 1,
                    "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128}
        if any(cfg.get(k) != v for k, v in expected.items()) or not 0 <= first < end <= 64:
            raise ValueError("This tester targets the official 64-layer Ergo MXFP4 architecture")
        self.cfg = cfg
        names = [k for i in range(first, end) for k in self.source.names(f"layers.{i}.")]
        if end == 64:
            names += ["output.weight", "norm.weight"]
        size = sum(int(self.source.get(k).nbytes) for k in names)
        self.source.release_mappings()
        budget = mx.device_info()["max_recommended_working_set_size"]
        if size + 12 * 1024**3 > budget:
            raise MemoryError(f"Stage requires {size/1024**3:.1f} GiB plus working space; choose another split")
        mx.set_memory_limit(budget)
        # Pin only this process's stage plus room for the shared DSpark head and
        # KV/scratch. The guard above preserves headroom below the OS GPU limit.
        self.wired_bytes = size + 8 * 1024**3
        mx.set_wired_limit(self.wired_bytes)
        mx.set_cache_limit(384 * 1024**2)
        self.layers = []
        for i in range(first, end):
            if before_layer is not None:
                before_layer()
            self.layers.append(pack_layer(self.source, i))
            if (i - first + 1) % 8 == 0 or i + 1 == end:
                print(f"loaded layers {first}..{i} ({mx.get_active_memory()/1024**3:.1f} GiB)", file=sys.stderr, flush=True)
        if end == 64:
            def output_weight(name):
                return mx.load(str(Path(root) / self.source.where[name]))[name]
            self.head = output_weight("output.weight")
            self.norm = output_weight("norm.weight")
            mx.eval(self.head, self.norm)
            self.source.release_mappings()
        self.reset("metal")

    def embed(self, ids):
        # The FP32 embedding table is 8 GiB. Copy only the requested vocabulary rows.
        return mx.array(self.source.get("tok_embeddings.weight")[ids])

    def reset(self, mode):
        self.offset = 0
        self.cache = [None] * len(self.layers)
        self.ffn = {"mlx": lambda x, w: feedforward(x, w, mlx_routes),
                    "metal": compiled_metal_ffn}[mode]

    def trim(self, count):
        if not 0 <= count <= min(MAX_VERIFY_ROWS, self.offset):
            raise ValueError("Can only roll back a single draft block")
        if count:
            self.cache = [(k[:, :, :-count], v[:, :, :-count]) for k, v in self.cache]
            self.offset -= count

    def forward(self, x, capture=()):
        taps = {}
        rows = x.shape[0]
        for j, w in enumerate(self.layers):
            i = self.first + j
            h = rms(x, w["attention_norm.weight"]).astype(mx.bfloat16)
            a, self.cache[j] = attention(h, w, self.cache[j], self.offset,
                                         (i+1) % self.cfg["global_attention_every_n_layers"] != 0,
                                         self.cfg["local_attention_window"], self.cfg["rope_theta"])
            x = (rms(a.astype(mx.float32), w["post_attention_norm.weight"]) * w["post_attention_residual.scale"]
                 + x * w["post_attention_residual.scale_skip"])
            f = self.ffn(rms(x, w["ffn_norm.weight"]).astype(mx.bfloat16), w)
            x = (rms(f.astype(mx.float32), w["post_ffn_norm.weight"]) * w["post_ffn_residual.scale"]
                 + x * w["post_ffn_residual.scale_skip"])
            if i in capture:
                taps[i] = x.astype(mx.bfloat16)
        self.offset += rows
        return x, taps

    def logits(self, x):
        return rms(x, self.norm).astype(mx.bfloat16) @ self.head.T
