"""Load the original text backbone without expanding the routed experts to BF16."""

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.deepseek_v41.config import ModelConfig
from mlx_vlm.models.deepseek_v41.language import LanguageModel

from hexa.ernie.st import Checkpoint


class NativeExperts(nn.Module):
    """One projection for every expert, with the checkpoint's original E2M1 codes."""

    def __init__(self, checkpoint, prefix, projection, expert_ids, rows=slice(None)):
        super().__init__()
        names = [f"{prefix}.{i}.{projection}" for i in expert_ids]
        codes = np.stack([checkpoint.get(n + ".weight")[rows] for n in names])
        self.weight = mx.array(codes.view(np.uint32))
        del codes
        self.scales = mx.array(np.stack([checkpoint.get(n + ".scale")[rows] for n in names]))
        if self.scales.shape != (*self.weight.shape[:-1], self.weight.shape[-1] // 4):
            raise ValueError(f"Expected one E8M0 scale per 32 expert weights: {prefix}")
        mx.eval(self.weight, self.scales)

    def __call__(self, x, indices, sorted_indices=False):
        return mx.gather_qmm(x, self.weight, self.scales, rhs_indices=indices,
                             transpose=True, group_size=32, bits=4, mode="mxfp4",
                             sorted_indices=sorted_indices)


class MappedEngram(nn.Module):
    """Look up rows in the native 203 GB Engram tables without uploading the tables."""

    def __init__(self, checkpoint, name):
        super().__init__()
        self._rows = checkpoint.get(name + ".weight").view(np.uint32)
        self._scales = checkpoint.get(name + ".scale")

    def __call__(self, ids):
        rows = np.asarray(ids)
        return mx.dequantize(mx.array(self._rows[rows]), mx.array(self._scales[rows]),
                             group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)


def dense_tensor(checkpoint, name):
    dtype, shape = checkpoint.info(name)
    array = mx.array(checkpoint.get(name))
    if dtype == "BF16":
        return array.view(mx.bfloat16)
    if dtype == "F8_E4M3":
        scale_name = name.removesuffix(".weight") + ".scale"
        scales = mx.array(checkpoint.get(scale_name))
        if scales.shape != ((shape[0] + 31) // 32, shape[1] // 32):
            raise ValueError(f"Invalid 32x32 FP8 scales for {name}")
        return mx.dequantize(array.view(mx.uint32), mx.repeat(scales, 32, axis=0)[:shape[0]],
                             group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
    if dtype in {"F32", "F16"}:
        return array
    raise ValueError(f"Unexpected dense type for {name}: {dtype}")


class ShardedExperts(nn.Module):
    """Gather the six expert outputs in their original slots before the FP32 reduction."""

    def __init__(self, local, expert_ids, comm):
        super().__init__()
        self.local = local
        self.first = expert_ids.start
        self.stop = expert_ids.stop
        self.comm = comm

    def __call__(self, x, indices, weights):
        own = (indices >= self.first) & (indices < self.stop)
        local_ids = mx.where(own, indices - self.first, 0)
        y = self.local(x, local_ids, weights)
        return self.comm.all_sum(mx.where(own[..., None], y, mx.zeros_like(y)))


def load_text(root, progress=None, *, comm=None, layout="experts"):
    root = Path(root)
    config_bytes = (root / "config.json").read_bytes()
    if (hashlib.sha256(config_bytes).hexdigest() != "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
            or hashlib.sha256((root / "model.safetensors.index.json").read_bytes()).hexdigest()
            != "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8"):
        raise ValueError("Expected the original DeepSeek-V4.1-Flash-1017 configuration and shard index")
    raw = json.loads(config_bytes)
    checkpoint = Checkpoint(root)
    config = ModelConfig.from_dict(raw)
    recommended = mx.device_info()["max_recommended_working_set_size"]
    size = comm.size if comm else 1
    if recommended < 32_000_000_000 + 328_000_000_000 // size:
        raise ValueError(f"Insufficient Metal working set for {size} rank(s)")
    experts = config.n_routed_experts
    if experts % size:
        raise ValueError("The number of routed experts must divide evenly across ranks")
    rank = comm.rank if comm else 0
    expert_ids = range(rank * experts // size, (rank + 1) * experts // size)
    rows = {}
    if layout == "rows":
        inter = config.moe_intermediate_size
        part_width = ((config.hidden_size + 8 * size - 1) // (8 * size)) * 8
        if inter % (32 * size) or (size - 1) * part_width >= config.hidden_size:
            raise ValueError("The rank count cannot preserve aligned expert output rows")
        first = rank * part_width
        activation_rows = slice(rank * inter // size, (rank + 1) * inter // size)
        rows = {"w1": activation_rows, "w3": activation_rows,
                "w2": slice(first, min(first + part_width, config.hidden_size))}
        expert_ids = range(experts)
    elif layout != "experts":
        raise ValueError(f"Unknown expert layout {layout}")
    model = LanguageModel(config)
    model._engram_source = str(root)
    model.embed_tokens.weight = dense_tensor(checkpoint, "embed.weight")
    model.norm.weight = dense_tensor(checkpoint, "norm.weight")
    model.head.weight = dense_tensor(checkpoint, "head.weight").astype(mx.float32)
    mx.eval(model.embed_tokens.weight, model.norm.weight, model.head.weight)

    for index, layer in enumerate(model.layers):
        load_block(checkpoint, layer, f"layers.{index}.", config, expert_ids, rows)
        if size > 1 and layout == "rows":
            from .parallel import RowMoE
            layer.ffn = RowMoE(layer.ffn, comm, first, config.hidden_size, part_width)
        elif size > 1:
            layer.ffn.switch_mlp = ShardedExperts(layer.ffn.switch_mlp, expert_ids, comm)
        if progress:
            progress(index + 1, len(model.layers))
    return model


def load_block(checkpoint, layer, prefix, config, expert_ids, rows=None):
    expert_prefix = prefix + "ffn.experts"
    # A 1017 backbone layer occupies one ~7.4 GB file. Sequential reads avoid
    # faulting tens of thousands of disjoint expert slices from a cold SSD.
    for shard in {checkpoint.where[n] for n in checkpoint.names(expert_prefix + ".")}:
        if (Path(checkpoint.path) / shard).stat().st_size <= 12 * 1024**3:
            checkpoint.read_shard(shard)
    for projection, slot in (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj")):
        setattr(layer.ffn.switch_mlp, slot, NativeExperts(checkpoint, expert_prefix, projection,
                                                          expert_ids, (rows or {}).get(projection, slice(None))))
    if layer.engram is not None:
        layer.engram.embed = MappedEngram(checkpoint, prefix + "engram.embed")
    weights = {}
    for source in checkpoint.names(prefix):
        name = source[len(prefix):]
        if name.startswith(("ffn.experts.", "engram.embed.", "markov_head.", "confidence_head.")) or name.endswith(".scale"):
            continue
        value = dense_tensor(checkpoint, source)
        if name.startswith("ffn.shared_experts."):
            for old, new in ((".w1.", ".gate_proj."), (".w2.", ".down_proj."), (".w3.", ".up_proj.")):
                name = name.replace(old, new)
        if name == "attn.wo_a.weight":
            value = value.reshape(config.o_groups, config.o_lora_rank, -1)
        if name == "ffn.gate.weight":
            value = value.astype(mx.float32)
        weights[name] = value
    # Include the packed parameters in strict validation, without copying them.
    for slot in ("gate_proj", "up_proj", "down_proj"):
        group = getattr(layer.ffn.switch_mlp, slot)
        weights[f"ffn.switch_mlp.{slot}.weight"] = group.weight
        weights[f"ffn.switch_mlp.{slot}.scales"] = group.scales
    layer.load_weights(list(weights.items()), strict=True)
    mx.eval(layer.parameters())
    checkpoint.release_mappings()
