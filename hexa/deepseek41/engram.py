"""Run the trained n-gram lookup and projection once per verification block."""
import mlx.core as mx
from mlx_vlm.models.deepseek_v41.engram import _engram_apply_gate, _engram_gate_score
from mlx_vlm.models.deepseek_v41.fakequant import fake_quant_fp8_ue8m0

from .kernels import head_logits


def grouped_engram(table, hidden, hashes, masks):
    x = mx.concatenate(hidden, axis=1)
    ids = mx.concatenate(hashes, axis=1)[:, :, table.layer_hash_index, :]
    embeddings = table.embed(ids).astype(x.dtype).flatten(-2)
    kv = head_logits(fake_quant_fp8_ue8m0(embeddings), table.wkv.weight).astype(x.dtype)
    key, value = mx.split(kv, [table.hc_mult * table.dim], axis=-1)
    scale = mx.array(table.dim**-0.5, dtype=mx.float32)
    score = _engram_gate_score(x, key.reshape(x.shape), table.q_weight, table.k_weight,
                               scale, table.eps, table.clamp_value)
    return _engram_apply_gate(x, value, mx.sigmoid(score), ~mx.concatenate(masks, axis=1))
