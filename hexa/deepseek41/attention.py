"""Shared query and output projections for an exact block of verifier positions."""
import mlx.core as mx
from mlx_vlm.models.deepseek_v41.fakequant import fake_quant_fp8_ue8m0

from .kernels import head_logits


def prepare_queries(attn, inputs):
    x = mx.concatenate(inputs, axis=1)
    low_rank = head_logits(fake_quant_fp8_ue8m0(x), attn.wq_a.weight).astype(x.dtype)
    normalized = attn.q_norm(low_rank)
    query = head_logits(fake_quant_fp8_ue8m0(normalized), attn.wq_b.weight).astype(x.dtype)
    return normalized, query


def attend_position(attn, x, low_rank, query, cache):
    """Update this position's original window, compressor and sparse attention state."""
    pos = cache.offset
    q = query.reshape(1, 1, attn.n_heads, attn.head_dim).transpose(0, 2, 1, 3)
    q = attn.rope(q, pos)
    window, mask = attn._window_part(x, pos, cache)
    out = None
    if attn.compress_ratio:
        pool, indices = attn._compress_part(x, low_rank, pos, cache)
        if pool.shape[1]:
            out = attn._sparse_attention(q, window, pool, indices, mask)
    if out is None:
        kv = window[:, None].astype(q.dtype)
        out = mx.fast.scaled_dot_product_attention(q, kv, kv, scale=attn.scale, mask=mask,
                                                   sinks=attn.attn_sink.astype(q.dtype))
    out = attn.rope(out, pos, inverse=True)
    out = out.reshape(1, attn.o_groups, -1, 1, attn.head_dim).transpose(0, 1, 3, 2, 4).flatten(-2)
    return attn.wo_a(out).transpose(0, 2, 1, 3).flatten(-2)


def finish_attention(attn, positions):
    out = mx.concatenate(positions, axis=1)
    projected = head_logits(fake_quant_fp8_ue8m0(out), attn.wo_b.weight).astype(out.dtype)
    return mx.split(projected, len(positions), axis=1)
