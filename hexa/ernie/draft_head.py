"""Greedy selection for the sharded DSpark Markov head."""
from functools import lru_cache

import mlx.core as mx


_ORDER = """
inline uint score_order(float score) {
    // Match MLX argmax: the first NaN wins, signed zeros tie.
    uint bits = as_type<uint>(score);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    return (bits >> 31) ? ~bits : bits ^ 0x80000000u;
}
"""

_BLOCK = """
    constexpr uint THREADS = 128, ITEMS = 8;
    const uint tid = thread_position_in_threadgroup.x, block = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup, group = simdgroup_index_in_threadgroup;
    uint index = 0xffffffffu, high = 0;
    for (uint j = 0; j < ITEMS; ++j) {
        uint i = block * THREADS * ITEMS + tid + j * THREADS;
        if (i < N) {
            uint key = score_order(base[i] + float(correction[i]));
            if (key > high) {
                index = i;
                high = key;
            }
        }
    }
    threadgroup uint highs[4], indices[4];
    uint best = simd_max(high);
    uint first = simd_min(high == best ? index : 0xffffffffu);
    if (lane == 0) {
        highs[group] = best;
        indices[group] = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        index = indices[0];
        high = highs[0];
        for (uint j = 1; j < 4; ++j) {
            if (highs[j] > high || (highs[j] == high && indices[j] < index)) {
                high = highs[j];
                index = indices[j];
            }
        }
        out[block * 2] = base[index] + float(correction[index]);
        out[block * 2 + 1] = float(index + OFFSET);
    }
"""

_PICK = """
    const uint lane = thread_index_in_simdgroup;
    uint index = 0xffffffffu, high = 0;
    for (uint i = lane; i < N; i += 32) {
        uint key = score_order(pairs[i * 2]);
        if (key > high) {
            index = i;
            high = key;
        }
    }
    uint best = simd_max(high);
    uint first = simd_min(high == best ? index : 0xffffffffu);
    if (lane == 0) {
        if constexpr (TOKEN_ONLY) {
            out[0] = int(pairs[first * 2 + 1]);
        } else {
            out[0] = pairs[first * 2];
            out[1] = pairs[first * 2 + 1];
        }
    }
"""


@lru_cache(maxsize=1)
def _kernels():
    block = mx.fast.metal_kernel(name="ernie_draft_block_max", input_names=["base", "correction"],
                                 output_names=["out"], header=_ORDER, source=_BLOCK)
    pick = mx.fast.metal_kernel(name="ernie_draft_pick", input_names=["pairs"], output_names=["out"],
                                header=_ORDER, source=_PICK)
    return block, pick


def _pick(pairs, token_only):
    return _kernels()[1](inputs=[pairs], template=[("N", pairs.shape[0]), ("TOKEN_ONLY", token_only)],
                         grid=(32, 1, 1), threadgroup=(32, 1, 1),
                         output_shapes=[(1,) if token_only else (1, 2)],
                         output_dtypes=[mx.int32 if token_only else mx.float32])[0]


def local_candidate(base, correction, offset):
    """Return the winning FP32 score and global token ID for this rank."""
    n = base.shape[0]
    if (n and base.shape == correction.shape == (n,) and base.dtype == mx.float32 and correction.dtype == mx.bfloat16
            and mx.metal.is_available() and mx.default_device() == mx.gpu):
        blocks = (n + 1023) // 1024
        pairs = _kernels()[0](inputs=[base, correction], template=[("N", n), ("OFFSET", offset)],
                              grid=(blocks * 128, 1, 1), threadgroup=(128, 1, 1),
                              output_shapes=[(blocks, 2)], output_dtypes=[mx.float32])[0]
        return _pick(pairs, False)
    score = base + correction.astype(mx.float32)
    i = mx.argmax(score)
    return mx.stack([score[i], (i + offset).astype(mx.float32)]).reshape(1, 2)


def winning_token(pairs):
    """Select the first highest-scoring rank after the existing all-gather."""
    if (pairs.shape[0] and pairs.shape[1:] == (2,) and pairs.dtype == mx.float32
            and mx.metal.is_available() and mx.default_device() == mx.gpu):
        return _pick(pairs, True)
    return pairs[mx.argmax(pairs[:, 0]), 1].astype(mx.int32).reshape(1)
