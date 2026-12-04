"""Metal attention over the MLA indexer's selected keys.

Each SIMD group multiplies an 8-by-8 tile directly from the shared KV cache.
The second pass splits the selected keys into blocks, keeping enough work in
flight for single-token decode. Only scores and partial sums are materialized.
"""
from functools import lru_cache

import mlx.core as mx


_LANE_COORDINATES = """
    const uint lane = thread_index_in_simdgroup;
    const uint quad = lane / 4;
    const uint row = (quad & 4) + ((lane / 2) % 4);
    const uint col = (quad & 2) * 2 + (lane % 2) * 2;
    const uint tile = thread_position_in_grid.x / 32;
    const uint head = threadgroup_position_in_grid.y * 8;
    const uint query = threadgroup_position_in_grid.z;
"""

_SCORES = """
    const uint j = tile * 8;
    const uint key = indices[query * N + j + row];
    const device float* kv = keys + key * D;
    const device float* qr = q + (query * H + head + col) * D;
    simdgroup_float8x8 acc(0.f), a, b;
    for (uint k = 0; k < D; k += 8) {
        float2 v = *(const device float2*)(kv + k + col);
        a.thread_elements()[0] = v.x;
        a.thread_elements()[1] = v.y;
        b.thread_elements()[0] = qr[k + row];
        b.thread_elements()[1] = qr[D + k + row];
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    const uint offset = (query * H + head + col) * N + j + row;
    const float bias = mask[query * N + j + row];
    out[offset] = acc.thread_elements()[0] * scale + bias;
    out[offset + N] = acc.thread_elements()[1] * scale + bias;
"""

_VALUES = """
    const uint v = (tile % (V / 8)) * 8;
    const uint split = tile / (V / 8);
    const uint pieces = (N + BLOCK - 1) / BLOCK;
    const device float* pr = probs + (query * H + head + row) * N;
    simdgroup_float8x8 acc(0.f), a, b;
    for (uint k = split * BLOCK; k < min(uint(N), (split + 1) * BLOCK); k += 8) {
        float2 w = *(const device float2*)(pr + k + col);
        a.thread_elements()[0] = w.x;
        a.thread_elements()[1] = w.y;
        const uint key = indices[query * N + k + row];
        float2 val = *(const device float2*)(keys + key * D + v + col);
        b.thread_elements()[0] = val.x;
        b.thread_elements()[1] = val.y;
        simdgroup_multiply_accumulate(acc, a, b, acc);
    }
    const uint offset = ((query * H + head + row) * pieces + split) * V + v + col;
    out[offset] = acc.thread_elements()[0];
    out[offset + 1] = acc.thread_elements()[1];
"""


@lru_cache(maxsize=1)
def _kernels():
    def make(name, inputs, source):
        return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["out"],
                                    header="#include <metal_simdgroup_matrix>\n",
                                    source=_LANE_COORDINATES + source)
    return (make("ernie_selected_scores", ["q", "keys", "indices", "mask", "scale"], _SCORES),
            make("ernie_selected_values", ["probs", "keys", "indices"], _VALUES))


# Each threadgroup normalizes one head/query row. The learned sink contributes
# to the maximum and denominator; it has no value vector in the output.
_SINK_SOFTMAX = """
    constexpr uint THREADS = 128, ITEMS = (N + THREADS - 1) / THREADS;
    const uint t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    const float sink = sinks[row % H];
    scores += row * N;
    probs += row * N;
    float saved[ITEMS], high = sink;
    for (uint j = 0; j < ITEMS; ++j) {
        uint i = t + j * THREADS;
        saved[j] = i < N ? scores[i] : -INFINITY;
        high = max(high, saved[j]);
    }
    threadgroup float scratch[THREADS / 32];
    high = simd_max(high);
    if (lane == 0) scratch[sg] = high;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = scratch[0];
    for (uint j = 1; j < THREADS / 32; ++j) maximum = max(maximum, scratch[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint j = 0; j < ITEMS; ++j) {
        saved[j] = metal::exp(saved[j] - maximum);
        total += saved[j];
    }
    total = simd_sum(total);
    if (lane == 0) scratch[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denom = metal::exp(sink - maximum);
    for (uint j = 0; j < THREADS / 32; ++j) denom += scratch[j];
    for (uint j = 0; j < ITEMS; ++j) {
        uint i = t + j * THREADS;
        if (i < N) probs[i] = saved[j] / denom;
    }
"""


@lru_cache(maxsize=1)
def _sink_kernel():
    return mx.fast.metal_kernel(name="ernie_selected_sink_softmax", input_names=["scores", "sinks"],
                                output_names=["probs"], source=_SINK_SOFTMAX)


def _sink_probs(scores, sinks):
    rows, heads, n = scores.shape
    if n == 2176 and rows <= 8 and heads in (8, 16):
        return _sink_kernel()(inputs=[scores, sinks], template=[("N", n), ("H", heads)],
                              grid=(128 * rows * heads, 1, 1), threadgroup=(128, 1, 1),
                              output_shapes=[scores.shape], output_dtypes=[mx.float32])[0]
    sink = sinks[None, :, None]
    maximum = mx.maximum(mx.max(scores, axis=-1, keepdims=True), sink)
    exp = mx.exp(scores - maximum)
    return exp / (mx.sum(exp, axis=-1, keepdims=True) + mx.exp(sink - maximum))


def selected_attention(q, keys, indices, mask, sinks, scale, value_width):
    heads, rows, width = q.shape
    n = indices.shape[1]
    block = 128 if rows == 1 else 256
    pieces = (n + block - 1) // block
    scores_kernel, values_kernel = _kernels()
    layout = [("H", heads), ("D", width), ("N", n)]
    scores = scores_kernel(
        inputs=[q.transpose(1, 0, 2), keys, indices, mask, mx.array(scale, mx.float32)],
        template=layout, grid=(n // 8 * 32, heads // 8, rows), threadgroup=(128, 1, 1),
        output_shapes=[(rows, heads, n)], output_dtypes=[mx.float32])[0]
    probs = _sink_probs(scores, sinks)
    partial = values_kernel(
        inputs=[probs, keys, indices], template=layout + [("V", value_width), ("BLOCK", block)],
        grid=(pieces * value_width // 8 * 32, heads // 8, rows), threadgroup=(128, 1, 1),
        output_shapes=[(rows, heads, pieces, value_width)], output_dtypes=[mx.float32])[0]
    return partial.sum(axis=2).transpose(1, 0, 2)


_INDEX = """
    const uint nkeys = keys_shape[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint quad = lane / 4;
    const uint row = (quad & 4) + (lane / 2) % 4;
    const uint col = (quad & 2) * 2 + (lane % 2) * 2;
    const uint query = threadgroup_position_in_grid.y;
    const uint base = threadgroup_position_in_grid.x * 8;
    const device bfloat* qbase = q + query * H * D;
    // Clamp the last partial tile for loads. Only real columns are stored.
    auto key0 = keys + min((nkeys - 1), base + col) * D;
    auto key1 = keys + min((nkeys - 1), base + col + 1) * D;
    float2 sum(0.f);
    for (uint head = sg * 8; head < H; head += SG * 8) {
        simdgroup_float8x8 acc(0.f), a, b;
        const device bfloat* qp = qbase + (head + row) * D;
        for (uint d = 0; d < D; d += 8) {
            bfloat2 v = *(const device bfloat2*)(qp + d + col);
            a.thread_elements()[0] = v.x;
            a.thread_elements()[1] = v.y;
            b.thread_elements()[0] = bfloat(key0[d + row]);
            b.thread_elements()[1] = bfloat(key1[d + row]);
            simdgroup_multiply_accumulate(acc, a, b, acc);
        }
        // MLX rounds each BF16 dot before the FP32 ReLU and head reduction.
        float2 dots(float(bfloat(acc.thread_elements()[0])), float(bfloat(acc.thread_elements()[1])));
        sum += max(dots, float2(0.f)) * weights[query * H + head + row];
    }
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 16);
    threadgroup float partial[SG][8];
    if (row == 0) {
        partial[sg][col] = sum.x;
        partial[sg][col + 1] = sum.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8 && base + tid < nkeys) {
        float value = 0.f;
        for (uint i = 0; i < SG; ++i) value += partial[i][tid];
        out[query * nkeys + base + tid] = value;
    }
"""


@lru_cache(maxsize=1)
def _index_kernel():
    return mx.fast.metal_kernel(
        name="ernie_index_scores", input_names=["q", "keys", "weights"], output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n", source=_INDEX)


def index_scores(q, weights, keys):
    rows, heads, width = q.shape
    nkeys = keys.shape[0]
    groups = 2 if nkeys >= 65536 else 4
    # A one- or two-row index scan can round FP32 keys as it loads them,
    # avoiding a separate conversion of the whole cache. Larger batches reuse the BF16 copy.
    if not (rows in (1, 2) and 4096 <= nkeys <= 32768 and keys.dtype == mx.float32):
        keys = keys.astype(mx.bfloat16)
    return _index_kernel()(
        inputs=[q.astype(mx.bfloat16), keys, weights],
        template=[("H", heads), ("D", width), ("SG", groups)],
        grid=((nkeys + 7) // 8 * groups * 32, rows, 1), threadgroup=(groups * 32, 1, 1),
        output_shapes=[(rows, nkeys)], output_dtypes=[mx.float32])[0]
