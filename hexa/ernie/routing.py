"""Expert selection for the ERNIE mixture-of-experts layers."""
from functools import lru_cache

import mlx.core as mx


_HEADER = """
inline float router_sigmoid(float x) {
    // Match the FP32 sigmoid used by the MLX Metal backend.
    float y = 1.f / (1.f + metal::precise::exp(metal::abs(x)));
    return x < 0.f ? y : 1.f - y;
}

inline uint score_order(float x) {
    // Larger keys win. Signed zeros tie, NaNs sort last, and zero marks a used slot.
    uint bits = as_type<uint>(x);
    if ((bits & 0x7fffffffu) == 0) bits = 0;
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 1u;
    return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
}
"""

_SOURCE = """
    const uint lane = thread_index_in_simdgroup;
    const uint row = threadgroup_position_in_grid.x;
    logits += row * 1024;
    uint order[16];
    float prob[16];
    for (uint j = 0; j < 16; ++j) {
        uint id = lane + j * 32;
        prob[j] = router_sigmoid(logits[id]) + router_sigmoid(logits[id + 512]);
        order[j] = score_order(prob[j] + bias[id]);
    }

    float total = 0.f, weight = 0.f;
    uint expert = 0;
    for (uint k = 0; k < 10; ++k) {
        uint high = 0, slot = 0;
        for (uint j = 0; j < 16; ++j) {
            if (order[j] > high) {
                high = order[j];
                slot = j;
            }
        }
        uint id = lane + 32 * slot;
        uint best = simd_max(high);
        uint selected = simd_min(high == best ? id : 512u);
        float value = simd_shuffle(prob[slot], selected % 32);
        // MLX sums the ten unbiased probabilities in selection order.
        total += value;
        if (lane == k) {
            weight = value;
            expert = selected;
        }
        if (id == selected) order[slot] = 0;
    }
    if (lane < 10) {
        ids[row * 10 + lane] = expert;
        bool nan_total = (as_type<uint>(total) & 0x7fffffffu) > 0x7f800000u;
        weights[row * 10 + lane] = nan_total ? total : weight * scale[expert] / max(total, 1e-20f);
    }
"""


@lru_cache(maxsize=1)
def _router_kernel():
    return mx.fast.metal_kernel(name="ernie_moe_router_512", input_names=["logits", "bias", "scale"],
                                output_names=["ids", "weights"], header=_HEADER, source=_SOURCE)


def _mlx_routes(logits, bias, scale, top_k):
    experts = logits.shape[-1] // 2
    probs = mx.sigmoid(logits[:, :experts]) + mx.sigmoid(logits[:, experts:])
    ids = mx.argpartition(-(probs + bias), kth=top_k - 1, axis=-1)[:, :top_k]
    w = mx.take_along_axis(probs, ids, -1)
    return ids, w * scale[ids] / mx.maximum(mx.sum(w, -1, keepdims=True), 1e-20)


def expert_routes(logits, bias, scale, top_k):
    """Return the selected expert IDs and their normalized, scaled weights per row."""
    rows, width = logits.shape
    if (0 < rows <= 8 and width == 1024 and top_k == 10 and bias.shape == scale.shape == (512,)
            and logits.dtype == bias.dtype == scale.dtype == mx.float32
            and mx.metal.is_available() and mx.default_device() == mx.gpu):
        shape = (rows, top_k)
        return _router_kernel()(inputs=[logits, bias, scale], grid=(rows * 32, 1, 1),
                                threadgroup=(32, 1, 1), output_shapes=[shape, shape],
                                output_dtypes=[mx.uint32, mx.float32])
    return _mlx_routes(logits, bias, scale, top_k)


@lru_cache(maxsize=1)
def _combine_kernel():
    return mx.fast.metal_kernel(
        name="ernie_combine_experts", input_names=["experts", "weights", "shared"],
        output_names=["out"], source="""
        #pragma clang fp reassociate(off) contract(off)
        constexpr uint D = 2048 / 4, S = 4096 / 4, E = 10;
        const uint col = thread_position_in_grid.x, row = thread_position_in_grid.y;
        device float4* dst = (device float4*)out + row * (D + S);
        if (col < D) {
            const device float4* x = (const device float4*)experts + row * E * D + col;
            const device float* w = weights + row * E;
            // MLX's ten-row column reduction first sums eight strided partitions.
            float4 sum = x[0] * w[0] + x[8 * D] * w[8];
            sum += x[D] * w[1] + x[9 * D] * w[9];
            for (uint j = 2; j < 8; ++j) sum += x[j * D] * w[j];
            dst[col] = sum;
        } else {
            dst[col] = ((const device float4*)shared)[row * S + col - D];
        }
        """)


def combine_experts(experts, weights, shared):
    """Pack the weighted expert sum and shared output into the rank's all-reduce input."""
    rows, count, width = experts.shape
    if (0 < rows <= 8 and (count, width) == (10, 2048) and shared.shape == (rows, 4096)
            and weights.shape == (rows, count) and experts.dtype == weights.dtype == shared.dtype == mx.float32
            and mx.metal.is_available() and mx.default_device() == mx.gpu):
        total = width + shared.shape[1]
        return _combine_kernel()(inputs=[experts, weights, shared], grid=(total // 4, rows, 1),
                                 threadgroup=(128, 1, 1), output_shapes=[(rows, total)],
                                 output_dtypes=[mx.float32])[0]
    return mx.concatenate([mx.sum(experts * weights[:, :, None], axis=1), shared], axis=-1)
