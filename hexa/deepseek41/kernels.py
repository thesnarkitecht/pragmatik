"""Metal operations for the native DeepSeek V4.1 text backend."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn


@lru_cache(maxsize=1)
def _weighted_swiglu_kernel():
    return mx.fast.metal_kernel(
        name="pragmatik_v41_weighted_swiglu_fp8", input_names=["up", "gate", "route", "width", "cap"],
        output_names=["out"], ensure_row_contiguous=True, source="""
            uint i = thread_position_in_grid.x;
            float g = metal::min(float(gate[i]), cap);
            float u = metal::clamp(float(up[i]), -cap, cap);
            float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            float sigmoid = g < 0.0f ? tail : 1.0f - tail;
            // The target rounds the weighted activation to BF16 before selecting the FP8 scale.
            float x = float(T(((g * sigmoid) * u) * route[i / width]));
            float peak = metal::max(metal::simd_max(metal::abs(x)), 1e-4f);
            uint bits = as_type<uint>(peak * (1.0f / 448.0f));
            float scale = as_type<float>(((bits >> 23) + ((bits & 0x7fffffu) != 0)) << 23);
            float v = metal::clamp(x / scale, -448.0f, 448.0f);
            int exponent = int(as_type<uint>(metal::abs(v)) >> 23);
            float step = as_type<float>(uint(metal::max(exponent - 3, 118)) << 23);
            out[i] = T((metal::rint(v / step) * step) * scale);
        """)


class WeightedSwiGLU(nn.Module):
    """Fuse the trained SwiGLU clamp, routing weight, and block-32 E4M3 round trip."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def __call__(self, up, gate, weights):
        width = up.shape[-1]
        if (width % 32 or up.shape != gate.shape or up.size != width * weights.size
                or up.dtype != mx.bfloat16 or weights.dtype != mx.float32 or self.limit <= 0):
            raise ValueError("Expected BF16 expert rows with one FP32 routing weight per row")
        return _weighted_swiglu_kernel()(
            inputs=[up, gate, weights, width, float(self.limit)], template=[("T", up.dtype)],
            grid=(up.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[up.shape],
            output_dtypes=[up.dtype])[0]


@lru_cache(maxsize=1)
def _head_kernel():
    return mx.fast.metal_kernel(
        name="pragmatik_v41_bf16_head", input_names=["x", "weight"], output_names=["logits"],
        ensure_row_contiguous=True, source="""
            const uint lane = thread_index_in_simdgroup;
            const uint row = 4u * (threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup);
            const uint g = threadgroup_position_in_grid.y;
            float acc[STATES][4] = {};
            // Four values per lane in the same order as the FP32 vocabulary projection.
            for (uint col = lane * 4u; col < WIDTH; col += 128u) {
                float4 v[STATES];
                for (uint s = 0; s < STATES; s++)
                    v[s] = *((device const float4 *)(x + (g * STATES + s) * WIDTH + col));
                for (uint r = 0; r < 4; r++) {
                    bfloat4 raw = *((device const bfloat4 *)(weight + (g * VOCAB + row + r) * WIDTH + col));
                    float4 w = float4(raw);
                    for (uint s = 0; s < STATES; s++)
                        for (uint j = 0; j < 4; j++) acc[s][r] += w[j] * v[s][j];
                }
            }
            for (uint s = 0; s < STATES; s++)
                for (uint r = 0; r < 4; r++) {
                    for (ushort stride = 16; stride > 0; stride >>= 1)
                        acc[s][r] += simd_shuffle_down(acc[s][r], stride);
                    if (lane == 0) logits[(g * STATES + s) * VOCAB + row + r] = acc[s][r];
                }
        """)


def head_logits(x, weight):
    """Project up to six states with each single-token FP32 reduction order."""
    n, width = weight.shape
    states = x.size // width
    if weight.dtype != mx.bfloat16 or x.shape[-1] != width or not 1 <= states <= 6 or width % 128 or n % 32:
        raise ValueError("Expected one to six hidden states and an aligned BF16 vocabulary matrix")
    return _head_kernel()(inputs=[x.astype(mx.float32), weight],
                          template=[("WIDTH", width), ("STATES", states), ("VOCAB", n)],
                          grid=(n // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(*x.shape[:-1], n)], output_dtypes=[mx.float32])[0]


def group_logits(x, weight):
    """Share each output group's weights across positions, with singleton reductions."""
    groups, n, width = weight.shape
    states = x.shape[2]
    if (weight.dtype != mx.bfloat16 or x.shape != (1, groups, states, width)
            or not 1 <= states <= 6 or width % 128 or n % 32):
        raise ValueError("Expected aligned BF16 groups with one to six states")
    return _head_kernel()(inputs=[x.astype(mx.float32), weight],
                          template=[("WIDTH", width), ("STATES", states), ("VOCAB", n)],
                          grid=(n // 32 * 256, groups, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(1, groups, states, n)], output_dtypes=[mx.float32])[0].astype(x.dtype)


class NativeHead(nn.Module):
    """Use the mixed-storage GEMV for decode and the reference matrix product for blocks."""

    def __init__(self, reference):
        super().__init__()
        self.reference = reference
        self.packed = reference.weight.astype(mx.bfloat16)
        mx.eval(self.packed)

    def __call__(self, x):
        if x.size == self.packed.shape[1]:
            return head_logits(x, self.packed)
        return self.reference(x)


class DecodeMoE(nn.Module):
    """Cache the pure routed/shared expert graph for a single-token target step."""

    def __init__(self, expert_block):
        super().__init__()
        self.expert_block = expert_block
        self.decode = mx.compile(expert_block.__call__)

    def __call__(self, x, image_mask=None):
        if x.shape[:2] == (1, 1) and image_mask is not None:
            return self.decode(x, image_mask)
        return self.expert_block(x, image_mask)
