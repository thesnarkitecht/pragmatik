"""Row-parallel routed experts with intact MXFP4 dot products."""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.deepseek_v41.fakequant import fake_quant_fp8_ue8m0


class RowMoE(nn.Module):
    def __init__(self, base, comm, first, width, part_width):
        super().__init__()
        self.gate = base.gate
        self.shared_experts = base.shared_experts
        self.switch_mlp = base.switch_mlp
        self.comm = comm
        self.first = first
        self.width = width
        self.part_width = part_width

    def __call__(self, x, image_mask=None):
        indices, weights = self.gate(x, image_mask)
        y = self.routed_rows(fake_quant_fp8_ue8m0(x), indices, weights)
        return self.finish_rows(y, self.shared_experts(x), x.dtype)

    def routed_rows(self, x, indices, weights):
        shape = indices.shape
        inputs = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        if do_sort:
            order = mx.argsort(indices.flatten())
            inputs = inputs.flatten(0, -3)[order // shape[-1]]
            indices = indices.flatten()[order]
            weights = weights.flatten()[order]
        mlp = self.switch_mlp
        up = mlp.up_proj(inputs, indices, sorted_indices=do_sort)
        gate = mlp.gate_proj(inputs, indices, sorted_indices=do_sort)
        activated = mlp.activation(up, gate, weights[..., None, None])
        inputs = self.comm.gather_width(activated)
        y = mlp.down_proj(inputs, indices, sorted_indices=do_sort)
        if do_sort:
            y = mx.unflatten(y[mx.argsort(order)], 0, shape)
        return y.squeeze(-2)

    def finish_rows(self, y, shared, dtype):
        y = y.astype(mx.float32).sum(-2)
        shared = shared[..., self.first:self.first + y.shape[-1]]
        result = (y + shared.astype(mx.float32)).astype(dtype)
        # Six equal-width collective messages include a small tail on the last rank.
        padding = self.part_width - result.shape[-1]
        if padding:
            result = mx.pad(result, [(0, 0)] * (result.ndim - 1) + [(0, padding)])
        return self.comm.gather_width(result)[..., :self.width]
