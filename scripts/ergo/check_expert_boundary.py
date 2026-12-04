"""Check the serving Metal dispatch against separate operations with every eligible layer's trained weights."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from hexa.ernie.st import Checkpoint
from fused import residual_boundary, shared_residual_boundary
from target import residual_scales, rms


def check_layer(checkpoint, layer, row_counts):
    def weight(name):
        return mx.array(checkpoint.get(f"layers.{layer}.{name}"))

    shared = weight("feed_forward.shared_expert_output_norm.scale")
    post = weight("post_ffn_norm.weight")
    gate, skip = residual_scales(weight("post_ffn_residual.scale"))
    pre = mx.array(checkpoint.get(f"layers.{layer + 1}.attention_norm.weight"))
    for rows in row_counts:
        packed = mx.random.normal((rows, 16384)) * 0.125
        residual = mx.random.normal((rows, 8192)) * 0.52
        routed, shared_input = mx.split(packed, 2, axis=-1)
        branch = routed.astype(mx.bfloat16) + rms(shared_input.astype(mx.bfloat16), shared)
        expected = residual_boundary(branch, residual, post, gate, skip, pre)
        actual = shared_residual_boundary(packed, residual, shared, post, gate, skip, pre)
        if any(not mx.array_equal(x.view(mx.uint8), y.view(mx.uint8)).item() for x,y in zip(expected, actual)):
            raise RuntimeError(f"Output bytes differ at layer {layer}, rows {rows}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Ergo")
    args = parser.parse_args()
    checkpoint = Checkpoint(str(args.model))
    mx.random.seed(991)
    row_counts = (1, 3, 7, 8, 15, 16, 28, 32)
    for layer in range(1, 63):
        check_layer(checkpoint, layer, row_counts)
        print(json.dumps({"layer": layer, "exact": True, "shapes": len(row_counts)}), flush=True)


if __name__ == "__main__":
    main()
