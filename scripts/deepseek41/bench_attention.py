"""Compare grouped and per-token attention projections on the trained checkpoint."""
import argparse
import json
from pathlib import Path
import statistics
import time

import mlx.core as mx
from mlx_vlm.models.deepseek_v41.config import ModelConfig
from mlx_vlm.models.deepseek_v41.fakequant import fake_quant_fp8_ue8m0 as quant
from mlx_vlm.models.deepseek_v41.language import DeepseekV41Attention

from hexa.deepseek41.attention import prepare_queries, finish_attention
from hexa.deepseek41.model import dense_tensor
from hexa.ernie.st import Checkpoint


def measure(attn, layer, width):
    def grouped(x, y):
        low, query, kv = prepare_queries(attn, mx.split(x, width, axis=1))
        outputs = finish_attention(attn, mx.split(y, width, axis=2))
        return low, query, kv, mx.concatenate(outputs, axis=1)

    def scalar(x, y):
        low = attn.q_norm(attn.wq_a(quant(x)))
        kv = attn.kv_norm(attn.wkv(quant(x)))
        inner = attn.wo_a(y).transpose(0, 2, 1, 3).flatten(-2)
        return low, attn.wq_b(quant(low)), kv, attn.wo_b(quant(inner))

    def separate(x, y):
        per_token = [scalar(x[:, i:i+1], y[:, :, i:i+1]) for i in range(width)]
        return [mx.concatenate(vectors, axis=1) for vectors in zip(*per_token)]

    samples = [[], []]
    elements = 0
    for example in range(12):
        x = mx.random.normal((1, width, attn.wq_a.weight.shape[1])).astype(mx.bfloat16)
        y = mx.random.normal((1, attn.o_groups, width, attn.wo_a.weight.shape[-1])).astype(mx.bfloat16)
        mx.eval(x, y)
        for expected, actual in zip(separate(x, y), grouped(x, y)):
            if not mx.array_equal(expected.view(mx.uint16), actual.view(mx.uint16)).item():
                raise ValueError(f"Attention projection differed on layer {layer}, width {width}")
            elements += expected.size
        for trial in range(4):
            for index in ((0, 1) if (trial + example) % 2 == 0 else (1, 0)):
                start = time.perf_counter_ns()
                mx.eval(*(separate, grouped)[index](x, y))
                samples[index].append((time.perf_counter_ns() - start) / 1000)
    print(json.dumps(dict(layer=layer, rows=width, elements=elements, bit_match=True,
                          median_us=dict(separate=statistics.median(samples[0]), grouped=statistics.median(samples[1])))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mx.random.seed(1017)
    checkpoint = Checkpoint(args.checkpoint)
    cfg = ModelConfig.from_dict(json.loads((args.checkpoint / "config.json").read_bytes()))
    for layer in (0, 17, 39):
        attn = DeepseekV41Attention(cfg, layer)
        for field in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "q_norm", "kv_norm"):
            value = dense_tensor(checkpoint, f"layers.{layer}.attn.{field}.weight")
            if field == "wo_a":
                value = value.reshape(cfg.o_groups, cfg.o_lora_rank, -1)
            getattr(attn, field).weight = value
            mx.eval(value)
        for width in (2, 3, 4, 6):
            measure(attn, layer, width)


if __name__ == "__main__":
    main()
