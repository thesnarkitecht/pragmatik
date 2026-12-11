"""Check the grouped verifier against singleton calls with the checkpoint's trained weights."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.deepseek_v41.config import ModelConfig
from mlx_vlm.models.deepseek_v41.engram import Engram, EngramLayout
from mlx_vlm.models.deepseek_v41.language import DeepseekV41Block

from hexa.deepseek41.engram import grouped_engram
from hexa.deepseek41.model import MappedEngram, dense_tensor
from hexa.deepseek41.verify import block_mixes
from hexa.ernie.st import Checkpoint


def compare_table(table, config, rows):
    times = [[], []]
    elements = 0
    for trial in range(8):
        hidden = mx.random.normal((1, rows, table.hc_mult, table.dim)).astype(mx.bfloat16)
        columns = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        ids = mx.random.randint(0, min(config.engram_num_embeddings),
                                (1, rows, len(config.engram_layer_ids), columns))
        mask = mx.arange(rows)[None, :] % (trial + 2) == 1
        mx.eval(hidden, ids, mask)
        states, hashes, masks = (mx.split(x, rows, axis=1) for x in (hidden, ids, mask))

        def separate():
            index = table.layer_hash_index
            return mx.concatenate([table(h, key[:, :, index, :], ~m)
                                   for h, key, m in zip(states, hashes, masks)], axis=1)

        def grouped():
            return grouped_engram(table, states, hashes, masks)

        if not mx.array_equal(separate().view(mx.uint16), grouped().view(mx.uint16)).item():
            raise ValueError(f"Engram residual differs on layer {table.layer_id} with {rows} rows")
        elements += hidden.size
        for variant in ((0, 1) if trial % 2 else (1, 0)):
            start = perf_counter_ns()
            mx.eval((separate, grouped)[variant]())
            times[variant].append((perf_counter_ns() - start) / 1000)
    print(json.dumps(dict(layer=table.layer_id, rows=rows, compared=elements, bit_match=True,
                          median_us=dict(separate=median(times[0]), grouped=median(times[1])))), flush=True)


def compare_mixes(weights, config):
    layer = SimpleNamespace(hc_mult=config.hc_mult, hc_sinkhorn_iters=config.hc_sinkhorn_iters,
                            hc_eps=config.hc_eps, norm_eps=config.rms_norm_eps)
    for index in (0, 17, 39):
        for name in ("attn", "ffn"):
            params = [dense_tensor(weights, f"layers.{index}.hc_{name}_{key}")
                      for key in ("fn", "scale", "base")]
            mx.eval(*params)
            for rows in (2, 4, 6):
                compared = 0
                for _ in range(10):
                    x = mx.random.normal((1, rows, config.hc_mult, config.hidden_size)).astype(mx.bfloat16)
                    separate = [DeepseekV41Block.hc_mixes(layer, xi, *params) for xi in mx.split(x, rows, axis=1)]
                    for ref, val in zip(zip(*separate), block_mixes(layer, x, *params)):
                        if not mx.array_equal(mx.concatenate(ref, axis=1).view(mx.uint32), val.view(mx.uint32)).item():
                            raise ValueError(f"Mix coefficients differ at {index}.{name} with {rows} rows")
                        compared += val.size
                print(json.dumps(dict(layer=index, sublayer=name, rows=rows, compared=compared, bit_match=True)),
                      flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    mx.random.seed(1017)
    weights = Checkpoint(args.checkpoint)
    config = ModelConfig.from_dict(json.loads((args.checkpoint / "config.json").read_bytes()))
    compare_mixes(weights, config)
    layout = EngramLayout.from_config(config)
    for index in config.engram_layer_ids:
        prefix = f"layers.{index}.engram."
        table = Engram(config, index, layout)
        table.embed = MappedEngram(weights, prefix + "embed")
        table.wkv.weight = dense_tensor(weights, prefix + "wkv.weight")
        table.q_weight = dense_tensor(weights, prefix + "q_weight")
        table.k_weight = dense_tensor(weights, prefix + "k_weight")
        mx.eval(table.wkv.weight, table.q_weight, table.k_weight)
        for rows in (2, 3, 4, 6):
            compare_table(table, config, rows)


if __name__ == "__main__":
    main()
