"""Time seven dependent Markov-head steps on one GPU with trained draft weights."""
import argparse
import json
from pathlib import Path
import random

import mlx.core as mx

from hexa.ernie.draft_head import local_candidate, winning_token
from hexa.plan import split_units
from scripts.ernie.bench_router import samples


def reference(base, correction, offset):
    score = base + correction.astype(mx.float32)
    i = mx.argmax(score)
    return mx.stack([score[i], (i + offset).astype(mx.float32)]).reshape(1, 2)


def reference_winner(pairs):
    return pairs[mx.argmax(pairs[:, 0]), 1].astype(mx.int32).reshape(1)


def measure(embedding, projection, rank, size, offset, seed, trials):
    mx.random.seed(seed)
    vocab = projection.shape[0]
    inputs = [mx.random.normal((7, vocab)) for _ in range(4)]
    scores = mx.random.uniform(3., 5., (7, size - 1))
    ids = mx.random.randint(0, embedding.shape[0], scores.shape).astype(mx.float32)
    peers = mx.stack([scores, ids], axis=-1)
    mx.eval(inputs, peers, embedding, projection)

    def chain(base, candidate, winner):
        token = mx.array([33], mx.int32)
        tokens = []
        for j in range(7):
            correction = (embedding[token] @ projection.T)[0]
            pair = candidate(base[j], correction, offset)
            # Other ranks supply fixed pairs so the local benchmark includes the
            # data dependency on the previous winner and excludes communication.
            pairs = mx.concatenate([peers[j, :rank], pair, peers[j, rank:]])
            token = winner(pairs)
            tokens.append(token)
        return mx.concatenate(tokens)

    methods = {"mlx": lambda x: chain(x, reference, reference_winner),
               "fused": lambda x: chain(x, local_candidate, winning_token)}
    for x in inputs:
        if not mx.array_equal(methods["mlx"](x), methods["fused"](x)).item():
            raise ValueError("Draft token sequences differ")
    return {"seed": seed, "vocab_slice": vocab, "trials": trials,
            **samples(methods, inputs, random.Random(seed), trials)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("draft", type=Path)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[122, 531])
    ap.add_argument("--trials", type=int, default=31)
    args = ap.parse_args()
    mx.set_cache_limit(96 * 1024**2)
    weights = mx.load(str(args.draft.expanduser()))
    offset, _ = split_units(weights["mk_w1T"].shape[0], args.size)[args.rank]
    for seed in args.seeds:
        print(json.dumps(measure(weights["mk_w1T"], weights["mk_w2"], args.rank, args.size,
                                 offset, seed, args.trials)), flush=True)
