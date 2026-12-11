"""Synchronized phase timings for an explicitly selected benchmark profile."""
from time import perf_counter

import mlx.core as mx


class TimedDraft:
    def __init__(self, draft, samples):
        self.draft = draft
        self.samples = samples

    def __getattr__(self, name):
        return getattr(self.draft, name)

    def draft_block_greedy(self, *args, **kwargs):
        start = perf_counter()
        propose = getattr(self.draft, "draft_block_greedy", self.draft.draft_block)
        ids = propose(*args, **kwargs)
        mx.eval(ids)
        self.samples.append(perf_counter() - start)
        return ids


class TimedVerifier:
    def __init__(self, target, samples):
        self.target = target
        self.samples = samples

    def __getattr__(self, name):
        return getattr(self.target, name)

    def __call__(self, *args, **kwargs):
        start = perf_counter()
        output = self.target(*args, **kwargs)
        mx.eval(output.logits, *output.hidden_states)
        self.samples.append(perf_counter() - start)
        return output
