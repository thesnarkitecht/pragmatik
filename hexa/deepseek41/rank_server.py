"""Keep distributed ranks on the same request while rank zero handles HTTP."""
from collections import deque

import mlx.core as mx

from .generate import BENCHMARK_PROFILES


class RankDecoder:
    def __init__(self, decoder, comm):
        self.decoder = decoder
        self.comm = comm

    def __getattr__(self, name):
        return getattr(self.decoder, name)

    def exchange(self, size, leader_values=None):
        values = mx.zeros((size,), dtype=mx.int32) if leader_values is None else mx.array(leader_values, dtype=mx.int32)
        return self.comm.all_sum(values).tolist()

    def tokens(self, ids, max_tokens, *, cache_key=None):
        # Only rank zero supplies nonzero values. Tokenization happens exactly once.
        key = list(cache_key.encode("utf-8")) if cache_key else []
        self.exchange(4, [len(ids), max_tokens, BENCHMARK_PROFILES.index(self.decoder.profile), len(key)])
        self.exchange(len(ids) + len(key), [*ids, *key])
        stream = self.decoder.tokens(ids, max_tokens, cache_key=cache_key)
        try:
            for token in stream:
                yield token
        finally:
            # A client can disconnect mid-stream. Every peer must finish the same
            # collectives before the next request can start.
            deque(stream, maxlen=0)

    def work(self):
        while True:
            length, count, mode, key_size = self.exchange(4)
            if length == 0:
                return
            payload = self.exchange(length + key_size)
            key = bytes(payload[length:]).decode("utf-8") if key_size else None
            self.decoder.set_profile(BENCHMARK_PROFILES[mode])
            deque(self.decoder.tokens(payload[:length], count, cache_key=key), maxlen=0)
