"""Check cache rollback, independent stops and token limits in a packed verification pass."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import mlx.core as mx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/ergo"))
from batched import run_batch


class Target:
    cfg = {"vocab_size":256}
    comm = SimpleNamespace(_last=None)

    def reset(self):
        pass

    def forward_packed(self,segments,taps):
        logits = []
        for stream,tokens in segments:
            previous = stream.cache[0]
            history = previous[0].reshape(-1).tolist() if previous else []
            assert len(history) == stream.offset
            for token in tokens:
                history.append(token)
                # One rejected token left in KV poisons this sequence's subsequent predictions.
                logits.append(199 if 180 in history else token+1)
            kv = mx.array(history).reshape(1,1,-1,1)
            stream.cache = [(kv,kv)]
            stream.offset += len(tokens)
        return mx.array(logits), {}

    def greedy_ids(self,h):
        return h


class Drafter:
    def propose_many(self, requests):
        result = []
        for _, anchor, width in requests:
            if anchor < 50:
                ids = [anchor+1]+[180]*(width-1)
            elif anchor < 100:
                ids = [-1]*width
            else:
                ids = [anchor+i+1 for i in range(width)]
            result.append(ids)
        return result


class PackedVerificationTests(unittest.TestCase):
    def test_sequences_finish_independently_after_rejection(self):
        events = [[] for _ in range(4)]
        def observe(index, kind, value):
            events[index].append((kind,value))
        run_batch(Target(),None,Drafter(),[([5],8,4),([60],6,4),([100],8,4),([120],1,4)],
                  {105},observe)
        for lane,expected in enumerate([list(range(6,14)),list(range(61,67)),list(range(101,106)),[121]]):
            emitted = [t for k,ts in events[lane] if k=="tokens" for t in ts]
            self.assertEqual(expected,emitted)
            done = [m for k,m in events[lane] if k=="done"]
            self.assertEqual(len(done),1)
            self.assertEqual(done[0]["ids"],expected)
            self.assertEqual(done[0]["batch_size"],4)
        self.assertGreater(events[0][-1][1]["draft_proposed"],events[0][-1][1]["draft_accepted"])
        self.assertEqual(events[1][-1][1]["discarded_draft_blocks"],1)


if __name__ == "__main__":
    unittest.main()
