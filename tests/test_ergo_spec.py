"""Exercise target verification and cache rollback without loading a production checkpoint."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ergo"))
from bench_inference import trial


class FakeWorker:
    def __init__(self, first, correct, pair):
        self.first, self.correct, self.pair = first, correct, pair

    def start(self, op, body=b"", **attrs):
        self.response = self.request(op, body, **attrs)

    def receive(self):
        return self.response

    def request(self, op, body=b"", **attrs):
        if op == "reset":
            self.history = []
        elif op == "trim":
            del self.history[-attrs["count"]:]
        elif op == "propose":
            # Tokens are 1, 2, ... . Insert a wrong suffix after the configured prefix.
            ids = [attrs["anchor"] + i + 1 if i < self.correct else 100 for i in range(attrs["length"])]
            return {"tokens": ids}, b""
        elif op == "forward":
            if self.first:
                self.pair[:] = attrs["tokens"]
            predictions = []
            for token in self.pair:
                self.history.append(token)
                # A leaked, rejected token poisons every following target prediction.
                predictions.append(100 if 100 in self.history else token + 1)
            if not self.first:
                return {"tokens": predictions if attrs["all_logits"] else predictions[-1:]}, b""
        return {}, b""


class ErgoVerificationTests(unittest.TestCase):
    def test_proposals_and_rollback(self):
        for correct in (0, 1, 2, 4):
            for cap, stops, expected_len in ((15, set(), 15), (20, {8}, 8), (2, set(), 2)):
                with self.subTest(correct=correct, cap=cap):
                    pair = []
                    workers = [FakeWorker(first, correct, pair) for first in (True, False)]
                    result = trial(workers, [0], "dspark", 4, cap, stops, False)
                    self.assertEqual(result["ids"], list(range(1, expected_len + 1)))
                    self.assertEqual(workers[0].history, workers[1].history)
                    self.assertNotIn(100, workers[0].history)
                    self.assertLessEqual(result["draft_accepted"], result["draft_proposed"])


if __name__ == "__main__":
    unittest.main()
