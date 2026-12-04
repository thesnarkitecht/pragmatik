import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx

from hexa.ernie.prompt_lookup import PromptLookup
from hexa.ernie.serve import END_ID, Engine
from hexa.ernie.spec import Draft, GAMMA


class PromptLookupTests(unittest.TestCase):
    def test_latest_complete_aligned_match(self):
        key = list(range(100, 106))
        first = list(range(110, 117))
        second = list(range(120, 127))
        lookup = PromptLookup(key + first + key + second + key + [99], GAMMA)
        self.assertEqual(lookup.propose([500] + key), tuple(second))
        self.assertIsNone(lookup.propose(key[:5]))
        self.assertIsNone(lookup.propose([300] * 6))
        self.assertIsNone(PromptLookup([1] * 25, GAMMA).propose([256] * 6))

    def test_verifier_corrects_wrong_copy_and_resumes_draft(self):
        # The prompt agrees with the desired output initially. The second
        # copied block disagrees at its second token and must be discarded.
        prompt = list(range(100, 130))
        target = list(range(100, 118)) + list(range(200, 216)) + [END_ID]
        for limit in (1, 11, 19, 50):
            with self.subTest(limit=limit):
                self.check_generation(prompt, target, limit)

    def check_generation(self, prompt, target, limit):
        engine = Engine.__new__(Engine)
        cache = SimpleNamespace(pos=len(prompt), draft=[])
        class DraftStub:
            propose_block = Draft.propose_block

            def propose(self, anchor, pos):
                self.positions.append(pos - len(prompt))
                start = pos - len(prompt) + 1
                return mx.array((target[start:start + GAMMA] + [999] * GAMMA)[:GAMMA])

            def append_ctx(self, current, caps, pos):
                self.assert_pos.append((pos, caps.tolist()))
                current.draft = [current.pos]

        engine.dr = DraftStub()
        engine.dr.positions = []
        engine.dr.assert_pos = []
        engine.m = None
        engine.comm = SimpleNamespace(rank=0)
        engine.bcast = lambda flag: flag
        engine.prefill = lambda p: (cache, mx.array([target[0]]), 0)
        snapshots = []
        engine._snapshot = lambda c, tokens, anchor: snapshots.append((list(tokens), anchor.item()))
        def verify(model, inputs, current, capture):
            start = current.pos - len(prompt) + 1
            guesses = (target[start:start + GAMMA + 1] + [999] * (GAMMA + 1))[:GAMMA + 1]
            return mx.array(guesses), inputs
        def commit(model, current, n):
            current.pos += n
        emitted = []
        with patch("hexa.ernie.serve.step", verify), patch("hexa.ernie.serve.commit", commit):
            got = engine._generate(prompt, limit, lambda batch, reused: emitted.extend(batch), lambda: False)
        self.assertEqual(got, target[:limit])
        self.assertEqual(got, emitted)
        self.assertEqual(cache.pos, len(prompt) + len(got) - 1)
        self.assertEqual([t for _, batch in engine.dr.assert_pos for t in batch], got[:-1])
        if len(got) > 1:
            self.assertEqual(snapshots, [(prompt + got[:-1], got[-1])])
        if limit == 50:
            self.assertNotIn(8, engine.dr.positions)
            self.assertNotIn(16, engine.dr.positions)
            self.assertIn(18, engine.dr.positions)
