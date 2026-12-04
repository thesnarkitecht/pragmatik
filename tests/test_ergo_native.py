"""Call the compiled Rust stream driver through the same ABI as a serving worker."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ergo"))
from native_decode import backend


class NativeStreamTests(unittest.TestCase):
    def execute(self, prefix=3, limit=36, stops=(), prompt=(), threshold=None, invalid=False):
        history, emitted, margins = [], [], []
        def target(inputs, speculative):
            decisions = []
            for token in inputs:
                history.append(token)
                decisions.append(245 if 240 in history else token+1)
            if speculative:
                margins[:] = [0 if x % 7 == 0 else 1 for x in inputs]
            return decisions

        def draft(anchor, n):
            return [-1]*n if invalid else [anchor+i+1 if i<prefix else 240 for i in range(n)]
        def trim(n):
            del history[-n:]
        result = backend().decode_stream(1,limit,4,256,list(stops),list(prompt),bool(prompt),
                                         draft,target,trim,emitted.extend,margins,threshold)
        self.assertEqual(result["ids"], emitted)
        self.assertNotIn(240, history)
        return result

    def test_every_rejection_boundary_and_limit(self):
        for prefix in range(5):
            for limit in [1,2,11,27]:
                with self.subTest(prefix=prefix,limit=limit):
                    self.assertEqual(self.execute(prefix,limit)["ids"],list(range(1,limit+1)))

    def test_eos_scalar_fallback_and_low_margin_replay(self):
        self.assertEqual(self.execute(stops=[12])["ids"],list(range(1,13)))
        self.assertEqual(self.execute(stops=[1])["steps"],0)
        invalid = self.execute(invalid=True)
        self.assertEqual(invalid["ids"],list(range(1,37)))
        self.assertEqual(invalid["discarded_draft_blocks"],1)
        replay = self.execute(prefix=4,threshold=0)
        self.assertEqual(replay["ids"],list(range(1,37)))
        self.assertGreater(replay["rechecked"],0)

    def test_long_copy_and_target_correction(self):
        good=self.execute(prefix=4,prompt=range(60))
        self.assertEqual(good["ids"],list(range(1,37)))
        self.assertGreater(good["lookup_accepted"],15)
        bad=list(range(10))+[240]*30
        corrected=self.execute(prefix=4,prompt=bad)
        self.assertEqual(corrected["ids"],good["ids"])
        self.assertGreater(corrected["lookup_blocks"],0)

    def test_full_rollback_retains_local_window_after_long_prefix(self):
        import mlx.core as mx
        from target import attention_values, Stage
        from types import SimpleNamespace
        mx.random.seed(316)
        window = 32
        w = {"attention.wo.weight":mx.zeros((1,1024)), "attention.q_norm.weight":mx.ones((128,)),
             "attention.k_norm.weight":mx.ones((128,))}
        def block(n,previous,offset):
            x=mx.random.normal((n,1280))
            return attention_values(x,w,previous,offset,True,window,10000)
        _, prefix = block(96,None,0)
        _, speculative = block(64,prefix,96)
        state=SimpleNamespace(offset=160,cache=[speculative])
        Stage.trim(state,64)
        self.assertEqual(state.offset,96)
        for saved, restored in zip(prefix,state.cache[0]):
            self.assertTrue(mx.array_equal(saved[:,:,-window:],restored[:,:,-window:]).item())
        row=mx.random.normal((1,1280))
        expected,_=attention_values(row,w,prefix,96,True,window,10000)
        got,_=attention_values(row,w,state.cache[0],96,True,window,10000)
        self.assertTrue(mx.array_equal(got,expected).item())
