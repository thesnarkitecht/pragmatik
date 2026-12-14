from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace


class SnapshotTests(unittest.TestCase):
    def test_folder_name_cannot_select_a_release(self):
        from hexa.deepseek41.snapshot import identify

        with TemporaryDirectory(suffix="-1214") as tmp:
            root = Path(tmp)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text("{}")
            with self.assertRaises(ValueError):
                identify(root)


class WorkerGuardTests(unittest.TestCase):
    def test_duplicate_worker_and_teardown_of_another_launch(self):
        script = Path(__file__).resolve().parents[1] / "scripts/deepseek41/worker_guard.py"
        guard = runpy.run_path(str(script))
        with TemporaryDirectory() as home, patch.object(Path, "home", return_value=Path(home)):
            with guard["claim"](8217, "first"):
                with self.assertRaises(RuntimeError):
                    guard["claim"](8217, "second")
                with patch("os.kill") as terminate:
                    guard["stop"](8217, "second")
                    terminate.assert_not_called()
            with guard["claim"](8217, "second"):
                with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="python -m other")), patch("os.kill") as terminate:
                    guard["stop"](8217, "second")
                    terminate.assert_not_called()

try:
    import mlx.core as mx
    from mlx_vlm.models.deepseek_v41.language import DeepseekV41SwiGLU
except ImportError:
    mx = None


@unittest.skipUnless(mx is not None and mx.metal.is_available(), "requires the DeepSeek Metal extra")
class DeepSeekKernelsTest(unittest.TestCase):
    def test_expert_activation_matches_each_output_bit(self):
        from hexa.deepseek41.kernels import WeightedSwiGLU
        mx.random.seed(1017)
        ref = DeepseekV41SwiGLU(10.0)
        fused = WeightedSwiGLU(10.0)
        for rows in (6, 72, 256):
            up = (mx.random.normal((rows, 1, 2304)) * 4).astype(mx.bfloat16)
            gate = (mx.random.normal(up.shape) * 7).astype(mx.bfloat16)
            weights = mx.linspace(0, 1, rows).reshape(rows, 1, 1)
            self.assertTrue(mx.array_equal(ref(up, gate, weights).view(mx.uint16),
                                          fused(up, gate, weights).view(mx.uint16)).item())

    def test_decode_vocabulary_projection_matches_fp32(self):
        from hexa.deepseek41.kernels import head_logits
        mx.random.seed(1017)
        weights = mx.random.normal((4096, 5120)).astype(mx.bfloat16)
        x = mx.random.normal((1, 1, 5120)).astype(mx.bfloat16)
        expected = x.astype(mx.float32) @ weights.astype(mx.float32).T
        self.assertTrue(mx.array_equal(head_logits(x, weights).view(mx.uint32),
                                      expected.view(mx.uint32)).item())
        for rows in (2, 3, 4, 6):
            x = mx.random.normal((1, rows, 5120)).astype(mx.bfloat16)
            target = mx.concatenate([head_logits(x[:, i:i+1], weights) for i in range(rows)], axis=1)
            self.assertTrue(mx.array_equal(head_logits(x, weights).view(mx.uint32),
                                          target.view(mx.uint32)).item())

    def test_split_vocabulary_matches_full_greedy_and_ties(self):
        from hexa.deepseek41.kernels import head_logits
        from hexa.deepseek41.verify import local_winners, merge_winners
        mx.random.seed(1214)
        for vocab, ranks in ((129280, 4), (320, 6)):
            weight = mx.random.normal((vocab, 128)).astype(mx.bfloat16)
            for count in (1, 3, 4, 6):
                hidden = mx.random.normal((1, count, 128)).astype(mx.bfloat16)
                expected = mx.argmax(head_logits(hidden, weight), axis=-1)
                local = [local_winners(hidden, weight, i, ranks) for i in range(ranks)]
                self.assertTrue(mx.array_equal(expected, merge_winners(mx.concatenate(local, axis=-1))).item())
        tied = mx.array([[[1., 0., 5., 32320., 5., 65210., 5., 129279.]]])
        self.assertEqual(merge_winners(tied).item(), 32320)
        zero = mx.zeros((128, 128), dtype=mx.bfloat16)
        same = [local_winners(hidden, zero, i, 4) for i in range(4)]
        self.assertTrue(mx.all(merge_winners(mx.concatenate(same, axis=-1)) == 0).item())

    def test_row_sharding_tolerates_an_isolated_empty_round(self):
        from hexa.deepseek41.generate import stop_drafting

        self.assertFalse(stop_drafting([2, 0], 3, row_parallel=True))
        self.assertFalse(stop_drafting([2, 0, 3], 3, row_parallel=True))
        self.assertTrue(stop_drafting([3, 0, 1, 0], 3, row_parallel=True))
        self.assertTrue(stop_drafting([2, 0], 3, row_parallel=False))
        self.assertTrue(stop_drafting([1, 1], 3, row_parallel=False))

    def test_grouped_output_projection_keeps_heads_and_positions_separate(self):
        from hexa.deepseek41.kernels import group_logits
        mx.random.seed(1214)
        w = mx.random.normal((3, 64, 4096)).astype(mx.bfloat16)
        for count in (1, 2, 3, 4, 6):
            x = mx.random.normal((1, 3, count, 4096)).astype(mx.bfloat16)
            separate = [v @ w.swapaxes(-1, -2) for v in mx.split(x, count, axis=2)]
            expected = mx.concatenate(separate, axis=2)
            self.assertTrue(mx.array_equal(expected.view(mx.uint16), group_logits(x, w).view(mx.uint16)).item())
        with self.assertRaises(ValueError):
            group_logits(x[:, :2], w)

    def test_window_matches_reference_through_two_wraps_and_rollback(self):
        from mlx_vlm.models.deepseek_v41.language import DeepseekV41Attention
        from mlx_vlm.models.deepseek_v41.fakequant import fake_quant_fp8_ue8m0
        from hexa.deepseek41.attention import append_window
        attn = SimpleNamespace(window_size=4, head_dim=512, layer_idx=0, wkv=lambda x: x,
                               kv_norm=lambda x: x, rope=lambda x, pos: x)
        ref, test = [SimpleNamespace(window=[None]) for _ in range(2)]
        mx.random.seed(1214)
        for step, pos in enumerate([*range(11), 7, 8]):
            if step == 11:
                ref.window[0], test.window[0] = saved
            x = mx.random.normal((1, 1, 512)).astype(mx.bfloat16)
            expected = DeepseekV41Attention._window_part(attn, x, pos, ref)
            actual = append_window(attn, fake_quant_fp8_ue8m0(x), pos, test)
            for a, b in zip((*expected, ref.window[0]), (*actual, test.window[0])):
                self.assertTrue(mx.array_equal(a, b).item())
            if pos == 6:
                saved = mx.array(ref.window[0]), mx.array(test.window[0])

    def test_grouped_mix_coefficients_match_singletons(self):
        from mlx_vlm.models.deepseek_v41.language import DeepseekV41Block
        from hexa.deepseek41.verify import block_mixes

        mx.random.seed(1017)
        layer = SimpleNamespace(hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, norm_eps=1e-6)
        params = (mx.random.normal((24, 4 * 5120)), mx.random.normal((3,)), mx.random.normal((24,)))
        for rows in (2, 4, 6):
            hidden = mx.random.normal((1, rows, 4, 5120)).astype(mx.bfloat16)
            separate = [DeepseekV41Block.hc_mixes(layer, x, *params) for x in mx.split(hidden, rows, axis=1)]
            for expected, actual in zip(zip(*separate), block_mixes(layer, hidden, *params)):
                self.assertTrue(mx.array_equal(mx.concatenate(expected, axis=1).view(mx.uint32),
                                               actual.view(mx.uint32)).item())

    def test_expert_ranks_restore_router_order_including_repeated_choices(self):
        from hexa.deepseek41.model import ShardedExperts
        import mlx.nn as nn

        table = mx.arange(8 * 4).reshape(8, 4).astype(mx.bfloat16)
        ids = mx.array([[[4, 2, 7, 1, 4, 0], [1, 1, 3, 0, 2, 2]]])
        weights = mx.array([[[1, 2, 3, 1, 0, 2], [1, 0, 2, 3, 4, 1]]])

        class Local(nn.Module):
            def __init__(self, values):
                super().__init__()
                self.weight = values

            def __call__(self, x, idx, route):
                return self.weight[idx] * route[..., None]

        comm = SimpleNamespace(all_sum=lambda slots: slots)
        left = ShardedExperts(Local(table[:4]), range(4), comm)
        right = ShardedExperts(Local(table[4:]), range(4, 8), comm)
        slots = left(None, ids, weights) + right(None, ids, weights)
        self.assertTrue(mx.array_equal(slots, table[ids] * weights[..., None]).item())

    def test_intermediate_prefill_only_skips_the_vocabulary_projection(self):
        from hexa.deepseek41.generate import TextDecoder
        import mlx.nn as nn

        class Target:
            def __call__(self, x, cache, capture_layer_ids):
                cache.append(x.tolist())
                return self.head(x)

        decoder = TextDecoder.__new__(TextDecoder)
        decoder.model = Target()
        decoder.hidden_only = nn.Identity()
        decoder.reference_head = lambda x: x + 2
        native = lambda x: x + 2
        x = mx.array([1, 2])
        decoder.model.head = native
        cache = []
        self.assertEqual(decoder.prefill_chunk(x, cache, None, True).tolist(), [1, 2])
        self.assertIs(decoder.model.head, native)
        self.assertEqual(decoder.prefill_chunk(x, cache, None, False).tolist(), [3, 4])
        self.assertEqual(cache, [[1, 2], [1, 2]])
        decoder.model.head = decoder.reference_head
        self.assertEqual(decoder.prefill_chunk(x, cache, None, True).tolist(), [3, 4])

    def test_opt_in_cache_reuses_only_an_exact_complete_chunk(self):
        from hexa.deepseek41.generate import TextDecoder

        class Cache:
            def __init__(self, total=0):
                self.total = total

            def extract(self, index):
                return Cache(self.total)

            @property
            def state(self):
                return [mx.array(self.total)]

        class Target:
            def make_cache(self):
                return [Cache()]

            def __call__(self, chunk, cache, capture_layer_ids):
                cache[0].total += mx.sum(chunk).item()
                token = cache[0].total % 13
                return SimpleNamespace(logits=(mx.arange(13) == token)[None, None, :])

        decoder = TextDecoder.__new__(TextDecoder)
        decoder.model = Target()
        decoder.model.head = decoder.reference_head = decoder.hidden_only = lambda x: x
        decoder.profile, decoder.draft_width, decoder.eos, decoder.saved_prefix = "native", 0, -1, None
        common = [2] * 256
        for ids, key, reused in ((common + [3], "one", 0), (common + [4], "one", 256),
                                 (common + [7], "one", 256), ([4] + common, "one", 0),
                                 ([4] + common, "two", 0), ([4] + common, None, 0)):
            self.assertEqual(list(decoder.tokens(ids, 1, cache_key=key)), [sum(ids) % 13])
            self.assertEqual(decoder.cached_tokens, reused)

    def test_rejected_draft_restores_anchor_plus_accepted_tokens(self):
        from hexa.deepseek41.verify import VerifiedTarget
        states = [object() for _ in range(4)]
        cache = [states[-1]]
        target = VerifiedTarget(None)
        for accepted in (0, 1, 2):
            target.rollback_speculative_cache(cache, states, accepted, 4)
            self.assertIs(cache[0], states[accepted])

    def test_disconnect_drains_tokens_and_peer_replays_unicode_cache_key(self):
        from hexa.deepseek41.rank_server import RankDecoder

        class Decoder:
            profile = "adaptive"

            def __init__(self):
                self.inputs, self.generated = [], []

            def set_profile(self, profile):
                self.profile = profile

            def tokens(self, ids, count, *, cache_key):
                self.inputs.append((ids, count, cache_key))
                for i in range(count):
                    self.generated.append(i)
                    yield i

        frames = []
        class Leader:
            def all_sum(self, packet):
                frames.append(packet)
                return packet
        leader, worker = Decoder(), Decoder()
        ranks = RankDecoder(leader, Leader())
        stream = ranks.tokens([6, 1, 12], 5, cache_key="café")
        self.assertEqual(next(stream), 0)
        stream.close()
        ranks.exchange(4, [0, 0, 0, 0])
        peer = RankDecoder(worker, SimpleNamespace(all_sum=lambda zeros: frames.pop(0)))
        peer.work()
        self.assertEqual(leader.generated, list(range(5)))
        self.assertEqual(leader.inputs, [([6, 1, 12], 5, "café")])
        self.assertEqual((worker.inputs, worker.generated), (leader.inputs, leader.generated))
        self.assertEqual(frames, [])
