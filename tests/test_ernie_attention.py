"""Compare ERNIE attention kernels with float32 MLX on actual Metal hardware."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from hexa.ernie.kernels import Gemv8, hc_coefficients, hc_residual
from hexa.ernie.model import NEG, attend, hca_prompt_attention, mla_attend_sel, mla_select
from hexa.ernie.serve import END_ID, MASK_ID_TOK, Engine


class ServingCacheTest(unittest.TestCase):
    def test_sibling_questions_and_auxiliary_calls(self):
        engine = Engine.__new__(Engine)
        engine.cfg = SimpleNamespace(n_layer=1)
        engine.m, engine.dr = None, None
        engine.snaps, engine.system_snap = [], None
        def fill(model, draft, cache, tokens):
            cache.pos += len(tokens)
            cache.draft = [cache.pos]
            return tokens[-1]
        system = [MASK_ID_TOK] + [71] * 2050 + [END_ID]
        with patch("hexa.ernie.serve.prefill_spec", side_effect=fill):
            self.assertEqual(engine.prefill(system + [5])[2], 0)
            self.assertEqual(engine.prefill(system + [6])[2], len(system))
            self.assertEqual(engine.prefill(system + [6, 7])[2], len(system) + 1)
            with patch.object(engine, "_generate", side_effect=lambda p, *rest: engine.prefill(p)[2]):
                self.assertEqual(engine.generate([99], 64, None, None), 0)
            cache, anchor, reused = engine.prefill(system + [6, 7, 8])
            self.assertEqual((cache.pos, anchor, reused), (len(system) + 3, 8, len(system) + 2))
            modified = list(system)
            modified[250] = 19
            self.assertEqual(engine.prefill(modified + [5])[2], 0)


@unittest.skipUnless(mx.metal.is_available(), "requires a Metal GPU")
class ErnieAttentionTest(unittest.TestCase):
    def setUp(self):
        mx.random.seed(423)

    def assert_close(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(mx.allclose(actual, expected, atol=2e-5, rtol=1e-5).item(),
                        f"maximum absolute error {mx.max(mx.abs(actual - expected)).item()}")

    def test_hca_window_and_compression_boundaries(self):
        width, heads, window, ratio = 32, 8, 128, 128
        for pos, rows in [(0, 1), (0, 255), (63, 75), (126, 513), (2307, 257)]:
            with self.subTest(pos=pos, rows=rows):
                previous = min(pos, window - 1)
                raw = mx.random.normal((previous + rows, width))
                q = mx.random.normal((rows, heads, width))
                sinks = mx.random.normal((heads,))
                count = (pos + rows) // ratio
                comp = mx.random.normal((count, width)) if count else None
                query_positions = np.arange(pos, pos + rows)[:, None]
                age = query_positions - np.arange(pos - previous, pos + rows)
                visible = (age >= 0) & (age < window)
                keys = raw
                if comp is not None:
                    visible = np.concatenate([visible, np.arange(count) < (query_positions + 1) // ratio], axis=1)
                    keys = mx.concatenate([raw, comp])
                mask = mx.array(np.where(visible, 0, NEG).astype(np.float32))
                reference = attend(q.transpose(1, 0, 2), keys, keys, mask, sinks, width ** -0.5)
                self.assert_close(hca_prompt_attention(q, raw, comp, previous, pos, window, ratio, sinks), reference)

    def test_prompt_hyperconnection_coefficients_and_residual(self):
        rows, width, epsilon = 19, 256, 1e-6
        mix = mx.random.normal((rows, 24))
        scales = mx.random.normal((3,))
        bias = mx.random.normal((24,))
        pre, post, comb = hc_coefficients(mix, scales, bias, epsilon, 20)
        self.assert_close(pre, mx.sigmoid(mix[:, :4] * scales[0] + bias[:4]) + epsilon)
        self.assert_close(post, 2 * mx.sigmoid(mix[:, 4:8] * scales[1] + bias[4:8]))
        expected = mx.softmax((mix[:, 8:] * scales[2] + bias[8:]).reshape(rows, 4, 4), axis=-1) + epsilon
        expected = expected / (expected.sum(axis=1, keepdims=True) + epsilon)
        for _ in range(19):
            expected = expected / (expected.sum(axis=2, keepdims=True) + epsilon)
            expected = expected / (expected.sum(axis=1, keepdims=True) + epsilon)
        self.assert_close(comb, expected)
        x = mx.random.normal((rows, width))
        h = mx.random.normal((rows, 4, width))
        self.assert_close(hc_residual(x, h, post, comb), post[:, :, None] * x[:, None] + comb.transpose(0, 2, 1) @ h)

    def test_grouped_projection(self):
        kernel = Gemv8()
        for rows, groups in [(2, 1), (7, 2), (8, 4)]:
            with self.subTest(rows=rows, groups=groups):
                x = mx.random.normal((rows, groups, 256))
                w, scales = mx.quantize(mx.random.normal((groups, 128, 256)) * 0.05, mode="mxfp8")
                reference = mx.gather_qmm(x.transpose(1, 0, 2), w, scales, rhs_indices=mx.arange(groups),
                                          group_size=32, bits=8, mode="mxfp8").transpose(1, 0, 2)
                self.assert_close(kernel.mxfp8(x, w, scales), reference)
                gate = mx.random.normal(reference.shape) * 10
                self.assert_close(kernel.mxfp8(x, w, scales, gate), reference * mx.sigmoid(gate))

    def test_query_shards_cover_ragged_rows_and_causal_cutoff(self):
        # Exercise a partial final rank and queries on both sides of top-k.
        rows, total, window, top_k, ranks = 9, 41, 8, 28, 4
        cfg = SimpleNamespace(idx_topk=top_k, window=window, idx_heads=4, idx_dim=16, rope_dim=8)
        query = mx.random.normal((rows, cfg.idx_heads * cfg.idx_dim))
        weights = mx.random.normal((rows, cfg.idx_heads))
        keys = mx.random.normal((total, cfg.idx_dim))
        model = SimpleNamespace(cfg=cfg, f_mla=mx.ones((cfg.rope_dim // 2,)))
        layer = {"i_wq_b": lambda x: x}
        args = (model, layer, query, weights, keys, total - rows, rows, total)
        model.comm = SimpleNamespace(rank=0, size=1)
        reference, mask = mla_select(*args, chunk=11)
        shards = []

        def capture(local):
            shards.append(local)
            return mx.concatenate([local] * ranks)

        for rank in range(ranks):
            model.comm = SimpleNamespace(rank=rank, size=ranks, gather=capture)
            mla_select(*args, chunk=11)
        model.comm = SimpleNamespace(rank=0, size=ranks, gather=lambda _: mx.concatenate(shards))
        top, valid = mla_select(*args, chunk=11)
        for i in range(rows):
            actual = {k for k, v in zip(top[i].tolist(), valid[i].tolist()) if v == 0.0}
            expected = {k for k, v in zip(reference[i].tolist(), mask[i].tolist()) if v == 0.0}
            self.assertEqual(actual, expected)

    def test_fused_indexer_matches_bfloat_dots_with_ragged_keys(self):
        from hexa.ernie.model import _index_scores
        for rows, count in [(2, 4097), (4, 65539)]:
            q = mx.random.normal((rows, 64, 128))
            keys = mx.random.normal((count, 128))
            weights = mx.random.normal((rows, 64)) / 64
            dot = q.astype(mx.bfloat16).reshape(-1, 128) @ keys.astype(mx.bfloat16).T
            scores = mx.maximum(dot.reshape(rows, 64, count).astype(mx.float32), 0)
            expected = mx.sum(scores * weights[:, :, None], axis=1)
            self.assert_close(_index_scores(q, weights, keys, 16384), expected)

    def test_index_scan_rounds_fp32_cache_keys_like_bfloat16(self):
        from hexa.ernie.sparse_attention import index_scores
        for rows, count in ((1, 4097), (2, 8193)):
            q = mx.random.normal((rows, 64, 128))
            weights = mx.random.normal((rows, 64))
            keys = mx.random.normal((count + 1, 128))[1:]
            baseline = index_scores(q, weights, keys.astype(mx.bfloat16))
            self.assertTrue(mx.array_equal(index_scores(q, weights, keys), baseline).item())

    def test_selected_sink_softmax_on_verification_shapes(self):
        from hexa.ernie.sparse_attention import _sink_probs
        for rows, heads in ((1, 8), (7, 16)):
            scores = mx.random.normal((rows, heads, 2176)) * 20
            scores = mx.where(mx.arange(2176) % 3 == 0, -1e30, scores)
            scores[:, 0, :] = -1e30
            sinks = mx.linspace(-50, 100, heads)
            with_sink = mx.concatenate([scores, mx.broadcast_to(sinks[None, :, None], (rows, heads, 1))], axis=-1)
            self.assert_close(_sink_probs(scores, sinks), mx.softmax(with_sink, axis=-1)[..., :-1])

    def test_sparse_attention_with_sink_and_mask(self):
        heads, width, values = 16, 576, 512
        keys = mx.random.normal((3500, width))
        sinks = mx.random.normal((heads,))
        for rows, count in [(1, 264), (8, 2176), (17, 520)]:
            with self.subTest(rows=rows, count=count):
                q = mx.random.normal((rows, heads, width)).transpose(1, 0, 2)
                indices = mx.random.randint(0, keys.shape[0], (rows, count)).astype(mx.int32)
                mask = mx.where(mx.arange(count)[None, :] < mx.arange(rows)[:, None] * 287, 0., NEG)
                selected = keys[indices]
                logits = mx.einsum("htd,tnd->htn", q, selected) * width ** -0.5 + mask[None]
                sink_logits = mx.broadcast_to(sinks[:, None, None], (heads, rows, 1))
                probs = mx.softmax(mx.concatenate([logits, sink_logits], -1), axis=-1)[..., :-1]
                reference = mx.einsum("htn,tnd->htd", probs, selected[..., :values])
                self.assert_close(mla_attend_sel(q, keys, indices, mask, sinks, width ** -0.5, values), reference)


if __name__ == "__main__":
    unittest.main()
