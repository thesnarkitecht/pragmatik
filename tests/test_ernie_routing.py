"""Compare the Metal expert router with MLX, including ties at the tenth expert."""
import unittest

import mlx.core as mx

from hexa.ernie.routing import _mlx_routes, combine_experts, expert_routes


class ExpertRoutingTest(unittest.TestCase):
    def test_all_reduce_input_matches_mlx(self):
        mx.random.seed(615)
        for rows, experts, width, hidden in ((1, 10, 2048, 4096), (7, 10, 2048, 4096),
                                             (8, 10, 2048, 4096), (9, 10, 2048, 4096), (3, 4, 33, 16)):
            with self.subTest(rows=rows, width=width):
                x = mx.random.normal((rows, width, experts)).transpose(0, 2, 1)
                weights = mx.random.normal((experts, rows)).T
                shared = mx.random.normal((hidden, rows)).T
                expected = mx.concatenate([mx.sum(x * weights[:, :, None], axis=1), shared], axis=-1)
                self.assertTrue(mx.array_equal(combine_experts(x, weights, shared), expected).item())

    def assert_routes_equal(self, logits, bias, scale, k=10):
        expected = _mlx_routes(logits, bias, scale, k)
        actual = expert_routes(logits, bias, scale, k)
        self.assertEqual(actual[0].dtype, expected[0].dtype)
        self.assertTrue(mx.array_equal(actual[0], expected[0]).item())
        self.assertTrue(mx.array_equal(actual[1], expected[1], equal_nan=True).item())

    def test_decode_verify_and_prefill(self):
        mx.random.seed(183)
        bias = mx.random.normal((512,)) * .03
        scale = mx.random.uniform(.25, 2., (512,))
        for rows in (1, 2, 3, 7, 8, 9, 32):
            with self.subTest(rows=rows):
                logits = mx.random.normal((1024, rows)).T
                self.assert_routes_equal(logits, bias, scale)

    def test_ties_across_lanes_and_correction_bias(self):
        # The tenth place is tied across several SIMD lanes and register slots.
        scores = mx.arange(512) % 47
        bias = (scores == 46).astype(mx.float32)
        logits = mx.zeros((7, 1024))
        self.assert_routes_equal(logits, bias, mx.arange(512).astype(mx.float32))
        self.assert_routes_equal(logits, mx.zeros((512,)), mx.ones((512,)))

    def test_extreme_logits_and_nonfinite_scores(self):
        scale = mx.ones((512,))
        zero = mx.zeros((512,))
        for val in (-float("inf"), float("inf"), -100., 100.):
            with self.subTest(value=val):
                self.assert_routes_equal(mx.full((1, 1024), val), zero, scale)
        bias = mx.concatenate([mx.array([float("inf"), -float("inf"), -0., 0.]),
                               mx.full((508,), float("nan"))])
        self.assert_routes_equal(mx.zeros((1, 1024)), bias, scale)
        x = mx.zeros((1, 1024))
        x[:, 3:512] = float("nan")
        self.assert_routes_equal(x, zero, scale)

    def test_other_router_geometry(self):
        self.assert_routes_equal(mx.zeros((2, 32)), mx.arange(16), mx.ones((16,)), 4)


if __name__ == "__main__":
    unittest.main()
