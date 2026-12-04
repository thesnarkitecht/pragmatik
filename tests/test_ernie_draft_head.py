"""Exercise ragged vocabulary tiles and MLX's greedy tie behavior on Metal."""
import unittest

import mlx.core as mx

from hexa.ernie.draft_head import local_candidate, winning_token


class DraftHeadTest(unittest.TestCase):
    def check_local(self, x, correction, offset):
        score = x + correction.astype(mx.float32)
        i = mx.argmax(score)
        expected = mx.stack([score[i], (i + offset).astype(mx.float32)]).reshape(1, 2)
        actual = local_candidate(x, correction, offset)
        self.assertTrue(mx.array_equal(actual, expected, equal_nan=True).item())
        self.assertEqual(actual.dtype, mx.float32)

    def test_rank_widths_and_strides(self):
        mx.random.seed(217)
        for width in (1, 1023, 1024, 1025, 33536, 50304):
            with self.subTest(width=width):
                x = mx.random.normal((width, 2))[:, 0]
                correction = mx.random.normal((width,)).astype(mx.bfloat16)
                self.check_local(x, correction, 50304)

    def test_ties_saturation_and_nans(self):
        width = 32771
        correction = mx.zeros((width,), mx.bfloat16)
        for high in (0., float("inf"), float("nan")):
            x = mx.full((width,), -float("inf"))
            x[mx.array([31, 128, 1024, width - 1])] = high
            self.check_local(x, correction, 0)
        self.check_local(mx.full((1025,), -float("inf")), correction[:1025], 0)
        self.check_local(mx.array([-0., 0.]), mx.array([-0., 0.], mx.bfloat16), 17)

    def test_winning_rank_and_fallback(self):
        for high in (1., float("inf"), float("nan")):
            pairs = mx.array([[0., 46.], [high, 20.], [high, 4.], [-1., 81.]])
            expected = pairs[mx.argmax(pairs[:, 0]), 1].astype(mx.int32).reshape(1)
            token = winning_token(pairs)
            self.assertEqual(token.dtype, mx.int32)
            self.assertTrue(mx.array_equal(token, expected).item())
        self.check_local(mx.array([1., 5., -1.]), mx.array([6., 0., 1.]), 11)


if __name__ == "__main__":
    unittest.main()
