from unittest import TestCase
from unittest.mock import patch
import numpy as np

from hexa.ernie.ane_packing import native_library, pack_input, unpack_output


class InputPackingTests(TestCase):
    def test_partial_output_only_reads_active_rows(self):
        rng = np.random.default_rng(122)
        for tile, rows in ((8, 1), (8, 3), (8, 7), (64, 9), (64, 36), (64, 63)):
            port = rng.normal(size=(47, tile)).astype(np.float16)
            port[:, rows:] = np.nan
            port[0, 0] = -0.0
            expected = port[:, :rows].T.copy().view(np.uint16)
            for native in (native_library(), None):
                with patch("hexa.ernie.ane_packing.native_library", return_value=native):
                    actual = unpack_output(port, rows)
                    self.assertTrue(actual.flags.c_contiguous)
                    self.assertFalse(np.shares_memory(actual, port))
                    np.testing.assert_array_equal(actual.view(np.uint16), expected)
                    port[-1, rows-1] = np.inf
                    with self.assertRaises(ValueError):
                        unpack_output(port, rows)
                    port[-1, rows-1] = expected[-1,-1:].view(np.float16)[0]
            for invalid in (-1, 0, tile + 1):
                with self.assertRaises(ValueError):
                    unpack_output(port, invalid)

    def test_output_is_finite_bit_exact_and_owned(self):
        bits = np.arange(65536, dtype=np.uint16)
        bits[(bits & 0x7c00) == 0x7c00] = 0
        for rows in (8, 32):
            port = bits.copy().view(np.float16).reshape(-1, rows)
            expected = port.T.view(np.uint16).copy()
            actual = unpack_output(port)
            self.assertTrue(actual.flags.c_contiguous)
            port.fill(0)
            np.testing.assert_array_equal(actual.view(np.uint16), expected)
            for bad in (np.inf, -np.inf, np.nan):
                port[-1,-1] = bad
                with self.assertRaises(ValueError):
                    unpack_output(port)

    def test_native_and_fallback_match_across_tiles(self):
        if native_library() is None:
            self.skipTest("The Apple native compiler is unavailable")
        rng = np.random.default_rng(41)
        for dtype in (np.float16,np.float32):
            for rows,tile in [(1,8),(7,8),(8,8),(19,32),(32,32),(37,64)]:
                x = rng.normal(0,8000,(rows,128)).astype(dtype)
                x[0,:5] = (-0.0,0.0,1e-7,-1e-7,65504)
                a,b = [np.full((128,tile),np.nan,np.float16) for _ in range(2)]
                scale=pack_input(x,a)
                with patch("hexa.ernie.ane_packing.native_library",return_value=None):
                    expected=pack_input(x,b)
                self.assertEqual(expected,scale)
                np.testing.assert_array_equal(a.view(np.uint16),b.view(np.uint16))
                x[0,3] = np.nan
                with self.assertRaises(ValueError):
                    pack_input(x,a)
