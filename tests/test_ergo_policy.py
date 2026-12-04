from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ergo"))
from serving_policy import LONG_DRAFT_THRESHOLD, select_width


class RequestPolicyTests(unittest.TestCase):
    def test_context_selects_a_width_only_if_auto_is_requested(self):
        self.assertEqual(select_width("auto", 7, LONG_DRAFT_THRESHOLD - 1), 7)
        self.assertEqual(select_width("auto", 7, LONG_DRAFT_THRESHOLD), 3)
        self.assertEqual(select_width(7, 7, 99999), 7)
        self.assertEqual(select_width("auto", 1, 99999), 1)
        self.assertEqual(select_width("auto", 0, 99999), 0)
        for value in (True, None, 9, -1, "7"):
            with self.assertRaises(ValueError):
                select_width(value, 7, 99999)
        with self.assertRaises(ValueError):
            select_width(1, 0, 100)
