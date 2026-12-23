import unittest
from elise_sync import coverage


class CoverageTests(unittest.TestCase):
    def test_boundary(self):
        t = 60 * 1001 / 60000
        notes = [{"onset_seconds": 0, "end_seconds": t},
                 {"onset_seconds": t, "end_seconds": t+1}]
        self.assertEqual(coverage(60, notes), (2, t, t+1, -1, 1, 1))

    def test_invalid(self):
        for a, b in ((-1, 1), (1, 1), (2, 1), (0, float("inf"))):
            with self.assertRaises(ValueError):
                coverage(60, [{"onset_seconds": a, "end_seconds": b}])
        with self.assertRaises(ValueError):
            coverage(0, [])
