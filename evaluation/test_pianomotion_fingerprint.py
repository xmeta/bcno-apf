import unittest
from pianomotion_fingerprint import pitch_fingerprint


def notes(*pairs):
    return [{"onset_tick": t, "pitch": p} for t, p in pairs]


class FingerprintTests(unittest.TestCase):
    def test_timing_order_and_duplicates(self):
        a = notes((0, 60), (0, 64), (10, 62))
        b = notes((300, 62), (100, 64), (100, 60), (100, 60))
        self.assertEqual(pitch_fingerprint(a), pitch_fingerprint(b))

    def test_pitch_order_and_grouping(self):
        a = notes((0, 60), (0, 64), (10, 62))
        for b in (notes((0, 61), (0, 64), (10, 62)),
                  notes((0, 62), (10, 60), (10, 64)),
                  notes((0, 60), (1, 64), (10, 62))):
            self.assertNotEqual(pitch_fingerprint(a), pitch_fingerprint(b))

    def test_invalid(self):
        for a in ([], notes((-1, 60)), notes((True, 60)),
                  notes((0, 128)), notes((0, -1)), notes((0, 60.0))):
            with self.subTest(a=a), self.assertRaises(ValueError):
                pitch_fingerprint(a)
