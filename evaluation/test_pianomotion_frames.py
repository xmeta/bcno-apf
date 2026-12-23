import unittest
from pianomotion_frames import uncovered_ranges

class FrameIndexTest(unittest.TestCase):
    def test_exhaustive(self):
        for mask in range(256):
            covered = [(i, i+1) for i in range(8) if mask & (1 << i)]
            for start in range(8):
                for end in range(start+1, 9):
                    actual = [i for lo, hi in uncovered_ranges(start,end,covered) for i in range(lo,hi)]
                    expected = [i for i in range(start,end) if not mask & (1 << i)]
                    self.assertEqual(actual, expected)
    def test_invalid(self):
        for start,end,covered in [(0,0,[]),(-1,2,[]),(0,2,[(1,3),(2,4)]),(0,2,[(3,4),(0,1)])]:
            with self.assertRaises(ValueError):
                uncovered_ranges(start,end,covered)


class TailIntervalTest(unittest.TestCase):
    def test_valid(self):
        from pianomotion_frames import validated_interval
        for args, expected in [
            ((0, 900, 1000, 900, 900), (0, 900)),
            ((100, 1000, 999, 899, 899), (100, 999)),
            ((100, 1001, 999, 899, 899), (100, 999)),
            ((998, 999, 999, 1, 1), (998, 999)),
        ]:
            self.assertEqual(validated_interval(*args), expected)

    def test_invalid(self):
        from pianomotion_frames import validated_interval
        for args in [
            (0, 900, 1000, 899, 899),
            (100, 1000, 999, 900, 900),
            (100, 1000, 999, 899, 898),
            (999, 1000, 999, 0, 0),
            (-1, 900, 1000, 901, 901),
            (0, 0, 1000, 0, 0),
            (False, 900, 1000, 900, 900),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                validated_interval(*args)
