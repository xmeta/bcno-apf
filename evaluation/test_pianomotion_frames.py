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
