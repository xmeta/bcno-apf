import unittest
from pianomotion_paired import paired_motion_summary


class PairedTests(unittest.TestCase):
    def test_common_support(self):
        self.assertEqual(paired_motion_summary([1, 100, None, 3],
                                               [2, None, 100, 4]),
                         (2, 2, 3, -1))

    def test_pairwise_delta(self):
        self.assertEqual(paired_motion_summary([1, 2, 100], [0, 99, 100]),
                         (3, 2, 99, 0))

    def test_empty_and_invalid(self):
        self.assertIsNone(paired_motion_summary([None], [1]))
        self.assertIsNone(paired_motion_summary([], []))
        for l, r in (([1], []), ([float("nan")], [None]),
                     ([-1], [1]), ([True], [1]), ([10**1000], [1])):
            with self.subTest(l=l,r=r), self.assertRaises(ValueError):
                paired_motion_summary(l,r)

    def test_swap(self):
        a = paired_motion_summary([1, 3], [4, 2])
        b = paired_motion_summary([4, 2], [1, 3])
        self.assertEqual(a, (b[0], b[2], b[1], -b[3]))

    def test_subnormal_swap(self):
        u = float.fromhex("0x0.0000000000001p-1022")
        a = paired_motion_summary([u, 2*u], [0, 0])
        b = paired_motion_summary([0, 0], [u, 2*u])
        self.assertEqual(a[3], 2*u)
        self.assertEqual(b[3], -a[3])

    def test_large_midpoint(self):
        import sys
        m = sys.float_info.max
        self.assertEqual(paired_motion_summary([m,m], [0,0]), (2,m,0,m))

    def test_permutation_and_unmatched_invalid(self):
        self.assertEqual(paired_motion_summary([1,3,2],[4,2,0]),
                         paired_motion_summary([2,1,3],[0,4,2]))
        with self.assertRaises(ValueError):
            paired_motion_summary([None], [float("inf")])
