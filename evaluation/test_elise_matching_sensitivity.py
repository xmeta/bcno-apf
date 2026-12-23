import itertools
import unittest
from elise_matching_sensitivity import sensitivity


class SensitivityTests(unittest.TestCase):
    def test_nearest(self):
        rows = sensitivity([100000,130000],[125000])
        self.assertEqual([r["matched"] for r in rows],[1,1,1,1])
        self.assertEqual([r["greedy_offset_us"] for r in rows],[5000,5000,25000,25000])
        self.assertEqual([r["optimal_offset_us"] for r in rows],[5000]*4)

    def test_exhaustive(self):
        seqs = [s for n in range(4) for s in itertools.combinations_with_replacement(range(4),n)]
        for a in seqs:
            for b in seqs:
                rows = sensitivity(a,b,(1,2,3,4))
                self.assertEqual([r["matched"] for r in rows],sorted(r["matched"] for r in rows))

    def test_ambiguous(self):
        self.assertEqual(sensitivity([0,0],[0],(1,))[0]["optimal_count"],2)
