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


    def test_pitch_aggregate(self):
        from elise_matching_sensitivity import aggregate_sensitivity
        rows = aggregate_sensitivity([(60,100000),(60,130000),(61,0),(61,0),(62,0)],
                                     [(60,125000),(61,0),(63,0)])
        self.assertEqual([r["matched"] for r in rows],[2]*4)
        self.assertEqual([r["ambiguous_groups"] for r in rows],[1]*4)
        self.assertEqual([r["pitch_groups"] for r in rows],[4]*4)
        self.assertEqual([r["optimal_offset_us"] for r in rows],[5000]*4)
        self.assertEqual([r["changed_pairs"] for r in rows],[2,2,4,4])

    def test_invalid_pitch(self):
        from elise_matching_sensitivity import aggregate_sensitivity
        with self.assertRaises(ValueError):
            aggregate_sensitivity([(109,0)],[])

    def test_budget_and_empty_tolerances(self):
        from elise_matching_sensitivity import aggregate_sensitivity
        for fn in (sensitivity, aggregate_sensitivity):
            with self.assertRaises(ValueError):
                fn([], [], ())
            with self.assertRaises(ValueError):
                fn([], [], max_cells=0)
        with self.assertRaisesRegex(ValueError, "cell budget"):
            aggregate_sensitivity([(60,0)], [(60,0)], max_cells=3)
