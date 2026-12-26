"""Check the grouped exact product-DP reference transition against enumeration."""
import random
import unittest

from oracle import reference_frontier, press_oracle, ResourceLimit


class ReferenceFrontier(unittest.TestCase):
    def test_switch_costs_against_all_reference_pairs(self):
        rng = random.Random(42)
        for rcount in range(1, 18):
            refs = [[rng.randrange(1, 6), rng.randrange(1, 6)]
                    for _ in range(rcount)]
            for _ in range(30):
                layer = {(held, r): rng.randrange(100)
                         for held in ((), ((0, 1),)) for r in range(rcount)
                         if rng.randrange(3)}
                for previous in (None, 0, 1):
                    for soft, hard in ((0, 0), (1, 10000), (10000, 10000),
                                       (10, 1), (10**1000, 10**1000)):
                        expected = {}
                        for held, _ in layer:
                            expected[held] = [
                                min(cost + (0 if previous is None or r == q else
                                            min(soft, hard) if refs[r][previous] == refs[q][previous]
                                            else hard)
                                    for (h, r), cost in layer.items() if h == held)
                                for q in range(rcount)]
                        self.assertEqual(dict(reference_frontier(layer, refs, previous, soft, hard)),
                                         expected)

    def test_nonstandard_penalties_are_evaluated_only_for_legal_moves(self):
        from decimal import Decimal
        notes = [(0, 2, 60, 0), (0, 2, 60, 1)]
        refs = [["1", "2"], ["1", "2"]]
        for penalty in (None, "invalid", Decimal("NaN")):
            stats = {}
            self.assertIsNone(press_oracle(notes, refs, "bem", penalty, penalty,
                                           stats=stats))
            self.assertEqual(stats["peak_states"], 10)

    def test_resource_cap(self):
        notes = [(0, 2, 60, 0), (1, 3, 62, 1)]
        refs = [["1", "2"], ["2", "3"], ["3", "4"]]
        stats = {}
        with self.assertRaisesRegex(ResourceLimit, "frontier state limit"):
            press_oracle(notes, refs, "bem", 1, 10000, max_states=3, stats=stats)
        self.assertEqual(stats["peak_states"], 4)
        self.assertEqual(press_oracle(notes, refs, "bem", 1, 10000), 0)
