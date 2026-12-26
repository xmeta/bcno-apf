"""Regression for overlap-frontier preprocessing in the exact product oracle."""
import random
import unittest

from oracle import overlap_frontier, press_oracle, ResourceLimit


def pairwise(notes):
    last = list(range(len(notes)))
    overlaps = [[] for _ in notes]
    for t, (on, off, _, _) in enumerate(notes):
        for j, (a, b, _, _) in enumerate(notes[:t]):
            if a < off and on < b:
                overlaps[t].append(j)
                last[j] = t
    return last, overlaps


class OverlapFrontier(unittest.TestCase):
    def test_edge_cases(self):
        for notes in (
            [],
            [(2, 3, 60, 0), (0, 2, 61, 1), (1, 3, 62, 2),
             (1, 2, 63, 3), (0, 3, 64, 4)],
            [(0, 4, 60, 0), (2, 2, 61, 1), (3, 1, 62, 2)],
            [(0, float("inf"), 60, 0), (1, 3, 61, 1),
             (float("nan"), 5, 62, 2)],
            [(0, 1, i, i) for i in range(128)],
            [(10**1000, 10**1000+1, 60, 0)],
        ):
            self.assertEqual(overlap_frontier(notes), pairwise(notes))

    def test_random_row_order(self):
        rng = random.Random(42)
        for n in range(30):
            for _ in range(100):
                notes = [(a, a + rng.randrange(1, 8), 60, i)
                         for i, a in enumerate(rng.choices(range(-4, 20), k=n))]
                self.assertEqual(overlap_frontier(notes), pairwise(notes))

    def test_large_integer_time(self):
        self.assertEqual(press_oracle([(10**1000, 10**1000+1, 60, 0)],
                                      [["1"]], "bem", 1, 10000), 0)

    def test_dense_state_cap(self):
        notes = [(0, 4, 60+i, i) for i in range(5)]
        with self.assertRaises(ResourceLimit):
            press_oracle(notes, [["1"]*5], "bem", 1, 10000, max_states=1)
