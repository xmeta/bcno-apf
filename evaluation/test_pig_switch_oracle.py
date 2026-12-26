"""Offline exhaustive reference for the hand-partitioned PIG switch scores."""
from itertools import product
import unittest

from pig import errors


def enumerate_cost(pred, refs, soft, hard):
    cost = 0
    for left in (False, True):
        positions = [i for i, finger in enumerate(pred) if (finger < 0) == left]
        best = len(positions)
        for choices in product(range(len(refs)), repeat=len(positions)):
            score = sum(pred[i] != refs[j][i] for i, j in zip(positions, choices))
            for k in range(1, len(choices)):
                a, b = choices[k-1:k+1]
                prev = positions[k-1]
                if a != b:
                    score += soft if refs[a][prev] == refs[b][prev] else hard
            best = min(best, score)
        cost += best
    return cost


class SwitchScores(unittest.TestCase):
    def test_all_three_note_panels(self):
        for hands in ((1, 1, 1), (1, -1, 1), (-1, -1, -1)):
            rows = [tuple(h*f for h, f in zip(hands, row))
                    for row in product((1, 2), repeat=3)]
            for pred, a, b in product(rows, repeat=3):
                for soft, hard in ((10000, 10000), (0, 0), (1, 10000)):
                    self.assertEqual(errors(pred, (a, b), soft, hard),
                                     enumerate_cost(pred, (a, b), soft, hard),
                                     (pred, a, b, soft, hard))
