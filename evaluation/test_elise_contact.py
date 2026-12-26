import itertools
import random
import unittest
from elise_contact import assign, contact_distance


class ContactTests(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(contact_distance((1, 1, 0), (0, 2, 0, 2, 0)), 0)
        self.assertEqual(contact_distance((3, 1, 0), (0, 2, 0, 2, 0)), 1)
        with self.assertRaises(ValueError):
            contact_distance((0, 0, float("nan")), (0, 2, 0, 2, 0))

    def test_conflict(self):
        self.assertEqual(assign([[0, 1]+[None]*8, [0, 9]+[None]*8], 20),
                         (1, (1, 0)))
        self.assertEqual(assign([[None]*10], 7), (7, (None,)))
        self.assertEqual(assign([], 7), (0, ()))

    def test_oracle(self):
        rng = random.Random(42)
        for _ in range(100):
            rows = [[rng.choice([None, 0, 1, 5]) for _ in range(3)]
                    + [None]*7 for _ in range(rng.randrange(5))]
            candidates = []
            for path in itertools.product((0, 1, 2, 10), repeat=len(rows)):
                used = [f for f in path if f != 10]
                if len(set(used)) != len(used):
                    continue
                costs = [3 if f == 10 else row[f] for row, f in zip(rows, path)]
                if None not in costs:
                    candidates.append((sum(costs), path))
            total, path = min(candidates)
            self.assertEqual(assign(rows, 3),
                             (total, tuple(None if f == 10 else f for f in path)))

    def test_invalid(self):
        for rows in ([[0]*9], [[-1]*10], [[True]*10]):
            with self.assertRaises(ValueError):
                assign(rows, 3)

    def test_full_keyboard(self):
        rows = [[0]*10 for _ in range(88)]
        self.assertEqual(assign(rows, 1), (78, tuple(range(10))+(None,)*78))
        self.assertEqual(assign([[0]*10]*11, 0), (0, tuple(range(10))+(None,)))
        with self.assertRaises(ValueError):
            assign(rows+rows[:1], 1)

    def test_geometry_boundaries(self):
        self.assertEqual(contact_distance((1, 1, 3), (0, 2, 0, 2, 0)), 3)
        self.assertEqual(contact_distance((5, 6, 0), (0, 2, 0, 2, 0)), 5)
        for bounds in ((2, 0, 0, 2, 0), (0, 0, 0, 2, 0),
                       (0, 2, 0, 2, float("inf"))):
            with self.assertRaises(ValueError):
                contact_distance((0, 0, 0), bounds)
        with self.assertRaises(ValueError):
            contact_distance((0, 0, 1e308), (0, 2, 0, 2, -1e308))
