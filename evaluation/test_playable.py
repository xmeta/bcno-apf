import itertools
import unittest

try:
    import numpy as np
    import playable
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    playable = None


def chord(start, keys, left=0, fingers=None):
    return [(start, start + .4, k, left, f) for k, f in zip(keys, fingers or [0]*len(keys))]


@unittest.skipUnless(playable, "needs numpy")
class Tests(unittest.TestCase):
    def setUp(self):
        rows = []
        for i in range(60):
            rows += chord(i, (60, 64, 67), 0, (1, 3, 5)) + chord(i, (48, 52, 55), 1, (5, 3, 1))
            rows += chord(i + .5, (60, 62, 72), 0, (1, 2, 5))
        self.allowed = playable.reaches([rows])

    def test_hands_are_mirrored(self):
        self.assertTrue(playable.fits(self.allowed, 0, 4, 7))
        self.assertFalse(playable.fits(self.allowed, 0, 4, -7))
        for left, fingers in ((0, (0, 2, 4)), (1, (4, 2, 0))):
            rows = chord(0, (60, 64, 67), left)
            self.assertEqual(playable.broken(rows, [left]*3, fingers, self.allowed), (3, 0))
            self.assertGreater(playable.broken(rows, [left]*3, fingers[::-1], self.allowed)[1], 0)

    def test_one_finger_does_not_hold_two_far_keys(self):
        rows, chance = chord(0, (60, 67)), np.array([[.6, .1, .1, .1, .1], [.5, .1, .1, .1, .2]])
        self.assertEqual(chance.argmax(1).tolist(), [0, 0])
        self.assertEqual(playable.decode(rows, [0, 0], chance, self.allowed).tolist(), [0, 4])

    def test_notes_not_held_together_are_free(self):
        rows = [(0, .5, 60, 0, 0), (.5, 1, 90, 0, 0)]
        chance = np.array([[.6, .1, .1, .1, .1]]*2)
        self.assertEqual(playable.decode(rows, [0, 0], chance, self.allowed).tolist(), [0, 0])

    def test_a_hand_gives_away_what_it_cannot_span(self):
        rows = chord(0, (40, 60, 64, 67))
        # The network gives all four to the right hand, the lowest with the least confidence.
        self.assertEqual(playable.share(rows, [-.5, -2, -3, -4], self.allowed).tolist(), [1, 0, 0, 0])
        rows = [(0, .4, 40, 0, 0), (.5, .9, 64, 0, 0)]
        self.assertEqual(playable.share(rows, [-.5, -3], self.allowed).tolist(), [0, 0])

    def test_search_equals_trying_everything(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            on = np.sort(rng.integers(0, 4, 5))*.2
            rows = [(t, t + rng.choice([.1, .3, .7]), int(k), 0, 0) for t, k in zip(on, rng.integers(60, 73, 5))]
            chance = rng.dirichlet(np.ones(5), 5)

            def value(finger):
                return (np.log(np.maximum(chance[range(5), finger], 1e-6)).sum()
                        - playable.BREAK*playable.broken(rows, [0]*5, finger, self.allowed)[1])
            best = max(value(np.array(f)) for f in itertools.product(range(5), repeat=5))
            self.assertAlmostEqual(value(playable.decode(rows, [0]*5, chance, self.allowed)), best)


if __name__ == "__main__":
    unittest.main()
