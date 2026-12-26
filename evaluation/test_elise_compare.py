import unittest

try:
    import numpy  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error

from elise_compare import FPS, LAST, compare, pianist, match


def note(frame, key, finger, distance=0, gap=200):
    return {"frame": frame, "key": key, "finger": finger,
            "distance": distance, "gap": gap, "unknown": 0}


class CompareTests(unittest.TestCase):
    def test_pianists(self):
        self.assertEqual([pianist(p) for p in (0, 14, 15, 46, 67, 68, 152)],
                         [0, 0, 1, 6, 6, 7, 14])
        self.assertEqual(len(LAST), 15)

    def test_counts(self):
        # Fingers 1 to 5 of a hand, left hand 1; 0 is unlabelled.
        theirs = [(10/FPS, 1, 60, 0, 1), (20/FPS, 1, 60, 0, 2), (30/FPS, 1, 61, 1, 3),
                  (40/FPS, 1, 62, 0, 0), (50/FPS, 1, 63, 0, 4), (60/FPS, 1, 64, 0, 5)]
        mine = [note(10, 39, 5), note(20, 39, 7, gap=10), note(30, 40, 5),
                note(40, 41, 8), note(60, 43, None, None, None)]
        self.assertEqual(+compare(theirs, mine), {
            "notes": 6, "labelled": 5, "unmatched": 1, "added": 1, "both": 3,
            "same": 1, "other_hand": 1, "sure": 2, "sure_same": 1,
            "presses": 5, "matched": 5})

    def test_maximum_cardinality(self):
        theirs = [(.040, 1, 60, 0, 1), (.080, 1, 60, 0, 1)]
        mine = [note(0,39,5), note(3,39,5)]
        self.assertEqual(list(match(theirs,mine)), [(0,0),(1,1)])

    def test_against_exhaustive_oracle(self):
        import random
        from functools import lru_cache
        rng = random.Random(174)
        for _ in range(500):
            a = sorted(rng.randrange(20)/100 for _ in range(rng.randrange(7)))
            b = sorted(rng.randrange(12) for _ in range(rng.randrange(7)))
            @lru_cache(None)
            def oracle(i,j):
                if i == len(a) or j == len(b):
                    return 0
                best = max(oracle(i+1,j), oracle(i,j+1))
                if abs(a[i]-b[j]/FPS) < .05:
                    best = max(best,1+oracle(i+1,j+1))
                return best
            pairs = list(match([(t,1,60,0,1) for t in a],
                               [note(f,39,5) for f in b]))
            self.assertEqual(len(pairs),oracle(0,0))
            self.assertEqual(len(set(i for i,j in pairs)),len(pairs))
            self.assertEqual(len(set(j for i,j in pairs)),len(pairs))

    def test_each_press_is_used_once(self):
        theirs = [(1, 2, 60, 0, 1), (1.01, 2, 60, 0, 1)]
        self.assertEqual(compare(theirs, [note(60, 39, 5)])["unmatched"], 1)


if __name__ == "__main__":
    unittest.main()
