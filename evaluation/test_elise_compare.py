import unittest

try:
    import numpy  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error

from elise_compare import FPS, LAST, compare, pianist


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
            "same": 1, "other_hand": 1, "sure": 2, "sure_same": 1})

    def test_each_press_is_used_once(self):
        theirs = [(1, 2, 60, 0, 1), (1.01, 2, 60, 0, 1)]
        self.assertEqual(compare(theirs, [note(60, 39, 5)])["unmatched"], 1)


if __name__ == "__main__":
    unittest.main()
