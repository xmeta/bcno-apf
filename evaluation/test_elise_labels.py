import unittest

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error

from elise_labels import label, onsets

# Keys 200 units wide, side by side along y.
BOUNDS = [(0, 1500, 200 * k, 200 * k + 200, 0) for k in range(88)]


def hands(frames=6):
    """Left fingers over keys 9 to 5 (thumb highest), right over 20 to 24."""
    tips = np.zeros((frames, 2, 5, 3), np.int16)
    tips[..., 0] = 700
    tips[..., 2] = 150
    for finger in range(5):
        tips[:, 0, finger, 1] = 200 * (9 - finger) + 100
        tips[:, 1, finger, 1] = 200 * (20 + finger) + 100
    return tips, np.ones((frames, 2), bool), np.zeros((frames, 88), bool)


class LabelTests(unittest.TestCase):
    def test_onsets(self):
        down = np.zeros((4, 88), bool)
        down[0:2, 3] = down[3, 3] = down[1:, 7] = True
        self.assertEqual(onsets(down).tolist(), [[0, 3], [1, 7], [3, 3]])

    def test_pressing_finger(self):
        tips, valid, down = hands()
        down[2:, 21] = True
        tips[2:, 1, 1, 2] = -80
        (note,) = label(tips, valid, down, BOUNDS)
        self.assertEqual((note["frame"], note["key"], note["finger"]), (2, 21, 6))
        self.assertEqual(note["distance"], 0)
        self.assertGreater(note["margin"], 0)

    def test_held_finger_is_taken(self):
        tips, valid, down = hands()
        down[0:, 20] = down[3:, 21] = True
        tips[:, 1, 0, 1] = 200 * 21 - 1  # the thumb holds 20, next to 21
        tips[:, 1, 0, 2] = -80
        tips[3:, 1, 1, 2] = 60  # and is lower than the index finger on 21
        first, second = label(tips, valid, down, BOUNDS)
        self.assertEqual((first["finger"], second["finger"]), (5, 6))

    def test_nothing_in_reach_or_hand_unseen(self):
        tips, valid, down = hands()
        down[2:, 60] = down[2:, 21] = True
        valid[:, 1] = False
        self.assertEqual([n["finger"] for n in label(tips, valid, down, BOUNDS)],
                         [None, None])

    def test_length_mismatch(self):
        tips, valid, down = hands()
        with self.assertRaises(ValueError):
            label(tips, valid, down[:-1], BOUNDS)


if __name__ == "__main__":
    unittest.main()
