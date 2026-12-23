import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("requires numpy") from error

from elise_labels import distances, label, load, onsets, sure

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
        self.assertEqual(onsets(down).tolist(), [[1, 7], [3, 3]])

    def test_pressing_finger(self):
        tips, valid, down = hands()
        down[2:, 21] = True
        tips[2:, 1, 1, 2] = -80
        (note,) = label(tips, valid, down, BOUNDS)
        self.assertEqual((note["frame"], note["key"], note["finger"]), (2, 21, 6))
        self.assertEqual(note["distance"], 0)
        self.assertGreater(note["gap"], 0)

    def held(self):
        """The right thumb takes key 20, then key 21 is struck."""
        tips, valid, down = hands()
        down[1:, 20] = down[3:, 21] = True
        tips[1:3, 1, 0, 2] = -80
        tips[3:, 1, :, 0] = 5000  # only the thumb stays near
        tips[3:, 1, 0] = 700, 4205, -80
        return tips, valid, down

    def test_held_finger_is_not_reused(self):
        tips, valid, down = self.held()  # it leans over 21 but still touches 20
        notes = label(tips, valid, down, BOUNDS)
        self.assertEqual([n["finger"] for n in notes], [5, None])

    def test_unseen_finger_stays_held(self):
        tips, valid, down = self.held()
        tips[4:, 1, 1] = 700, 4300, -80
        valid[3, 1] = False
        notes = label(tips, valid, down, BOUNDS)
        self.assertEqual([n["finger"] for n in notes], [5, 6])

    def test_released_or_departed_finger_is_free(self):
        tips, valid, down = self.held()
        down[3:, 20] = False
        self.assertEqual(label(tips, valid, down, BOUNDS)[1]["finger"], 5)
        tips, valid, down = self.held()
        tips[3:, 1, 0, 1] = 4399  # 199 units away: held; 201: gone
        self.assertIsNone(label(tips, valid, down, BOUNDS)[1]["finger"])
        tips[3:, 1, 0, 1] = 4401
        self.assertEqual(label(tips, valid, down, BOUNDS)[1]["finger"], 5)

    def test_release_uses_the_frame_itself(self):
        tips, valid, down = self.held()
        tips[4:, 1, 0, 1] = 5000  # it still touches 20 when 21 is struck
        self.assertIsNone(label(tips, valid, down, BOUNDS)[1]["finger"])

    def test_unknown_holds_are_counted(self):
        tips, valid, down = self.held()
        down[:, 50] = down[2:, 60] = True  # down from the start; out of reach
        notes = label(tips, valid, down, BOUNDS)
        self.assertEqual([(n["key"], n["unknown"]) for n in notes],
                         [(20, 1), (60, 1), (21, 2)])

    def test_repeated_key(self):
        tips, valid, down = hands()
        down[1:3, 21] = down[4:, 21] = True
        tips[1:3, 1, 1, 2] = tips[4:, 1, 2, 2] = -80
        tips[4:, 1, 1, 1], tips[4:, 1, 2, 1] = 4500, 4300
        notes = label(tips, valid, down, BOUNDS)
        self.assertEqual([(n["frame"], n["finger"]) for n in notes], [(1, 6), (4, 7)])

    def test_window_ends_with_the_press(self):
        tips, valid, down = hands()
        down[2, 21] = True
        tips[2, 1, 1, 2] = -80
        tips[3:, 1, 1, 0] = 9000
        row = distances(tips, valid, np.array(BOUNDS, float), down, 2, 21)
        self.assertEqual(row[6], 0)

    def test_depth_is_limited(self):
        tips, valid, down = hands()
        down[2:, 21] = True
        for z, expected in ((-150, 0), (-160, 10), (-400, None)):
            tips[2:, 1, 1, 2] = z
            row = distances(tips, valid, np.array(BOUNDS, float), down, 2, 21)
            self.assertEqual(row[6], expected)

    def test_resting_neighbour_and_sinking_frame(self):
        tips, valid, down = hands()
        down[2:, 21] = True
        tips[3:, 1, 1, 2] = -60  # presses from the frame after the onset
        tips[:, 1, 2] = 700, 4300, 0  # rests on the same key without pressing it
        row = distances(tips, valid, np.array(BOUNDS, float), down, 2, 21)
        self.assertEqual(row[6:8], [0, 40])
        (note,) = label(tips, valid, down, BOUNDS)
        self.assertEqual((note["finger"], note["gap"], sure(note)), (6, 40, True))
        tips[:, 1, 2, 2] = -1
        (note,) = label(tips, valid, down, BOUNDS)
        self.assertEqual((note["finger"], sure(note)), (6, False))
        self.assertFalse(sure({"finger": None, "distance": None, "gap": None}))

    def test_nothing_in_reach_or_hand_unseen(self):
        tips, valid, down = hands()
        down[2:, 60] = down[2:, 21] = True
        valid[:, 1] = False
        self.assertEqual([n["finger"] for n in label(tips, valid, down, BOUNDS)],
                         [None, None])

    def test_malformed_input(self):
        tips, valid, down = hands()
        flat = [(0, 1, 5, 5, 0)] * 88
        for bad in (
            (tips, valid, down[:-1], BOUNDS), (tips[:0], valid[:0], down[:0], BOUNDS),
            (tips.astype(float), valid, down, BOUNDS), (tips, valid[:, :1], down, BOUNDS),
            (tips, valid, down.astype(int), BOUNDS), (tips, valid, down, BOUNDS[::-1]),
            (tips, valid, down, flat), (tips, valid, down, BOUNDS[:-1]),
            (tips, valid, down, [(0, 1, 0, 1, float("nan"))] * 88),
            (tips, valid, down, [(*b[:4], 1e200) for b in BOUNDS]),
        ):
            with self.assertRaises(ValueError):
                label(*bad)

    def test_load(self):
        tips, valid, down = hands()
        down[1, 0] = down[2, 87] = True
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "piece.npz"
            np.savez(path, tips=tips, valid=valid, keys=np.packbits(down, axis=1))
            self.assertTrue((load(path)[2] == down).all())
            np.savez(path, tips=tips, valid=valid, keys=np.zeros((6, 12), np.uint8))
            with self.assertRaises(ValueError):
                load(path)


if __name__ == "__main__":
    unittest.main()
