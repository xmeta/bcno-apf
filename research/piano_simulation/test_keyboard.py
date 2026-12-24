import unittest

from keyboard import BLACK, KeyboardGeometry


class KeyboardTest(unittest.TestCase):
    keyboard = KeyboardGeometry()

    def test_standard_sizes(self):
        k, notes = self.keyboard, range(21, 109)
        self.assertEqual(sum(k.is_black(n) for n in notes), 36)
        self.assertEqual(sum(not k.is_black(n) for n in notes), 52)
        # DIN 8996: 1227 mm (+4, -0) with machining allowance; ours has finished edges.
        self.assertAlmostEqual(k.width, 1.2266, 6)
        self.assertAlmostEqual(k.width + k.gap, 1.2272, 6)

    def test_distances_follow_white_keys_not_semitones(self):
        for note, millimetres in ((62, 23.6), (64, 47.2), (65, 70.8), (67, 94.4), (69, 118.0), (71, 141.6),
                                  (72, 165.2), (74, 188.8), (76, 212.4)):
            self.assertAlmostEqual(1000 * self.keyboard.distance(60, note), millimetres, 6)
        self.assertAlmostEqual(self.keyboard.distance(64, 65), self.keyboard.distance(60, 62), 9)
        for note in range(21, 97):
            self.assertAlmostEqual(self.keyboard.distance(note, note + 12), 0.1652, 9)

    def test_keys_do_not_overlap(self):
        for k in (self.keyboard, self.keyboard.scaled(0.9)):
            boxes = [part for n in range(k.lowest, k.highest + 1) for part in k.parts(n)]
            for i, a in enumerate(boxes):
                self.assertFalse(any(a.overlaps(b) for b in boxes[i + 1:]))

    def test_tails_are_equal_within_each_group(self):
        tail = {n: self.keyboard.parts(n)[1] for n in (60, 62, 64, 65, 67, 69, 71)}
        width = {n: t.right - t.left for n, t in tail.items()}
        self.assertLess(max(width[n] for n in (60, 62, 64)) - min(width[n] for n in (60, 62, 64)), 3e-4)
        self.assertLess(max(width[n] for n in (65, 67, 69, 71)) - min(width[n] for n in (65, 67, 69, 71)), 5e-4)
        self.assertGreater(min(width.values()), 0.012)

    def test_black_key_height(self):
        k = self.keyboard
        self.assertAlmostEqual(k.height(61, k.front(61)), 0.013)
        self.assertAlmostEqual(k.height(61, 0.145), 0.011)
        self.assertEqual(k.height(60, 0.1), 0)

    def test_bad_input(self):
        for change in ({"lowest": 22}, {"pitch": 0.02}, {"black_width": 0.03}, {"black_offsets": (0, 0)},
                       {"pitch": float("nan")}, {"gap": float("inf")}, {"black_length": float("inf")},
                       {"black_offsets": (0, 0, float("nan"), 0, 0)}, {"black_length": 1.0},
                       # Black keys pushed into each other.
                       {"black_offsets": (0.007, -0.007, 0, 0, 0)}):
            with self.assertRaises(ValueError):
                KeyboardGeometry(**change)
        with self.assertRaises(ValueError):
            self.keyboard.middle(20)


if __name__ == "__main__":
    unittest.main()
