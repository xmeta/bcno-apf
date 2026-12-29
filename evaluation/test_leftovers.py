import unittest

try:
    import numpy as np
    import leftovers
    import playable
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    leftovers = None


@unittest.skipUnless(leftovers, "needs numpy")
class Tests(unittest.TestCase):
    def found(self, rows):
        allowed = np.zeros((5, 5, 2*playable.WIDEST + 1), bool)
        for a in range(5):
            for b in range(5):
                if a != b:  # up to an octave, in the order of the fingers
                    lo, hi = (0, 12) if b > a else (-12, 0)
                    allowed[a, b, playable.WIDEST + lo:playable.WIDEST + hi + 1] = True
        return dict(zip(leftovers.WHAT, leftovers.left_over(rows, allowed)))

    def test_a_bad_label_alone_is_not_left_over(self):
        found = self.found([(0, 1, 60, 0, 5), (0, 1, 67, 0, 1)])
        self.assertEqual((found["held pairs"], found["outside reach by the labels"],
                          found["outside reach at best"]), (1, 1, 0))

    def test_what_no_fingers_reach_is_described(self):
        found = self.found([(0, 1, 40, 0, 1), (.01, 1, 70, 0, 0)])
        self.assertEqual([found[w] for w in leftovers.WHAT[2:8]], [1, 0, 1, 1, 1, 0])
        found = self.found([(0, 1.1, 40, 0, 1), (1, 2, 70, 0, 2)])
        self.assertEqual((found["struck together"], found["brief overlap"], found["an unknown finger"]), (0, 1, 0))

    def test_known_pairs_are_counted_apart(self):
        found = self.found([(0, 1, 40, 0, 1), (0, 1, 70, 0, 0)])
        self.assertEqual((found["known pairs"], found["known outside reach at best"], found["outside reach at best"]),
                         (0, 0, 1))
        found = self.found([(0, 1, 40, 0, 1), (0, 1, 70, 0, 5)])
        self.assertEqual((found["known pairs"], found["known outside reach at best"]), (1, 1))

    def test_six_held_keys_cannot_all_be_fingered(self):
        found = self.found([(0, 1, 60 + k, 0, 0) for k in range(6)])
        self.assertGreater(found["outside reach at best"], 0)
        self.assertGreater(found["more than five held"], 0)

    def test_every_set_has_a_line(self):
        counts = np.array([10, 1, 4, 0, 0, 3, 0, 0, 5, 1.])
        out = list(leftovers.lines({"PDMX": counts, "PianoVAM": np.zeros(10)}))
        self.assertIn("Over known pairs: 20.00% by the labels, 20.00% at best; over the others 60.00%", out[0])
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].startswith("PDMX:"))


if __name__ == "__main__":
    unittest.main()
