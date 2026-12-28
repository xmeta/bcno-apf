import unittest

try:
    import numpy as np
    import overall
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    overall = None


@unittest.skipUnless(overall, "needs numpy")
class Tests(unittest.TestCase):
    def test_what_counts(self):
        rows = [(0, 1, 60, 0, 1), (0, 1, 50, 1, 2), (1, 2, 62, 0, 0), (1, 2, 52, 1, -1), (2, 3, 64, 0, 3)]
        own = np.eye(5)[[0, 1, 0, 0, 2]]
        # The third note says nothing, the fourth only its hand; the fifth is given to the wrong hand.
        self.assertEqual(overall.tally(rows, [-1, 1, 1, 1, 1], own), (4, 3, 3, 2))

    def table(self, vam, sky, mosa):
        return {"PianoVAM": {"a": (100, 90, 100, vam), "b": (300, 270, 300, 3*vam)},
                "SKY-Piano": {"c": (10, 9, 10, sky)}, "MOSA": {"d": (50, mosa, 0, 0)}}

    def test_every_data_set_counts_the_same(self):
        rows = overall.summarize({"old": self.table(60, 5, 40), "new": self.table(50, 8, 45)}, np.random.default_rng(0))
        found = {(what, kind, name): (rate, low, high) for what, kind, name, rate, low, high in rows}
        self.assertNotIn(("hand and finger", "MOSA", "new"), found)
        self.assertAlmostEqual(found["hand and finger", "mean", "old"][0], (.6 + .5)/2)
        self.assertAlmostEqual(found["hand and finger", "mean", "new"][0], (.5 + .8)/2)
        np.testing.assert_allclose(found["hand and finger", "mean", "new"][1:], .1)
        self.assertAlmostEqual(found["hand", "mean", "new"][0], (.9 + .9 + .9)/3)
        self.assertEqual(found["hand", "mean", "old"][1:], (0, 0))

    def test_runs_on_other_notes_are_refused(self):
        other = self.table(50, 8, 45)
        other["SKY-Piano"]["c"] = (11, 9, 11, 8)
        with self.assertRaisesRegex(ValueError, "same notes"):
            overall.summarize({"old": self.table(60, 5, 40), "new": other}, np.random.default_rng(0))


if __name__ == "__main__":
    unittest.main()
