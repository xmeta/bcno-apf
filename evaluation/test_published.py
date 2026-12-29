import unittest
import unittest.mock

try:
    import numpy as np
    import published
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    published = None


@unittest.skipUnless(published, "needs numpy")
class Tests(unittest.TestCase):
    rows = [(0, 1, 60, 0, 1), (0.01, 1, 64, 0, 3), (0, 1, 48, 1, 5), (1, 2, 62, 0, 0), (1, 2, 50, 1, -1)]

    def test_only_known_fingers_count_and_the_hand_sign_is_ignored(self):
        np.testing.assert_array_equal(published.count(self.rows, [1, 2, -5, 1, -1]), [3, 3, 3, 2])

    def test_a_broken_prediction_is_refused(self):
        for bad in ([1], 1, [1, 2, 3, 4], [1, 2, 3, 4, 5, 1], [[1, 2, 3, 4, 5]], [1, 2, 3, 4, 0],
                    [1, 2, 3, 4, -6], [1., 2., 3., 4., 5.], [1, 2, 3, 4, float("nan")], [True]*5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                published.count(self.rows, bad)

    def test_as_played_reaches_our_network(self):
        import joint_model
        items = [(kind, "g", self.rows, 1) for kind in ("PDMX", "PianoVAM")]
        answer = (None, None, np.eye(5)[[0]*len(self.rows)])
        for as_played, told in ((False, [True, False]), (True, [False, False])):
            with unittest.mock.patch.object(joint_model, "restore"), \
                    unittest.mock.patch.object(joint_model, "predict", return_value=answer) as predict:
                published.play(("network", items, as_played))
            self.assertEqual([c.args[2] for c in predict.call_args_list], told)

    def test_the_predictor_gets_the_labelled_hands_and_grouped_chords_on_request(self):
        seen = []
        for grouped in (False, True):
            published.published(seen.append, self.rows, grouped)
        self.assertEqual([n[3] for n in seen[0]], [0, 0, 1, 0, 1])
        self.assertEqual([n[0] for n in seen[0][:2]], [0, 0.01])
        self.assertEqual([n[0] for n in seen[1][:2]], [0, 0])

    def test_every_system_is_reported_against_every_published_one(self):
        def table(right):
            return {kind: {"g": np.array([10, 10, 10, right], float)} for kind in ("PianoVAM", "PDMX")}
        tables = {"ours": table(8), **{name: table(6) for name in published.PUBLISHED}}
        lines = list(published.report(tables))
        for name in published.PUBLISHED:
            self.assertIn(f"leads over {name}", lines)
        self.assertTrue(any("mean of 2" in s and "80.00%  lead +20.00 to +20.00  ours" in s for s in lines))


if __name__ == "__main__":
    unittest.main()
