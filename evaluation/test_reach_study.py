import unittest

try:
    import numpy as np
    import playable
    import reach_study
except ModuleNotFoundError as error:
    if error.name not in ("numpy", "torch"):
        raise
    reach_study = None


def piece(finger):
    """Two hands, each holding two keys at a time; the right hand plays high."""
    rows = []
    for t in range(40):
        rows += [(t, t + .9, 40, 1, finger[0]), (t, t + .9, 43, 1, finger[1]),
                 (t, t + .9, 72, 0, finger[2]), (t, t + .9, 76, 0, finger[3])]
    return rows


@unittest.skipUnless(reach_study, "needs numpy and torch")
class ReachStudyTest(unittest.TestCase):
    def setUp(self):
        self.data = {"fe000": piece((5, 3, 1, 3)), "fe001": piece((5, 3, 1, 3)), "vam": piece((5, 0, 1, 3))}
        self.held = [["fe000", "vam"], ["fe001"]]

    def test_hidden_fingers_follow_the_pattern(self):
        finger = np.array([1, 2, 3, 4, 5])
        out = reach_study.hide(finger, np.array([True, False, False]), 2)
        np.testing.assert_array_equal(out, [1, 0, 3, 4, 0])

    def test_visible_notes_keep_their_hand_in_every_way(self):
        rows = self.data["fe000"]
        hand = np.array([r[3] for r in rows])
        signed = np.where(hand, -1, 1)*np.array([r[4] for r in rows])
        signed[::5] = 0
        allowed = playable.reaches([self.data["fe001"]])
        # A network that is wrong about every note: only the hidden ones may follow it.
        found = reach_study.ways(rows, signed, np.where(hand, -5., 5.), allowed)
        self.assertEqual(list(found), ["vote", "vote, reachable", "network", "network, reachable"])
        for guess in found.values():
            np.testing.assert_array_equal(guess[signed != 0], hand[signed != 0])
        np.testing.assert_array_equal(found["network"][signed == 0], 1 - hand[signed == 0])
        np.testing.assert_array_equal(found["network, reachable"], hand)

    def test_a_given_hand_is_never_moved_however_many_reaches_it_breaks(self):
        allowed = playable.reaches([self.data["fe001"]])
        # Both hands would rather not: the third right note breaks two reaches, more than the odds that
        # once held it in its hand could outweigh.
        rows = [(0, 1, 72, 0, 1), (0, 1, 76, 0, 3), (0, 1, 30, 0, 5), (0, 1, 33, 1, 0)]
        moved = playable.share(rows, np.array([-20., -20., -20., -2.]), allowed)
        self.assertEqual(moved[2], 1)
        kept = playable.share(rows, np.array([-20., -20., -20., -2.]), allowed, fixed=[0, 0, 0, -1])
        np.testing.assert_array_equal(kept, [0, 0, 0, 1])
        signed = np.array([1, 3, 5, 0])
        found = reach_study.ways(rows, signed, np.full(4, -2.), allowed)
        np.testing.assert_array_equal(found["network, reachable"], kept)

    def test_network_scores_must_be_one_finite_number_for_each_note(self):
        good = {f"{k}/left": np.zeros(len(rows)) for k, rows in self.data.items()}
        self.assertEqual(set(reach_study.left_odds("n", good, self.data, self.held)), set(self.data))
        for bad in (np.zeros(3), np.zeros((160, 1)), np.full(160, np.nan)):
            with self.assertRaises(ValueError):
                reach_study.left_odds("n", good | {"vam/left": bad}, self.data, self.held)

    def test_the_hand_report_counts_wrong_hands(self):
        networks = {k: np.array([5. if r[3] else -5. for r in rows]) for k, rows in self.data.items()}
        lines = list(reach_study.hand_study(self.data, None, self.held, networks))
        self.assertIn("25.00% of its notes", lines[0])
        self.assertTrue(any(s.startswith("FurElise, network: wrong hand 0.00%") for s in lines), lines)
        self.assertTrue(any(s.startswith("FurElise, true hand: outside") for s in lines), lines)
        self.assertTrue(any(s.startswith("PianoVAM, vote:") for s in lines), lines)

    def test_a_union_allows_what_any_source_allows(self):
        near, far = piece((5, 3, 1, 3)), [(*r[:2], r[2] + (8 if r[2] == 76 else 0), *r[3:]) for r in piece((5, 3, 1, 3))]
        made = reach_study.tables({"fe000": near}, {"printed_0_0": far})
        union = made["FurElise or SKY or printed"]
        self.assertFalse(made["FurElise (present)"][0, 2, 12 + playable.WIDEST])
        self.assertTrue(union[0, 2, 12 + playable.WIDEST])
        self.assertTrue(union[0, 2, 4 + playable.WIDEST])
        self.assertEqual(reach_study.span(union, 1, 3), 12)
        lines = list(reach_study.table_lines([made], {(name, "PDMX"): np.ones(10) for name in made}))
        self.assertEqual(len(lines), 1 + 2*len(made))


if __name__ == "__main__":
    unittest.main()
