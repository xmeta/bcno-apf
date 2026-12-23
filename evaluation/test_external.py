import unittest

from external import bootstrap, by_hand, evaluate, group_onsets


class ExternalTests(unittest.TestCase):
    def test_grouping_is_per_hand_and_anchored_to_first_onset(self):
        notes = [(1.0, 2.0, 60, 0), (1.02, 2.0, 64, 0), (1.04, 2.0, 67, 0), (1.01, 2.0, 40, 1)]
        self.assertEqual([n[0] for n in group_onsets(notes)], [1.0, 1.0, 1.04, 1.01])

    def test_by_hand_restores_input_order_and_sign(self):
        notes = [(2.0, 3.0, 60, 0), (1.0, 2.0, 40, 1), (1.0, 2.0, 62, 0), (1.0, 2.0, 60, 0)]
        self.assertEqual(by_hand(notes, lambda part, hand: list(range(1, len(part) + 1))),
                         [3, -1, 2, 1])
        with self.assertRaises(ValueError):
            by_hand(notes, lambda part, hand: [0] * len(part))

    def test_failures_count_as_incorrect(self):
        def segment(pitches):
            return [((float(i), i + 0.5, i + 0.5, p, 64), 1) for i, p in enumerate(pitches)]
        cases = [("a", segment([60, 62]), [1, None]), ("b", segment([64]), [1])]

        def partial(notes):
            if len(notes) == 1:
                raise ValueError
            return [1, 1]
        report = evaluate(cases, {"BEM-1": partial, "x": lambda n: [1] * len(n)}, 4)["raw"]
        self.assertEqual((report["BEM-1"]["accuracy"], report["x"]["accuracy"]), (0.25, 0.5))
        self.assertEqual(report["BEM-1"]["covered"], 1)
        self.assertEqual(report["x"]["accuracy_where_bem1_solves"], 1.0)

    def test_bootstrap_of_constant_difference(self):
        self.assertEqual(bootstrap([2, 2], [1, 1], [10, 10], draws=100), (0.1, 0.1))


if __name__ == "__main__":
    unittest.main()
