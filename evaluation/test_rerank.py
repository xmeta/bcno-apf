import itertools
import unittest

try:
    import numpy as np
    import playable
    import rerank
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    rerank = None
try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(rerank, "needs numpy")
class Tests(unittest.TestCase):
    def test_the_best_sequences_are_those_of_a_full_search(self):
        rng = np.random.default_rng(0)
        for size in (1, 2, 3, 5):
            first, pair, triple = rng.normal(size=(size, 5)), rng.normal(size=(size, 5, 5)), rng.normal(size=(size, 5, 5, 5))

            def score(path):
                if size == 1:
                    return first[0][path[0]]
                return (first[0][path[0]] + pair[1][path[0], path[1]]
                        + sum(triple[t][path[t - 2], path[t - 1], path[t]] + pair[t][path[t - 1], path[t]]
                              for t in range(2, size)))
            truth = sorted((score(p) for p in itertools.product(range(5), repeat=size)), reverse=True)
            paths, scores = rerank.best(first, pair, triple, 10)
            np.testing.assert_allclose(scores, truth[:len(scores)])
            np.testing.assert_allclose([score(p) for p in paths], scores)
            self.assertEqual(len(scores), min(10, 5**size))
            self.assertEqual(len(set(map(tuple, paths))), len(paths))

    def test_travel_by_hand(self):
        # C D E with thumb, index, middle: the hand stays. Then thumb on G: four keys on.
        on, key = np.array([0, 1, 2, 3.]), np.array([60, 62, 64, 67])
        self.assertEqual(rerank.travel(on, key, np.array([0, 1, 2, 0])), (1, 4.))
        self.assertEqual(rerank.travel(on[:1], key[:1], np.array([0])), (0, 0.))

    def test_the_distance_is_that_on_the_real_keys_of_either_hand(self):
        def white(p):
            return p//12*7 + rerank.PLACE[p % 12]
        pitch = np.arange(21, 109)
        np.testing.assert_allclose(white(pitch) + white(124 - pitch), white(62)*2)  # a mirror, not a stretch
        on, real = np.arange(5.), np.array([60, 61, 66, 71, 53])
        finger = np.array([0, 1, 2, 0, 4])
        # A left hand is given mirrored keys. On the real keys its thumb is the high side: key plus finger.
        self.assertAlmostEqual(rerank.travel(on, 124 - real, finger)[1], np.abs(np.diff(white(real) + finger)).sum())

    def test_a_pair_cut_apart_by_passages_is_still_counted(self):
        allowed = np.zeros((5, 5, 2*playable.WIDEST + 1), bool)
        at = rerank.FIELDS.index
        for onset in (0, 1):  # struck together, or while the first is still held
            rows = [(0, 9, 60, 0, 1), (onset, 9, 67, 0, 5)]
            finger = np.array([0, 4])
            found = rerank.whole_hands(rows, np.array([0, 0]), finger, allowed)
            self.assertEqual((found[at("held pairs")], found[at("pairs outside reach")]), (1, 1))
            alone = [rerank.one(np.array([r[0]], float), np.array([r[1]], float), np.array([r[2]]),
                                np.array([r[4] - 1]), finger[i:i + 1], allowed) for i, r in enumerate(rows)]
            self.assertEqual(sum(v[at("taken broken")] for v in alone), 0)  # passages of one note see nothing

    def test_a_reach_is_not_traded_for_probability(self):
        allowed = np.zeros((5, 5, 2*playable.WIDEST + 1), bool)
        allowed[0, 4, playable.WIDEST + 7] = True  # only thumb below little finger spans a fifth
        on, off, key, truth = np.zeros(2), np.ones(2), np.array([60, 67]), np.array([0, 4])
        first = np.zeros((2, 5))
        pair = np.zeros((2, 5, 5))
        pair[1][0, 1] = 5.  # the likeliest sequence cannot be held
        pair[1][0, 4] = 1.
        found = rerank.passage(on, off, key, truth, (first, pair, np.zeros((2, 5, 5, 5))), allowed)
        at = rerank.FIELDS.index
        self.assertEqual(found[1, 0.][0][at("right")], 1)
        self.assertEqual(found[1, 0.][0][at("taken broken")], 1)
        self.assertEqual(found[2, 0.][0][at("right")], 2)
        self.assertEqual(found[2, 0.][0][at("taken broken")], 0)
        self.assertEqual((found[2, 0.][0][at("within reach")], found[2, 0.][0][at("exact")]), (1, 1))
        np.testing.assert_array_equal(found[2, 0.][1], [0, 4])

    def test_fingers_given_without_a_list_are_counted_as_a_passage(self):
        allowed = np.zeros((5, 5, 2*playable.WIDEST + 1), bool)
        on, off, key, truth = np.zeros(2), np.ones(2), np.array([60, 67]), np.array([0, -1])
        found = dict(zip(rerank.FIELDS, rerank.one(on, off, key, truth, np.array([0, 4]), allowed)))
        self.assertEqual((found["known"], found["right"], found["taken broken"], found["within reach"]), (1, 1, 1, 0))
        self.assertEqual((found["labelled passages"], found["exact"], found["labelled notes"]), (0, 0, 0))

    def test_every_setting_is_reported(self):
        counts = np.zeros(len(rerank.FIELDS))
        counts[:2] = 10, 8
        settings = [rerank.PRESENT, rerank.REPAIRED, *((k, w) for k in rerank.KS for w in rerank.WEIGHTS)]
        tables = {"n": {s: {"PDMX": {"g": counts}} for s in settings}}
        lines = list(rerank.report(tables))
        self.assertEqual(sum("PDMX" in s for s in lines), len(settings))
        self.assertTrue(lines[0].startswith("n marginal "))

    @unittest.skipUnless(torch, "needs torch")
    def test_the_scores_are_those_that_predict_uses(self):
        import encoder_study
        import joint_model
        from test_joint_model import piece
        torch.manual_seed(0)
        model = joint_model.Joint(16, 1).eval()
        rows = piece(120, 3)
        given = joint_model.predict(model, rows)[2]
        seen = 0
        for _, notes, scores in rerank.crf_scores(model, rows, False):
            found = encoder_study.marginals(*(torch.tensor(s).float() for s in scores)).numpy()
            np.testing.assert_allclose(found, given[notes], atol=1e-4)
            seen += len(notes)
        self.assertEqual(seen, len(rows))


if __name__ == "__main__":
    unittest.main()
