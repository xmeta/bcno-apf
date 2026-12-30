import unittest

try:
    import numpy as np
    import topk
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    topk = None
try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipUnless(topk, "needs numpy")
class Tests(unittest.TestCase):
    rows = [(0, 1, 60, 0, 1), (1, 2, 62, 0, 3), (2, 3, 64, 0, 5), (3, 4, 65, 0, 0), (4, 5, 67, 1, -1)]

    def test_ranks_and_mrr_by_hand(self):
        p = [[.5, .2, .1, .1, .1], [.4, .3, .2, .05, .05], [.3, .3, .2, .1, .1], [.2]*5, [.2]*5]
        # Ranks of the truth 1, 3 and 5: the last ties with finger 4, which is lower and goes first.
        np.testing.assert_allclose(topk.count(self.rows, p)[:6], [3, 1, 1, 1, 2, 1 + 1/3 + 1/5])

    def test_the_probabilities_are_judged_by_hand(self):
        rows = [(0, 1, 60, 0, 1), (1, 2, 62, 0, 2)]
        p = [[.75, .25, 0, 0, 0], [.95, .05, 0, 0, 0]]
        found = topk.count(rows, p)
        self.assertAlmostEqual(found[6], -np.log(.75) - np.log(.05))
        self.assertAlmostEqual(found[7], 2*.25**2 + 2*.95**2)
        # One bin is right with .75, the other wrong with .95.
        self.assertAlmostEqual(topk.calibration_error(found), (.25 + .95)/2)
        self.assertAlmostEqual(topk.count(rows, [[0, 1, 0, 0, 0]]*2)[6], -np.log(topk.FLOOR))
        np.testing.assert_array_equal(topk.count(rows, p, True)[6:], 0)

    def test_ties_go_to_the_lower_finger(self):
        rows = [(0, 1, 60, 0, f) for f in range(1, 6)]
        np.testing.assert_allclose(topk.count(rows, [[.2]*5]*5)[:6], [5, 1, 1, 2, 3, 1 + 1/2 + 1/3 + 1/4 + 1/5])

    def test_an_unlisted_finger_is_a_miss_and_the_prediction_is_counted_apart(self):
        rows = self.rows[:2]
        p = [[0, 1, 0, 0, 0], [0, 0, .6, .4, 0]]
        np.testing.assert_allclose(topk.count(rows, p, True, [-1, 4])[:8], [2, 1, 1, 1, 1, 1, 0, 0])
        self.assertGreater(topk.count(rows, p)[5], 1)

    def test_no_known_finger_counts_nothing(self):
        np.testing.assert_array_equal(topk.count(self.rows[3:], [[.2]*5]*2), np.zeros(38))
        np.testing.assert_array_equal(topk.count([], np.zeros((0, 5))), np.zeros(38))

    def test_broken_probabilities_are_refused(self):
        good = [[.2]*5]*len(self.rows)
        for bad in (good[1:], [[.25]*4]*5, [[.3]*5]*5, [[float("nan")]*5]*5, [[1.2, -.2, 0, 0, 0]]*5, .2):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                topk.count(self.rows, bad)

    def test_the_beam_shares_count_a_sequence_once(self):
        p = topk.beam_probabilities([[0, 1], [0, 2], [0, 1]], [np.log(.6), np.log(.2), np.log(.6)])
        np.testing.assert_allclose(p, [[1, 0, 0, 0, 0], [0, .75, .25, 0, 0]])

    def test_every_metric_is_reported_on_the_same_notes(self):
        def table(hits):
            return {k: {"g": np.array([10, *[hits]*7, *[0]*30], float)} for k in ("PianoVAM", "PDMX")}
        lines = list(topk.report({"theirs": table(6), "ours": table(8)}, ["ours"]))
        for metric in topk.METRICS:
            self.assertTrue(any(s.startswith(metric) and "lead +0.2000 to +0.2000  ours over theirs" in s for s in lines))
        for s in lines:
            if "lead" in s:
                self.assertEqual("lower is better" in s, s.split()[0] in ("nll", "brier"), s)
        self.assertTrue(all("lower is better" in s for s in lines if s.startswith("ece")))
        with self.assertRaises(ValueError):
            list(topk.report({"theirs": table(6), "ours": {k: {"g": np.array([9.]*38)} for k in ("PianoVAM", "PDMX")}},
                             ["ours"]))

    def test_systems_on_other_denominators_are_refused(self):
        def table(notes, group="g"):
            return {"PDMX": {group: np.array([notes, 0, 0, 0, 0, 0.])}}
        topk.same_denominators({"a": table(3), "b": table(3)})
        for other in (table(2), table(3, "h"), {"PianoVAM": table(3)["PDMX"]}):
            with self.assertRaises(ValueError):
                topk.same_denominators({"a": table(3), "b": other})

    def test_the_saved_file_names_its_code_and_inputs(self):
        import pathlib
        import types
        here = pathlib.Path(__file__)
        found = topk.made_by(types.SimpleNamespace(labels=here, works=here, unrecorded=True, as_played=False))
        self.assertIn("topk.py", found["code"])
        self.assertEqual((found["labels"], found["unrecorded"], found["bootstrap"]["seed"]),
                         (topk.external.digest(here), True, 42))

    @unittest.skipUnless(torch, "needs torch")
    def test_top1_of_ours_is_by_marginals_not_the_likeliest_sequence(self):
        import encoder_study
        # Two notes: the likeliest pair starts with finger 1, but finger 2 has more in all.
        first, pair = torch.zeros(2, 5), torch.full((2, 5, 5), -50.)
        for a, b, p in ((0, 0, .4), (1, 1, .3), (1, 2, .3)):
            pair[1, a, b] = np.log(p)
        p = encoder_study.marginals(first, pair, torch.zeros(2, 5, 5, 5)).numpy()
        self.assertEqual(divmod(int(pair[1].argmax()), 5), (0, 0))
        rows = [(0, 1, 60, 0, 2), (1, 2, 62, 0, 2)]
        np.testing.assert_allclose(topk.count(rows, p)[:3], [2, 1, 1])

    @unittest.skipUnless(torch, "needs torch")
    def test_the_sequences_are_scored_as_the_search_scored_them(self):
        nn = torch.nn
        torch.manual_seed(0)

        # The decoder of the upstream clone in small: one LSTM step per note after the last finger.
        class Decoder:
            class_embedding, ar_lstm, FC = nn.Embedding(5, 4), nn.LSTM(8, 6, batch_first=True), nn.Linear(6, 5)

        class Model:
            decoder = Decoder
            embedding = staticmethod(lambda notes, onsets, durations, x_lengths: notes.repeat(1, 1, 4))
            encoder = staticmethod(lambda x, x_lengths, edge_list: x)

            def decode_with_beam(self, x, onsets, durations, lengths, graph, beam_k):
                d, state, beams = self.decoder, x.repeat(1, 1, 4), [([], 0., None)]
                for i in range(x.shape[1]):
                    grown = []
                    for path, score, hidden in beams:
                        previous = d.class_embedding(torch.tensor(path[-1])) if path else torch.zeros(4)
                        out, hidden = d.ar_lstm(torch.cat((state[0, i], previous))[None, None], hidden)
                        logs = torch.log_softmax(d.FC(out[0, 0]), 0)
                        grown += [(path + [f], score + float(logs[f]), hidden) for f in range(5)]
                    beams = sorted(grown, key=lambda b: -b[1])[:beam_k]
                return [b[0] for b in beams]

        class Misordered(Model):
            def decode_with_beam(self, *args, **kwargs):
                return super().decode_with_beam(*args, **kwargs)[::-1]

        with self.assertRaises(ValueError):
            topk.decode(Misordered(), torch.rand(1, 6, 1), None, beam=4)
        for size in (6, 1):
            found = topk.decode(Model(), torch.rand(1, size, 1), None, beam=4)
            np.testing.assert_allclose(found["beam"].sum(1), 1)
            np.testing.assert_allclose(found["step"].sum(1), 1, atol=1e-5)
            self.assertEqual(found["best"].shape, (size,))
        x = torch.rand(1, 6, 1)
        paths = Model().decode_with_beam(x, x, x, None, None, beam_k=4)
        alone = []
        for path in paths:
            hidden, previous, total = None, torch.zeros(4), 0.
            for i, f in enumerate(path):
                out, hidden = Decoder.ar_lstm(torch.cat((x[0, i].repeat(4), previous))[None, None], hidden)
                total += float(torch.log_softmax(Decoder.FC(out[0, 0]), 0)[f])
                previous = Decoder.class_embedding(torch.tensor(f))
            alone.append(total)
        with torch.no_grad():
            weight = np.exp(np.array(alone) - max(alone))
        expected = np.stack([(weight/weight.sum()) @ (np.array(paths) == f) for f in range(5)], 1)
        np.testing.assert_allclose(topk.decode(Model(), x, None, beam=4)["beam"], expected, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
