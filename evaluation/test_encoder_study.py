import importlib.util
import itertools
import random
import types
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import numpy as np
    import torch
    import encoder_study as study

KINDS = ("lstm", "conv", "attn", "graph", "mixed", "joined")


def rows(size, seed=0):
    rng = np.random.default_rng(seed)
    on = np.cumsum(rng.choice([0, .1, .3], size))
    return [(a, a + .2, int(p), int(h), int(f)) for a, p, h, f in zip(
        on, rng.integers(40, 90, size), rng.integers(0, 2, size), rng.integers(0, 6, size))]


@unittest.skipUnless(HAS_TORCH, "needs torch")
class EncoderStudyTest(unittest.TestCase):
    def test_marginals_match_enumeration(self):
        torch.manual_seed(0)
        for size in (1, 2, 4):
            first, pair, triple = (torch.randn(size, *[5]*k).double() for k in (1, 2, 3))
            expected = torch.zeros(size, 5).double()
            for path in itertools.product(range(5), repeat=size):
                value = first[0, path[0]]
                for t in range(1, size):
                    value = value + pair[t][path[t-1], path[t]]
                    if t > 1:
                        value = value + triple[t][path[t-2], path[t-1], path[t]]
                for t, f in enumerate(path):
                    expected[t, f] += value.exp()
            expected /= expected.sum(-1, keepdim=True)
            found = study.marginals(first, pair, triple)
            self.assertTrue(torch.allclose(found, expected, atol=1e-6), size)

    def test_padding_does_not_change_scores(self):
        item = next(study.batches([study.sequence([(i*10**5, i*10**5 + 10**5, 60 + i % 7)
                                                   for i in range(20)], np.ones(20, int))],
                                  random.Random(0), 96, "cpu"))
        x, index, _, on, off, pitch, mask = item
        def pad(v):
            return torch.cat([v, torch.zeros(1, 9, *v.shape[2:], dtype=v.dtype)], 1)
        for kind in KINDS:
            torch.manual_seed(1)
            model = study.Tagger(kind, 32, 2).eval()
            if model.encoder.lstm:  # reads backward from the padding, as in recurrent_model
                continue
            short = model(x, index, on, off, pitch, mask)[0]
            long = model(*(pad(v) for v in (x, index, on, off, pitch, mask)))[0][:, :20]
            self.assertTrue(torch.allclose(short, long, atol=1e-5), kind)

    def test_every_encoder_learns_and_predicts(self):
        data = [[(i*.2, i*.2 + .1, 60 + i % 5, 0, i % 5 + 1) for i in range(300)]]
        for kind in KINDS:
            options = types.SimpleNamespace(seed=0, device="cpu", encoder=kind, width=32, layers=2,
                                            rate=3e-3, epochs=20, chunk=48, warm=5)
            model = study.train(data, options)
            guess = study.predict(model, data[0], "cpu")
            self.assertGreater((guess.argmax(-1) == np.arange(300) % 5).mean(), .9, kind)

    def test_folds_keep_works_and_players_together(self):
        works = {f"p{i}": dict(work=f"w{i % 6}", player="a", train=True) for i in range(12)}
        works |= {f"fe{i:03d}": dict(work=f"w{i % 9}", player=f"q{i % 7}", train=i < 20)
                  for i in range(25)}
        result = study.folds(works)
        self.assertEqual(sorted(k for f in result for k in f),
                         sorted(k for k, v in works.items() if v["train"]))
        for kind, keep in (("work", ""), ("player", "fe")):
            homes = {}
            for i, fold in enumerate(result):
                for k in fold:
                    if k.startswith(keep):
                        homes.setdefault(works[k][kind], set()).add(i)
            self.assertTrue(all(len(v) == 1 for v in homes.values()), kind)


if __name__ == "__main__":
    unittest.main()
