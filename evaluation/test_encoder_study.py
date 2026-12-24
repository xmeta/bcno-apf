import importlib.util
import itertools
import json
import os
import random
import tempfile
import types
import unittest
from pathlib import Path

BIN = os.getenv("BCNO_BIN")
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import numpy as np
    import torch
    import encoder_study as study
    import hand_model
    torch.set_num_threads(1)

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
        def pad(v, fill=0):
            return torch.cat([v, torch.full((1, 9, *v.shape[2:]), fill, dtype=v.dtype)], 1)
        for kind in KINDS:
            torch.manual_seed(1)
            model = study.Tagger(kind, 32, 2).eval()
            short = model(x, index, on, off, pitch, mask)[0]
            for fill in (0, 3):
                noisy = pad(x, fill).requires_grad_()
                long = model(noisy, pad(index), pad(on, fill), pad(off, fill), pad(pitch, fill),
                             pad(mask))[0][:, :20]
                self.assertTrue(torch.allclose(short, long, atol=1e-5), (kind, fill))
                long.square().sum().backward()
                self.assertGreater(noisy.grad[:, :20].abs().max(), 0, kind)
                self.assertEqual(noisy.grad[:, 20:].abs().max(), 0, kind)

    def test_every_encoder_learns_and_predicts(self):
        data = [[(i*.2, i*.2 + .1, 60 + i % 5, 0, i % 5 + 1) for i in range(300)]]
        for kind in KINDS:
            options = types.SimpleNamespace(seed=0, device="cpu", encoder=kind, width=32, layers=2,
                                            rate=3e-3, epochs=20, chunk=48, warm=5,
                                            across=False)
            model = study.train(data, options)
            guess = study.predict(model, data[0], "cpu")
            self.assertGreater((guess.argmax(-1) == np.arange(300) % 5).mean(), .9, kind)

    def test_other_hand_is_seen_in_the_frame_of_this_one(self):
        # The right hand's finger depends only on which key the left hand holds.
        data, rng = [], random.Random(0)
        for i in range(400):
            low = rng.random() < .5
            data += [(i*.5, i*.5 + .4, 30 + 25*low, 1, 3), (i*.5 + .1, i*.5 + .4, 64, 0, 2 + 2*low)]
        options = types.SimpleNamespace(seed=0, device="cpu", encoder="conv", width=32, layers=2,
                                        rate=3e-3, epochs=100, chunk=48, warm=5, across=True)
        model = study.train([data], options)
        guess = study.predict(model, data, "cpu").argmax(-1) + 1
        self.assertGreater(np.mean([g == r[4] for g, r in zip(guess, data)]), .95)
        # Reflecting the keyboard swaps the hands and keeps what the network sees.
        mirrored = [(a, b, 124 - p, 1 - h, f) for a, b, p, h, f in data]
        ways = [{notes[0][2]: study.across(notes, other).tolist()
                 for _, notes, _, other in study.both(r)} for r in (data, mirrored)]
        self.assertEqual(*ways)

    @unittest.skipUnless(BIN, "needs BCNO_BIN")
    def test_cli_agrees_with_torch(self):
        rng = np.random.default_rng(3)
        # One line per hand, so that the hand limits leave every finger free.
        data = []
        for hand, low in ((0, 60), (1, 48)):
            at = np.cumsum(rng.integers(17, 600, 300))
            data += [(int(a), int(a) + 15, low + int(p), hand, 1)
                     for a, p in zip(at, rng.integers(0, 12, 300))]
        data = [(a/1000, b/1000, *rest) for a, b, *rest in sorted(data)]
        models = []
        for seed, (kind, beside) in enumerate(itertools.product(("lstm", "mixed"), (0, 1))):
            torch.manual_seed(seed)
            model = study.Tagger(kind, 32, 2, study.INPUTS + study.ACROSS*beside).eval()
            with torch.no_grad():
                for p in (model.pair, model.near, model.triple, model.any):
                    p.normal_(0, .2)
                if kind == "mixed":
                    for p in model.encoder.relation.parameters():
                        p.normal_(0, .5)
                model.outer.weight *= 30 if kind == "lstm" else 3
            models.append(model)
        parts = list(hand_model.passages(data))
        with tempfile.TemporaryDirectory() as tmp:
            path, light = Path(tmp)/"model", Path(tmp)/"weights"
            light.write_text("BEM-1-semitone-v2 0 0 0 0 0 0 0 0 1\n")
            for group in ([0], [1], [2], [3], [0, 3]):
                path.write_text(study.join([study.section(models[i]) for i in group]))
                p = sum(np.concatenate([study.predict(models[i], part, "cpu") for part in parts])
                        for i in group)/len(group)
                found, _ = hand_model.ask(BIN, data, [
                    "--split-midi", "60", "--history-model", path, "--weights", light])
                found = np.abs(found) - 1
                lost = p.max(-1) - p[np.arange(len(p)), found]
                self.assertGreater(np.median(p.max(-1) - p.min(-1)), .3)
                # Costs are rounded to a thousandth, and the light weight adds a little.
                self.assertLess(lost.max(), .02, group)
                self.assertGreater((lost == 0).mean(), .9, group)
            good = path.read_text()
            for bad in (good + "1\n", good[:-30], good.replace("\n2\n", "\n0\n", 1),
                        good.replace("lstm 16 2 0", "lstm 16 2 2"),
                        good.replace("mixed 32 2 8 1", "mixed 32 2 5 1"),
                        good.replace("mixed 32 2 8 1", "mixed 32 2 0 1")):
                path.write_text(bad)
                _, tally = hand_model.ask(BIN, data[:4], ["--split-midi", "60",
                                                          "--history-model", path])
                self.assertEqual(tally["failed"], 1)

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

    def test_report_refuses_runs_on_other_input(self):
        works = {f"p{i}": dict(work=f"w{i}", player="a", train=True) for i in range(6)}
        data = {k: [(*r[:4], r[4]) for r in rows(20 + i, i)] for i, k in enumerate(works)}
        rng = np.random.default_rng(0)

        def save(out, name, data=data, works=works, change=None):
            arrays = {k: rng.random((len(v), 5)) for k, v in data.items()}
            arrays |= {k + "/finger": np.array([r[4] - 1 for r in v]) for k, v in data.items()}
            arrays["identity"] = json.dumps(study.identity(data, works))
            if change:
                change(arrays)
            np.savez(out/f"{name}.npz", **arrays)
        # Same shapes throughout: only the content or the order differs.
        swapped = {**data, "p0": [data["p0"][1], data["p0"][0], *data["p0"][2:]]}
        moved = {**works, "p5": {**works["p5"], "work": "w4"}}
        fewer = {k: v for k, v in data.items() if k != "p3"}
        relabelled = {**data, "p1": [(*r[:4], r[4] % 5 + 1) for r in data["p1"]]}

        def label(arrays):
            arrays["p2/finger"] = np.roll(arrays["p2/finger"], 1)

        def shape(arrays):
            arrays["p2"] = arrays["p2"][:-1]
        cases = [dict(data=swapped), dict(data=relabelled), dict(works=moved),
                 dict(data=fewer, works={k: works[k] for k in fewer}), dict(change=label),
                 dict(change=shape), dict(change=lambda a: a.pop("p4")),
                 dict(change=lambda a: a.pop("identity"))]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            save(out, "a")
            save(out, "b")
            self.assertEqual(list(study.read_runs(out, ["a", "b"], works)), ["a", "b"])
            for i, case in enumerate(cases):
                save(out, "c", **case)
                for names in (["a", "c"], ["c", "a"]):
                    with self.assertRaises(ValueError, msg=(i, names)):
                        study.read_runs(out, names, works)
            with self.assertRaises(ValueError):
                study.read_runs(out, ["a"], moved)


if __name__ == "__main__":
    unittest.main()
