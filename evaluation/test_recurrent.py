import importlib.util
import itertools
import math
import os
import random
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from external import name, path_breaks
from predict import score
from test_oracle import bem_cost
from test_window import BLACK, annotate, features, step

BIN = os.getenv("BCNO_BIN")
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def random_model(rng, members, hidden, layers, scale=1.):
    """Rows of a model file after its header, as described in src/bem/recurrent.rs."""
    def draw(n, spread):
        return [round(rng.gauss(0, spread), 5) for _ in range(n)]
    rows = []
    for _ in range(members):
        rows += [draw(98*96, .15), draw(96, .3)]
        for layer in range(layers):
            for _ in range(2):
                width = 2*hidden if layer else 96
                rows += [draw(width*4*hidden, .3), draw(hidden*4*hidden, .5), draw(4*hidden, .5)]
        rows += [draw(2*hidden*30, 2*scale), draw(30, .5)]
    return rows + [draw(2*49*4*25, scale), draw(49*125, scale)]


def dense(x, weights, bias):
    size = len(bias)
    return [b + math.fsum(v*weights[i*size + j] for i, v in enumerate(x))
            for j, b in enumerate(bias)]


def sigmoid(v):
    return 1/(1 + math.exp(-v))


def lstm(rows, by_input, by_state, bias):
    size = len(bias)//4
    state, cell, out = [0.]*size, [0.]*size, []
    for x in rows:
        a, b = dense(x, by_input, bias), dense(state, by_state, [0.]*len(bias))
        gates = [u + v for u, v in zip(a, b)]
        for h in range(size):
            i, f, g, o = (gates[k*size + h] for k in range(4))
            cell[h] = sigmoid(f)*cell[h] + sigmoid(i)*math.tanh(g)
            state[h] = sigmoid(o)*math.tanh(cell[h])
        out.append(list(state))
    return out


def chain(rows, sizes, notes, onsets):
    """(first[f], pair[t][g][f], triple[t][e][g][f]) in double precision."""
    members, _, layers = sizes
    rows = iter(rows)
    outputs = []
    for _ in range(members):
        inner = next(rows), next(rows)
        x = [[max(0, v) for v in dense(features(notes, onsets, t), *inner)]
             for t in range(len(notes))]
        for _ in range(layers):
            ahead = lstm(x, *(next(rows) for _ in range(3)))
            back = lstm(x[::-1], *(next(rows) for _ in range(3)))[::-1]
            x = [a + b for a, b in zip(ahead, back)]
        outer = next(rows), next(rows)
        outputs.append([dense(v, *outer) for v in x])
    mean = [[math.fsum(o[t][i] for o in outputs)/members for i in range(30)]
            for t in range(len(notes))]
    pairs, triples = next(rows), next(rows)
    pair, triple = [None], [None, None]
    for t in range(1, len(notes)):
        (on0, _, p0), (on, _, p) = notes[t-1], notes[t]
        at = (((on0 == on)*49 + step(p0, p))*4 + 2*(p0 % 12 in BLACK) + (p % 12 in BLACK))*25
        pair.append([[mean[t][f] + mean[t][5 + 5*g + f] + pairs[at + 5*g + f]
                      - 6*(on0 == on and f <= g) for f in range(5)] for g in range(5)])
        if t > 1:
            at = step(notes[t-2][2], p)*125
            triple.append([[[triples[at + 25*e + 5*g + f] for f in range(5)] for g in range(5)]
                           for e in range(5)])
    return mean[0][:5], pair, triple


def probabilities(scores, pins, size):
    """Probability of each finger on each note, from every path that keeps the pins."""
    first, pair, triple = scores
    values = {}
    for path in itertools.product(*([p - 1] if p else range(5) for p in pins)):
        values[path] = (first[path[0]]
                        + sum(pair[t][path[t-1]][path[t]] for t in range(1, size))
                        + sum(triple[t][path[t-2]][path[t-1]][path[t]] for t in range(2, size)))
    top = max(values.values())
    total = math.fsum(math.exp(v - top) for v in values.values())
    result = [[0.]*5 for _ in range(size)]
    for path, v in values.items():
        for t, f in enumerate(path):
            result[t][f] += math.exp(v - top)/total
    return result


def write(rows, sizes, path):
    path.write_text("BEM-1-recurrent-v1\n" + " ".join(map(str, sizes)) + "\n"
                    + "".join(" ".join(map(str, r)) + "\n" for r in rows))


class Recurrent(unittest.TestCase):
    @unittest.skipUnless(BIN, "requires release binary")
    def test_search_minimizes_independent_objective(self):
        """BEM cost plus 1000 times the doubt in each finger, with pins and tempo changes."""
        rng, seen = random.Random(5), Counter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case in range(60):
                if case % 6 == 0:
                    sizes = rng.randint(1, 3), rng.randint(1, 5), rng.randint(1, 3)
                    # Large scores test probabilities that round to zero and one.
                    rows = random_model(rng, *sizes, scale=40 if case % 18 == 0 else 1)
                    write(rows, sizes, root/"m")
                left, line, tempo = case % 2, case % 4 > 1, case % 3 == 0
                unit = rng.choice((.02, .12))
                weights = [rng.randint(0, 6) for _ in range(9)]
                if tempo:  # the oracle's BEM terms that use time assume one tempo
                    weights[5] = weights[7] = 0
                (root/"w").write_text("BEM-1-semitone-v2 " + " ".join(map(str, weights)) + "\n")
                starts = range(5) if line else [rng.randrange(3) for _ in range(5)]
                notes = sorted({(on, rng.randrange(52, 78)): on + (1 if line else rng.randint(1, 3))
                                for on in starts}.items())
                base = notes[0][0][0]
                notes = [(on - base, off - base, p) for (on, p), off in notes]
                pins = [rng.randint(1, 5) if rng.random() < .15 else None for _ in notes]
                change = rng.randrange(len(notes)) if tempo else None
                (root/"in.xml").write_bytes(annotate(score([
                    (str(i), round(unit*on, 2), round(unit*off, 2),
                     name(124 - p if left else p), str(left))
                    for i, (on, off, p) in enumerate(notes)]), pins, change))
                out = root/f"{case}.xml"
                done = subprocess.run([BIN, root/"in.xml", out, "--weights", root/"w",
                                       "--history-model", root/"m"], capture_output=True)
                ms, slow = [0], tempo and notes[0][0] >= notes[change][0]
                for a, b in zip(notes, notes[1:]):
                    ms.append(ms[-1] + round((b[0] - a[0])*unit*1000*(2.5 if slow else 1)))
                    slow = tempo and b[0] >= notes[change][0]
                chance = probabilities(chain(rows, sizes, notes, ms), pins, len(notes))
                costs = {}
                for path in itertools.product(range(1, 6), repeat=len(notes)):
                    broken = path_breaks(notes, path)
                    if broken is None or any(p not in (None, f) for p, f in zip(pins, path)):
                        continue
                    penalty = 4*len(broken[0]) + sum(s[3] for s in broken[1])
                    value = sum(1000*(1 - chance[t][f - 1]) for t, f in enumerate(path))
                    costs[path] = (penalty > 0, value + 10*(
                        bem_cost(notes, path, weights, round(unit*1000))
                        + max(1, sum(weights))*penalty))
                if not costs:
                    self.assertNotEqual(done.returncode, 0)
                    continue
                self.assertEqual(done.returncode, 0, done.stderr)
                found = tuple(int(n.text) for n in ET.parse(out).findall(".//fingering"))
                feasible = [v for bad, v in costs.values() if not bad]
                self.assertEqual(costs[found][0], not feasible)
                best = min(feasible or [v for _, v in costs.values()])
                # Each cost is rounded to a whole unit.
                self.assertLessEqual(costs[found][1], best + len(notes) + .1, (case, notes, found))
                for label, true in (("relaxed", not feasible), ("strict", feasible), ("line", line),
                                    ("mixed", not line), ("tempo", tempo), ("pins", any(pins))):
                    seen[label] += bool(true)
        self.assertGreater(min(seen[k] for k in (
            "relaxed", "strict", "line", "mixed", "tempo", "pins")), 4, seen)

    @unittest.skipUnless(BIN, "requires release binary")
    def test_malformed_models_are_refused(self):
        sizes = (1, 2, 1)
        rows = random_model(random.Random(1), *sizes)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"in.xml").write_bytes(score([("0", 0, 1, "C4", "0")]))
            for i, (change, header) in enumerate((
                    (rows[:-1], sizes), (rows + [[0]], sizes), ([rows[0][1:]] + rows[1:], sizes),
                    ([["nan"] + rows[0][1:]] + rows[1:], sizes),
                    ([[1001] + rows[0][1:]] + rows[1:], sizes),
                    (rows, (0, 2, 1)), (rows, (1, 3, 1)), (rows, (1, 2)), (rows, (1, 2, 0)),
                    (rows, (1, 10**12, 1)), (rows, (17, 2, 1)), (rows, sizes))):
                write(change, header, root/"m")
                done = subprocess.run([BIN, root/"in.xml", root/f"{i}.xml", "--history-model",
                                       root/"m"], capture_output=True)
                self.assertEqual(done.returncode == 0, i == 11, i)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_training_code_matches_description(self):
        import torch

        from recurrent_model import Network, dump, encode, parts, train
        rng = random.Random(4)
        played, at = [], 0
        for _ in range(24):
            at = round(at + rng.choice((0, 0, .02, .12, .4)), 2)
            played.append((at, at + .3, rng.randrange(30, 95), rng.randrange(2), rng.randint(0, 5)))
        torch.manual_seed(0)
        models = [Network().eval() for _ in range(2)]
        for model in models:
            for parameter in (model.pair, model.near, model.triple, model.any):
                torch.nn.init.normal_(parameter)
        lines = dump(models).splitlines()
        rows = [[float(v) for v in line.split()] for line in lines[2:]]
        sizes = tuple(map(int, lines[1].split()))
        self.assertEqual([len(r) for r in rows], [len(r) for r in random_model(rng, *sizes)])
        for chord in (0, .03):
            covered = []
            for mine, notes, fingers in parts(played, chord):
                covered += mine.tolist()
                self.assertEqual([played[i][4] - 1 for i in mine], fingers.tolist())
                self.assertEqual(notes, sorted(notes, key=lambda n: (n[0], n[2])))
                x, index = (torch.from_numpy(v)[None] for v in encode(notes))
                with torch.no_grad():
                    got = [sum(v)/2 for v in zip(*(m(x, index) for m in models))]
                    padded_x = torch.cat((x, torch.zeros(1, 3, x.shape[-1])), dim=1)
                    padded_index = torch.cat((index, torch.zeros(1, 3, 4, dtype=index.dtype)), dim=1)
                    mask = torch.arange(padded_x.shape[1])[None, :] < len(notes)
                    packed = [sum(v)/2 for v in zip(*(m(padded_x, padded_index, mask)
                                                      for m in models))]
                    for a, b in zip(packed, got):
                        torch.testing.assert_close(a[:, :len(notes)], b, rtol=1e-4, atol=1e-5)
                plain = [tuple(map(int, n)) for n in notes]
                want = chain(rows, sizes, plain, [n[0]/1000 for n in plain])
                for f, g, e in itertools.product(range(5), repeat=3):
                    self.assertAlmostEqual(got[0][0, 0, f].item(), want[0][f], 3)
                    for t in range(1, len(notes)):
                        self.assertAlmostEqual(got[1][0, t, g, f].item(), want[1][t][g][f], 3)
                        if t > 1:
                            self.assertAlmostEqual(got[2][0, t, e, g, f].item(),
                                                   want[2][t][e][g][f], 3)
            self.assertEqual(sorted(covered), list(range(len(played))))
        # Training is repeatable and supplies the mask to the network.
        from unittest.mock import patch
        original = Network.forward

        def masked_forward(network, x, index, mask=None):
            self.assertIsNotNone(mask)
            return original(network, x, index, mask)

        with patch.object(Network, "forward", masked_forward):
            a, b = (dump([train([played]*4, epochs=2)]) for _ in range(2))
            self.assertEqual(a, b)
            self.assertNotEqual(a, dump([train([played]*4, seed=1, epochs=2)]))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_recurrent_padding_invariance(self):
        import torch
        from recurrent_model import HIDDEN, INPUTS, LAYERS, Network, loss

        # A deterministic, valid two-layer network with one active hidden
        # coordinate in each direction. Nonzero bias makes an artificial
        # trailing step observable even if its input is exactly zero.
        model = Network().eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.inner.bias[0] = .2
            model.inner.weight[0, 0] = 1
            for layer in range(LAYERS):
                for suffix in ("", "_reverse"):
                    name = f"_l{layer}{suffix}"
                    weights = getattr(model.lstm, "weight_ih" + name)
                    weights[2*HIDDEN, 0] = .3
                    if layer:
                        weights[2*HIDDEN, HIDDEN] = .3
                    getattr(model.lstm, "weight_hh" + name)[2*HIDDEN, 0] = .2
                    getattr(model.lstm, "bias_ih" + name)[2*HIDDEN] = .4
            model.outer.weight[0, 0] = 1
            model.outer.weight[0, HIDDEN] = 2

        lengths = [2, 5, 3]  # deliberately unsorted
        mask = torch.arange(5)[None, :] < torch.tensor(lengths)[:, None]
        x = torch.zeros(3, 5, INPUTS)
        x[0, :2, 0] = torch.tensor([.7, 1.2])
        x[1, :, 0] = torch.tensor([.1, .2, .3, .4, .5])
        x[2, :3, 0] = torch.tensor([.8, .3, .2])
        index = torch.zeros(3, 5, 4, dtype=torch.long)

        def close(a, b):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

        with torch.no_grad():
            actual = model(x, index, mask)
            legacy = model(x, index)
            for i, n in enumerate(lengths):
                plain = model(x[i:i+1, :n], index[i:i+1, :n])
                for got, want in zip(actual, plain):
                    close(got[i:i+1, :n], want)
            # Independent scalar LSTM calculation for the shortest sequence.
            close(actual[0][0, :2, 0], torch.tensor([.46234619, .40760156]))
            self.assertGreater((legacy[0][0, :2, 0] - actual[0][0, :2, 0]).abs().max().item(), .1)
            perm = torch.tensor([2, 0, 1])
            shuffled = model(x[perm], index[perm], mask[perm])
            for got, want in zip(shuffled, actual):
                close(got[torch.argsort(perm)][mask], want[mask])
            noisy = x.clone()
            noisy[~mask] = 100
            for got, want in zip(model(noisy, index, mask), actual):
                close(got[mask], want[mask])
            equal = torch.ones((2, 2), dtype=torch.bool)
            for got, want in zip(model(x[:2, :2], index[:2, :2], equal),
                                 model(x[:2, :2], index[:2, :2])):
                close(got, want)

        # Masked CRF likelihood equals the label-weighted independent
        # sequence losses. Evaluation mode disables stochastic dropout but
        # still allows autograd; no gradient may flow through padded inputs.
        y = torch.tensor([[0, 1, -1, -1, -1], [1, 2, -1, 3, 4], [0, -1, 2, -1, -1]])
        x.requires_grad_(True)
        value = loss(*model(x, index, mask), y, mask)
        expected, labels = 0., 0
        for i, n in enumerate(lengths):
            target = y[i:i+1, :n]
            count = (target >= 0).sum().item()
            expected += loss(*model(x[i:i+1, :n], index[i:i+1, :n]),
                             target, mask[i:i+1, :n]).item()*count
            labels += count
        self.assertAlmostEqual(value.item(), expected/labels, places=4)
        value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[mask].abs().max().item(), 0.)
        self.assertEqual(x.grad[~mask].abs().max().item(), 0.)
        for parameter in model.parameters():
            self.assertTrue(parameter.grad is not None and torch.isfinite(parameter.grad).all())

        for invalid in (mask[:, :4], mask.to(torch.int64), torch.zeros_like(mask),
                        torch.tensor([[True, False, True, False, False],
                                      [True]*5, [True, True, True, False, False]])):
            with self.assertRaises(ValueError):
                model(x, index, invalid)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_loss_sums_over_unknown_fingers(self):
        import torch

        from recurrent_model import loss
        torch.manual_seed(3)
        first, pair, triple = (torch.randn(s, dtype=torch.float64) for s in (
            (3, 5, 5), (3, 5, 5, 5), (3, 5, 5, 5, 5)))
        y = torch.tensor([[1, -1, 3, -1, 0], [-1, 2, -1, -1, -1], [4, 4, 0, -1, -1]])
        lengths = (5, 4, 2)
        mask = torch.tensor([[t < n for t in range(5)] for n in lengths])
        y = torch.where(mask, y, -1)
        total = 0
        for b, n in enumerate(lengths):
            scores = {path: (first[b, 0, path[0]] + sum(pair[b, t, path[t-1], path[t]]
                                                       for t in range(1, n))
                             + sum(triple[b, t, path[t-2], path[t-1], path[t]]
                                   for t in range(2, n))).item()
                      for path in itertools.product(range(5), repeat=n)}
            agree = [v for path, v in scores.items()
                     if all(want in (-1, f) for want, f in zip(y[b].tolist(), path))]
            total += (math.log(math.fsum(map(math.exp, scores.values())))
                      - math.log(math.fsum(map(math.exp, agree))))
        self.assertAlmostEqual(loss(first, pair, triple, y, mask).item(),
                               total/(y >= 0).sum().item(), 9)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_key_positions_and_misses(self):
        import numpy as np

        from for_elise import centre, misses
        self.assertAlmostEqual(centre(60) - centre(48), 7*.0235)
        self.assertAlmostEqual(centre(62) - centre(60), .0235)
        self.assertAlmostEqual(centre(61) - centre(60), .0235/2)
        tips = np.full((60, 10, 3), .5)
        tips[:, 7] = (.05, centre(64), -.008)  # right middle finger on a pressed E
        tips[:, 6] = (.05, centre(62), .015)   # index finger hovers over D
        found = misses([(.1, .5, 64), (.1, .5, 62)], tips, 0, 0)
        self.assertEqual(found[0].argmin(), 7)
        self.assertLess(found[0, 7], .001)
        self.assertGreater(found[1, 6], .015)

    @unittest.skipUnless(HAS_NUMPY, "requires numpy")
    def test_unpickler_refuses_code(self):
        import io
        import pickle

        import numpy as np

        from for_elise import Arrays
        value = {"joints": np.arange(6.).reshape(2, 3)}
        loaded = Arrays(io.BytesIO(pickle.dumps(value))).load()
        self.assertEqual(loaded["joints"].tolist(), value["joints"].tolist())
        with self.assertRaises(pickle.UnpicklingError):
            Arrays(io.BytesIO(pickle.dumps(os.system))).load()

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_spent_second_test_refuses_final_scoring(self):
        from unittest import mock

        import second_test
        names = [str(Path("missing")/n) for n in "abcdefghij"]
        for extra in ([], ["--repeat", "again"]):
            with mock.patch("sys.argv", ["second_test.py", *names, *extra]), \
                    mock.patch("sys.stderr"), self.assertRaises(SystemExit) as stop:
                second_test.main()
            self.assertEqual(stop.exception.code, 2)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_second_test_refuses_overlap_and_counts_failures(self):
        from second_test import SYSTEM, check_separation, passages, score, summarize
        works = {k: dict(work=w, train=t) for k, w, t in (
            ("a", "x", True), ("fe000", "y", True), ("h", "z", False), ("fe047", "w", False))}
        pianist = {"fe000": 0, "fe047": 6}
        check_separation(works, ["h"], pianist, {"fe047": 5})
        for changed, human, who in (
                ({"h": dict(work="x", train=False)}, ["h"], pianist),
                ({}, ["h", "a"], pianist), ({}, ["h"], {**pianist, "fe000": 13})):
            with self.assertRaises(ValueError):
                check_separation({**works, **changed}, human, who, {"fe047": 5})
        rows = [(i//3, i//3 + 1, 60 + i % 3, 0, 1) for i in range(1000)]
        cut = list(passages(rows))
        self.assertEqual([r for part in cut for r in part], rows)
        self.assertEqual([len(part) for part in cut], [300, 300, 300, 100])

        def fail(notes):
            raise ValueError
        systems = {SYSTEM: lambda notes: [1]*len(notes), "wrong": lambda notes: [2]*len(notes),
                   "failing": fail}
        cases = [(k, [(i, i + 1, 60, 0) for i in range(4)], [1, None, 1, 2]) for k in "ab"]
        tables = score(systems, cases, {"a": 3, "b": 3}, 1)
        result = summarize(tables, {"a": 3, "b": 3}, {"a": 6, "b": 12})["raw"]
        got = {k: round(v["agreement"], 3) for k, v in result["systems"].items()}
        self.assertEqual(got, {SYSTEM: .667, "wrong": .333, "failing": 0})
        self.assertEqual(sum(result["systems"]["failing"]["failed"].values()), 2)
        self.assertTrue(result["ahead_of_all"])


if __name__ == "__main__":
    unittest.main()
