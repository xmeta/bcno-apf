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
from decimal import Decimal
from pathlib import Path

from external import name, path_breaks
from predict import score
from test_oracle import bem_cost

BIN = os.getenv("BCNO_BIN")
HAS_TORCH = importlib.util.find_spec("torch") is not None
SHAPES = ((98, 96), (96, 48), (48, 30))
BLACK = (1, 3, 6, 8, 10)


def random_model(rng):
    """Rows of a model file: weights and bias of three layers, then two tables."""
    rows = []
    for a, b in SHAPES:
        rows += [[round(rng.gauss(0, 1.5/math.sqrt(a)), 5) for _ in range(a*b)],
                 [round(rng.gauss(0, .3), 5) for _ in range(b)]]
    return rows + [[round(rng.gauss(0, 1), 5) for _ in range(n)] for n in (2*49*4*25, 49*125)]


def step(a, b):
    return max(-24, min(24, b - a)) + 24


def potentials(rows, notes, unit_ms):
    """Scores (first[f], pair[t][g][f], triple[t][e][g][f]) from the model's description.

    Written without the training code or the solver. notes: (on, off, pitch).
    """
    first, pairs, triples = None, [], []
    for t, (on, off, p) in enumerate(notes):
        x = [float(p % 12 in BLACK), (p - 62)/24]
        for k in (-4, -3, -2, -1, 1, 2, 3, 4):
            j, exact = t + k, (0, 1, 2, 3, 4, 5, 7, 12) if abs(k) < 3 else ()
            if not 0 <= j < len(notes):
                x += [0.]*(8 + len(exact))
                continue
            on2, off2, q = notes[j]
            ms = abs(on2 - on)*unit_ms
            d = q - p
            x += [1., max(-24, min(24, d))/12, (d > 0) - (d < 0), min(abs(d), 4)/4,
                  float(ms < 30), float(off2 > on if k < 0 else off > on2),
                  math.log(ms/1000 + .03) + 1.5, float(q % 12 in BLACK)]
            x += [float(abs(d) == e) for e in exact]
        for i, (a, b) in enumerate(SHAPES):
            weights, bias = rows[2*i], rows[2*i + 1]
            x = [bias[c] + sum(x[r]*weights[r*b + c] for r in range(a)) for c in range(b)]
            if i < 2:
                x = [max(v, 0) for v in x]
        if t == 0:
            first = x[:5]
        pair = triple = None
        if t > 0:
            before = notes[t-1]
            colour = 2*(before[2] % 12 in BLACK) + (p % 12 in BLACK)
            at = (((before[0] == on)*49 + step(before[2], p))*4 + colour)*25
            pair = [[x[f] + x[5 + 5*g + f] + rows[6][at + 5*g + f] for f in range(5)]
                    for g in range(5)]
        if t > 1:
            at = step(notes[t-2][2], p)*125
            triple = [[[rows[7][at + 25*e + 5*g + f] for f in range(5)] for g in range(5)]
                      for e in range(5)]
        pairs.append(pair)
        triples.append(triple)
    return first, pairs, triples


def write(rows, path):
    path.write_text("BEM-1-window-v1\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows))


class Window(unittest.TestCase):
    @unittest.skipUnless(BIN, "requires release binary")
    def test_search_minimizes_independent_objective(self):
        rng, seen = random.Random(8), Counter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case in range(60):
                if case % 6 == 0:
                    rows = random_model(rng)
                    write(rows, root/"m")
                left, line = case % 2, case % 4 > 1
                unit = rng.choice((.02, .12))  # 20 ms makes separate attacks near
                weights = [rng.randint(0, 6) for _ in range(9)]
                (root/"w").write_text("BEM-1-semitone-v2 " + " ".join(map(str, weights)) + "\n")
                starts = range(5) if line else [rng.randrange(3) for _ in range(5)]
                notes = sorted({(on, rng.randrange(52, 78)): on + (1 if line else rng.randint(1, 3))
                                for on in starts}.items())
                base = notes[0][0][0]
                notes = [(on - base, off - base, p) for (on, p), off in notes]
                (root/"in.xml").write_bytes(score([
                    (str(i), round(unit*on, 2), round(unit*off, 2),
                     name(124 - p if left else p), str(left))
                    for i, (on, off, p) in enumerate(notes)]))
                out = root/f"{case}.xml"
                subprocess.run([BIN, root/"in.xml", out, "--weights", root/"w",
                                "--history-model", root/"m"], check=True, capture_output=True)
                found = tuple(int(n.text) for n in ET.parse(out).findall(".//fingering"))
                ms = round(unit*1000)
                first, pair, triple = potentials(rows, notes, ms)
                costs = {}
                for path in itertools.product(range(1, 6), repeat=len(notes)):
                    broken = path_breaks(notes, path)
                    if broken is None:
                        continue
                    p = [f - 1 for f in path]
                    penalty = 4*len(broken[0]) + sum(s[3] for s in broken[1])
                    value = first[p[0]] + sum(pair[t][p[t-1]][p[t]] for t in range(1, len(p)))
                    value += sum(triple[t][p[t-2]][p[t-1]][p[t]] for t in range(2, len(p)))
                    costs[path] = (penalty > 0, -100*value + 10*(
                        bem_cost(notes, path, weights, ms) + max(1, sum(weights))*penalty))
                feasible = [v for bad, v in costs.values() if not bad]
                bad, value = costs[found]
                self.assertEqual(bad, not feasible)
                # The solver rounds each of its table entries to a whole unit.
                self.assertLessEqual(value - min(feasible or [v for _, v in costs.values()]),
                                     2*len(notes) + .1, (case, notes, found))
                seen["relaxed" if bad else "strict"] += 1
                seen["line" if line else "mixed"] += 1
        self.assertGreater(min(seen[k] for k in ("relaxed", "strict", "line", "mixed")), 4, seen)

    @unittest.skipUnless(BIN, "requires release binary")
    def test_malformed_models_are_refused(self):
        rows = random_model(random.Random(1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"in.xml").write_bytes(score([("0", 0, 1, "C4", "0")]))
            for i, change in enumerate((
                    lambda r: r[:-1], lambda r: r + [[0]], lambda r: [r[0][1:]] + r[1:],
                    lambda r: [["nan"] + r[0][1:]] + r[1:], lambda r: [["inf"] + r[0][1:]] + r[1:],
                    lambda r: [[1001] + r[0][1:]] + r[1:], lambda r: r)):
                write(change(rows), root/"m")
                done = subprocess.run([BIN, root/"in.xml", root/f"{i}.xml", "--history-model",
                                       root/"m"], capture_output=True)
                self.assertEqual(done.returncode == 0, i == 6, i)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_training_code_matches_description(self):
        import torch

        from window_model import Model, dump, encode, hands, train
        rng = random.Random(4)
        segment, at = [], 0
        for _ in range(40):
            at += rng.choice((0, 0, .02, .12, .4))
            hand = rng.randrange(2)
            key = (Decimal(str(round(at, 2))), Decimal(str(round(at + .3, 2))),
                   Decimal(str(round(at + .3, 2))), rng.randrange(30, 95), 64)
            segment.append((key, (-1 if hand else 1)*rng.randint(1, 5)))
        segment.sort()
        torch.manual_seed(0)
        model = Model()
        for parameter in (model.pair, model.near, model.triple, model.any):
            torch.nn.init.normal_(parameter)
        model.eval()
        rows = [[float(v) for v in r.split()] for r in dump(model).splitlines()[1:]]
        self.assertEqual([len(r) for r in rows], [len(r) for r in random_model(rng)])
        for notes, fingers in hands(segment):
            x, index = map(torch.from_numpy, encode(notes))
            with torch.no_grad():
                got = [v[0].tolist() for v in model(x[None], index[None])]
            # One unit is a microsecond here, so ms is rounded by the encoder alone.
            want = potentials(rows, notes, .001)
            for t in range(len(notes)):
                together = t and notes[t][0] == notes[t-1][0]
                for g, f in itertools.product(range(5), repeat=2):
                    if t:
                        crossed = 6 if together and f <= g else 0
                        self.assertAlmostEqual(got[1][t][g][f], want[1][t][g][f] - crossed, 3)
                    if t > 1:
                        self.assertAlmostEqual(got[2][t][g][f][0], want[2][t][g][f][0], 3)
            for f in range(5):
                self.assertAlmostEqual(got[0][0][f], want[0][f], 3)
            self.assertEqual(len(fingers), len(notes))
        # Training is repeatable and fits a tiny sample.
        a, b = (dump(train([segment]*4, epochs=2)) for _ in range(2))
        self.assertEqual(a, b)
        self.assertNotEqual(a, dump(train([segment]*4, seed=1, epochs=2)))


if __name__ == "__main__":
    unittest.main()
