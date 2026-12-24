import importlib.util
import itertools
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
from array import array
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


def random_model(rng, scale=1):
    """Rows of a model file: weights and bias of three layers, then two tables."""
    rows = []
    for a, b in SHAPES:
        rows += [[round(rng.gauss(0, 1.5/math.sqrt(a)), 5) for _ in range(a*b)],
                 [round(rng.gauss(0, .3), 5) for _ in range(b)]]
    rows += [[round(rng.gauss(0, scale), 7) for _ in range(n)] for n in (2*49*4*25, 49*125)]
    return [[f32(v) for v in row] for row in rows]


_cell = array("f", [0])


def f32(value):
    """Round to a 32-bit float; exact for one sum or product of such floats."""
    _cell[0] = value
    return _cell[0]


def step(a, b):
    return max(-24, min(24, b - a)) + 24


def features(notes, onsets, t):
    """Inputs of note t from the model's description. notes: (on, off, pitch), onsets in ms."""
    on, off, p = notes[t]
    x = [float(p % 12 in BLACK), f32((p - 62)/24)]
    for k in (-4, -3, -2, -1, 1, 2, 3, 4):
        j, exact = t + k, (0, 1, 2, 3, 4, 5, 7, 12) if abs(k) < 3 else ()
        if not 0 <= j < len(notes):
            x += [0.]*(8 + len(exact))
            continue
        on2, off2, q = notes[j]
        ms = abs(onsets[j] - onsets[t])
        d = q - p
        x += [1., f32(max(-24, min(24, d))/12), (d > 0) - (d < 0), min(abs(d), 4)/4,
              float(ms < 30), float(off2 > on if k < 0 else off > on2),
              f32(f32(math.log(f32(f32(ms/1000) + f32(.03)))) + 1.5), float(q % 12 in BLACK)]
        x += [float(abs(d) == e) for e in exact]
    return x


def potentials(rows, notes, onsets):
    """Scores (first[f], pair[t][g][f], triple[t][e][g][f]) from the model's description.

    Written without the training code or the solver. Every operation rounds to a
    32-bit float, in the order the solver uses. notes: (on, off, pitch),
    onsets: their times in ms.
    """
    first, pairs, triples = None, [], []
    for t, (on, off, p) in enumerate(notes):
        x = features(notes, onsets, t)
        for i, (a, b) in enumerate(SHAPES):
            weights, y = rows[2*i], rows[2*i + 1]
            for r in range(a):
                if x[r]:
                    y = [f32(v + f32(x[r]*w)) for v, w in zip(y, weights[r*b:(r + 1)*b])]
            x = y
            if i < 2:
                x = [max(v, 0) for v in x]
        if t == 0:
            first = x[:5]
        pair = triple = None
        if t > 0:
            before = notes[t-1]
            colour = 2*(before[2] % 12 in BLACK) + (p % 12 in BLACK)
            at = (((before[0] == on)*49 + step(before[2], p))*4 + colour)*25
            pair = [[f32(f32(x[f] + x[5 + 5*g + f]) + rows[6][at + 5*g + f]) for f in range(5)]
                    for g in range(5)]
        if t > 1:
            at = step(notes[t-2][2], p)*125
            triple = [[[rows[7][at + 25*e + 5*g + f] for f in range(5)] for g in range(5)]
                      for e in range(5)]
        pairs.append(pair)
        triples.append(triple)
    return first, pairs, triples


def flat(value):
    return [value] if not isinstance(value, list) else [v for x in value for v in flat(x)]


def quantize(scores):
    """Whole cost units, ties away from zero, bounded to 5000."""
    if isinstance(scores, list):
        return [quantize(v) for v in scores]
    units = -100*scores
    return max(-5000, min(5000, int(math.copysign(math.floor(abs(units) + .5), units))))


def annotate(xml, pins, change):
    """Add fixed fingers, and a tempo of 48 BPM from one note's onset."""
    root = ET.fromstring(xml)
    measure = root.find(".//measure")
    notes = measure.findall("note")
    for note, pin in zip(notes, pins):
        if pin:
            technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
            ET.SubElement(technical, "fingering").text = str(pin)
    if change is not None:
        direction = ET.Element("direction")
        ET.SubElement(direction, "sound", tempo="48")
        measure.insert(list(measure).index(notes[change]), direction)
    return ET.tostring(root)


def write(rows, path):
    path.write_text("BEM-1-window-v1\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows))


class Window(unittest.TestCase):
    @unittest.skipUnless(BIN, "requires release binary")
    def test_search_minimizes_independent_objective(self):
        """Exact equality on the rounded costs, with pins and tempo changes."""
        rng, seen = random.Random(8), Counter()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for case in range(120):
                if case % 8 == 0:
                    # Large scores reach the bound on single costs.
                    rows = random_model(rng, 60 if case % 24 == 0 else 1)
                    write(rows, root/"m")
                left, line, tempo = case % 2, case % 4 > 1, case % 3 == 0
                unit = rng.choice((.02, .12))  # 20 ms makes separate attacks near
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
                # 120 BPM becomes 48 BPM at the changed note's onset.
                ms, slow = [0], tempo and notes[0][0] >= notes[change][0]
                for a, b in zip(notes, notes[1:]):
                    ms.append(ms[-1] + round((b[0] - a[0])*unit*1000*(2.5 if slow else 1)))
                    slow = tempo and b[0] >= notes[change][0]
                first, pair, triple = potentials(rows, notes, ms)
                units = quantize([first, pair[1:], triple[2:]])
                first, pair, triple = units[0], [None] + units[1], [None]*2 + units[2]
                costs = {}
                for path in itertools.product(range(1, 6), repeat=len(notes)):
                    broken = path_breaks(notes, path)
                    if broken is None or any(p not in (None, f) for p, f in zip(pins, path)):
                        continue
                    p = [f - 1 for f in path]
                    penalty = 4*len(broken[0]) + sum(s[3] for s in broken[1])
                    value = first[p[0]] + sum(pair[t][p[t-1]][p[t]] for t in range(1, len(p)))
                    value += sum(triple[t][p[t-2]][p[t-1]][p[t]] for t in range(2, len(p)))
                    costs[path] = (penalty > 0, value + 10*(
                        bem_cost(notes, path, weights, round(unit*1000))
                        + max(1, sum(weights))*penalty))
                if not costs:
                    self.assertNotEqual(done.returncode, 0)
                    seen["impossible pins"] += 1
                    continue
                self.assertEqual(done.returncode, 0, done.stderr)
                found = tuple(int(n.text) for n in ET.parse(out).findall(".//fingering"))
                feasible = [v for bad, v in costs.values() if not bad]
                self.assertEqual(costs[found], (not feasible, min(
                    feasible or [v for _, v in costs.values()])), (case, notes, pins, found))
                for label, true in (("relaxed", not feasible), ("strict", feasible), ("line", line),
                                    ("mixed", not line), ("tempo", tempo), ("pins", any(pins)),
                                    ("bounded", abs(max(map(abs, flat(units)))) == 5000)):
                    seen[label] += bool(true)
        self.assertGreater(min(seen[k] for k in (
            "relaxed", "strict", "line", "mixed", "tempo", "pins", "bounded")), 4, seen)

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
    def test_training_refuses_zero_updates(self):
        import numpy as np
        import window_model as w

        def encoded(length):
            return np.zeros((length, w.INPUTS), "f4"), np.zeros((length, 4), int)

        def hands(length):
            yield length, np.zeros(length, int)

        with mock.patch.object(w, "hands", side_effect=hands), \
                mock.patch.object(w, "encode", side_effect=encoded), \
                mock.patch.object(w, "Model") as make_model:
            for count in ([], [1], [1, 1, 1]):
                with self.assertRaisesRegex(ValueError, "no trainable hand sequence"):
                    w.train(count)
            for epochs in (0, -1, False, 1.5):
                with self.assertRaisesRegex(ValueError, "epochs must be a positive integer"):
                    w.train([2], epochs=epochs)
            make_model.assert_not_called()

        # A singleton still contributes no optimization batch; mixed and
        # trainable-only inputs must produce the same seeded trained model.
        calls = []
        step = w.torch.optim.AdamW.step

        def counted_step(optimizer, *args, **kwargs):
            calls.append(1)
            return step(optimizer, *args, **kwargs)

        with mock.patch.object(w, "hands", side_effect=hands), \
                mock.patch.object(w, "encode", side_effect=encoded), \
                mock.patch.object(w.torch.optim.AdamW, "step", counted_step):
            mixed = w.dump(w.train([1, 3, 1], epochs=2))
            self.assertEqual(len(calls), 2)
            pure = w.dump(w.train([3], epochs=2))
            self.assertEqual(len(calls), 4)
            first = w.dump(w.train([3], epochs=1))
            self.assertEqual(len(calls), 5)
            self.assertEqual(mixed, pure)
            self.assertNotEqual(first, pure)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_training_cli_does_not_publish_failed_model(self):
        import window_model as w

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audit, output = root/"audit.json", root/"model"
            audit.write_text("{}")
            with mock.patch.object(sys, "argv", ["window_model.py", str(root), str(audit), str(output)]), \
                    mock.patch.object(w, "check_audit"), mock.patch.object(w, "load", return_value=[]):
                with self.assertRaisesRegex(ValueError, "no trainable hand sequence"):
                    w.main()
                self.assertFalse(output.exists())
                with mock.patch.object(w, "train", return_value=object()), \
                        mock.patch.object(w, "dump", return_value="test model\n"):
                    w.main()
                self.assertEqual(output.read_text(), "test model\n")
                with mock.patch.object(w, "train") as train:
                    with self.assertRaises(SystemExit) as failure:
                        w.main()
                    self.assertEqual(failure.exception.code, 2)
                    train.assert_not_called()
                self.assertEqual(output.read_text(), "test model\n")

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
            want = potentials(rows, notes, [n[0]/1000 for n in notes])
            for t in range(len(notes)):
                together = t and notes[t][0] == notes[t-1][0]
                for g, f in itertools.product(range(5), repeat=2):
                    if t:
                        crossed = 6 if together and f <= g else 0
                        self.assertAlmostEqual(got[1][t][g][f], want[1][t][g][f] - crossed, 3)
                    if t > 1:
                        for last in range(5):
                            self.assertAlmostEqual(got[2][t][g][f][last],
                                                   want[2][t][g][f][last], 3)
            for f in range(5):
                self.assertAlmostEqual(got[0][0][f], want[0][f], 3)
            self.assertEqual(len(fingers), len(notes))
        # Training is repeatable.
        a, b = (dump(train([segment]*4, epochs=2)) for _ in range(2))
        self.assertEqual(a, b)
        self.assertNotEqual(a, dump(train([segment]*4, seed=1, epochs=2)))

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_loss_matches_enumeration_of_every_path(self):
        import torch

        from window_model import loss
        rng = random.Random(6)
        lengths = (2, 5, 3, 4)  # padded to the longest

        def draw(*shape):
            return torch.tensor([rng.gauss(0, 2) for _ in range(math.prod(shape))],
                                dtype=torch.float64).reshape(shape).requires_grad_()
        first, pair, triple = draw(4, 5, 5), draw(4, 5, 5, 5), draw(4, 5, 5, 5, 5)
        y = torch.tensor([[rng.randrange(5) for _ in range(5)] for _ in lengths])
        mask = torch.tensor([[t < n for t in range(5)] for n in lengths])
        value = loss(first, pair, triple, y, mask)
        value.backward()

        # The gradient of -log P is P(cell) minus whether the labels use it.
        total, want = 0, [torch.zeros_like(v) for v in (first, pair, triple)]
        for b, n in enumerate(lengths):
            def cells(path, b=b):
                yield 0, (b, 0, path[0])
                for t in range(1, len(path)):
                    yield 1, (b, t, path[t-1], path[t])
                    if t > 1:
                        yield 2, (b, t, path[t-2], path[t-1], path[t])
            scores = {path: sum((first, pair, triple)[i][at].item() for i, at in cells(path))
                      for path in itertools.product(range(5), repeat=n)}
            top = max(scores.values())
            partition = top + math.log(math.fsum(math.exp(v - top) for v in scores.values()))
            gold = tuple(y[b, :n].tolist())
            total += partition - scores[gold]
            for path, v in scores.items():
                for i, at in cells(path):
                    want[i][at] += math.exp(v - partition) - (path == gold)*1.
        self.assertAlmostEqual(value.item(), total/sum(lengths), 10)
        for got, expected in zip((first, pair, triple), want):
            self.assertLess((got.grad*sum(lengths) - expected).abs().max().item(), 1e-10)

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_chunks_cover_each_note_once(self):
        import numpy as np

        from window_model import BATCH, CHUNK, INPUTS, batches
        data, start = [], 0
        for size in (2, CHUNK - 1, CHUNK, CHUNK + 1, 5*CHUNK + 7, 1):
            ids = np.arange(start, start + size)
            data.append((np.repeat(ids[:, None], INPUTS, 1).astype("f4"),
                         np.repeat(ids[:, None], 4, 1), ids))
            start += size
        for seed in range(20):
            seen = []
            for x, index, y, mask in batches(data, random.Random(seed)):
                self.assertLessEqual(len(y), BATCH)
                self.assertLessEqual(y.shape[1], CHUNK)
                for row in range(len(y)):
                    ids = y[row][mask[row]].tolist()
                    self.assertEqual(ids, list(range(ids[0], ids[0] + len(ids))))
                    self.assertEqual(x[row][mask[row]][:, 3].tolist(), ids)
                    self.assertEqual(index[row][mask[row]][:, 2].tolist(), ids)
                    self.assertFalse(x[row][~mask[row]].any())
                    seen += ids
            self.assertEqual(len(seen), len(set(seen)))
            # Only single notes, which have no transition, may be left out.
            self.assertGreaterEqual(len(seen), start - len(data))
        self.assertEqual(list(batches(data[-1:], random.Random(0))), [])

    @unittest.skipUnless(HAS_TORCH, "requires torch")
    def test_chunks_are_scored_as_separate_sequences(self):
        import torch

        from window_model import loss
        torch.manual_seed(2)
        shapes = ((1, 7, 5), (1, 7, 5, 5), (1, 7, 5, 5, 5))
        scores = [torch.randn(s, dtype=torch.float64) for s in shapes]
        y = torch.randint(5, (1, 7))

        def part(a, b, size):
            cut = [torch.zeros(1, size, *v.shape[2:], dtype=torch.float64) for v in scores]
            labels, mask = torch.zeros(1, size, dtype=int), torch.arange(size)[None] < b - a
            for new, old in zip((*cut, labels), (*scores, y)):
                new[:, :b - a] = old[:, a:b]
            return *cut, labels, mask
        # Cut after four notes: the transitions across the cut are not scored.
        apart = [loss(*part(a, b, b - a)).item()*(b - a) for a, b in ((0, 4), (4, 7))]
        batch = [torch.cat(v) for v in zip(part(0, 4, 4), part(4, 7, 4))]
        self.assertAlmostEqual(loss(*batch).item()*7, sum(apart), 10)


if __name__ == "__main__":
    unittest.main()
