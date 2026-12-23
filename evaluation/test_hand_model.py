import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from predict import score

BIN = os.getenv("BCNO_BIN")
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import numpy as np
    import torch
    import hand_model


def passage(size, seed):
    """Rows of one to three narrow notes per attack, so that no attack is split again."""
    rng = np.random.default_rng(seed)
    rows, at = [], 0
    while len(rows) < size:
        for p in sorted(rng.choice(np.arange(12), rng.integers(1, 4), replace=False)):
            rows.append((at/1000, (at + int(rng.integers(50, 900)))/1000, int(p) + 50, 0, 1))
        at += int(rng.integers(20, 500))
    # A key is let go before it is struck again.
    last = {}
    for i, (on, off, p, *rest) in enumerate(rows):
        if p in last and rows[last[p]][1] > on:
            j = last[p]
            rows[j] = (rows[j][0], on, *rows[j][2:])
        last[p] = i
    return rows


@unittest.skipUnless(HAS_TORCH, "needs torch")
class HandModelTest(unittest.TestCase):
    def test_learns_hands_from_labelled_notes_only(self):
        # Two lines two octaves apart. Unlabelled notes carry a wrong hand.
        rows = [(i*.2, i*.2 + .1, 48 + i % 5 + 24*(i % 2), 1 - i % 2, 1) for i in range(400)]
        wrong = [(*r[:3], 1 - r[3], 0) if i % 7 == 0 else r for i, r in enumerate(rows)]
        model = hand_model.train([wrong], epochs=12)
        found = hand_model.predict([model], rows)
        self.assertGreater((found == [r[3] for r in rows]).mean(), .97)

    @unittest.skipUnless(BIN, "needs BCNO_BIN")
    def test_cli_agrees_with_torch(self):
        for seed in range(3):
            torch.manual_seed(seed)
            models = [hand_model.HandNetwork(hidden=16).eval() for _ in range(2)]
            with torch.no_grad():
                for m in models:
                    m.outer.weight *= 20
            rows = passage(120, seed)
            expected = hand_model.predict(models, rows)
            self.assertTrue(0 < expected.sum() < len(rows))
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                (tmp/"model").write_text(hand_model.dump(models))
                (tmp/"in.mid").write_bytes(hand_model.smf(rows))
                subprocess.run([BIN, tmp/"in.mid", tmp/"out.json", "--hand-model", tmp/"model"],
                               check=True, capture_output=True)
                notes = json.loads((tmp/"out.json").read_text())["notes"]
                self.assertEqual([(n["onset_tick"], n["pitch"], n["hand"] == "left") for n in notes],
                                 [(round(r[0]*1000), r[2], bool(h)) for r, h in zip(rows, expected)])
                # The same notes as a score, all written on the upper staff.
                names = "C C# D D# E F F# G G# A A# B".split()
                keys = [(i, r[0], r[1], names[r[2] % 12] + str(r[2]//12 - 1), "0")
                        for i, r in enumerate(rows)]
                (tmp/"in.xml").write_bytes(score(keys))
                subprocess.run([BIN, tmp/"in.xml", tmp/"out.xml", "--hand-model", tmp/"model"],
                               check=True, capture_output=True)
                marks = [n.findtext("notations/technical/other-technical")
                         for n in ET.parse(tmp/"out.xml").iter("note")]
                self.assertEqual(marks, ["bcno-apf:hand=" + ("left" if h else "right")
                                         for h in expected])
                again = subprocess.run([BIN, tmp/"out.xml", tmp/"again.xml", "--hand-model",
                                        tmp/"model"], capture_output=True)
                self.assertNotEqual(again.returncode, 0)

    @unittest.skipUnless(BIN, "needs BCNO_BIN")
    def test_bad_models_and_options_are_refused(self):
        torch.manual_seed(0)
        good = hand_model.dump([hand_model.HandNetwork(hidden=4)])
        bad = ["", good[:-20], good + "1\n", good.replace("BEM-1-hands-v1", "BEM-1-recurrent-v1"),
               good.replace("\n1 4 2\n", "\n0 4 2\n"), good.replace("\n1 4 2\n", "\n1 5 2\n")]
        cases = [(m, []) for m in bad] + [(good, o) for o in (
            ["--left"], ["--split-midi", "60"], ["--auto-hands"], ["--classic"])]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/"in.mid").write_bytes(hand_model.smf(passage(20, 0)))
            for text, options in cases:
                (tmp/"model").write_text(text)
                done = subprocess.run([BIN, tmp/"in.mid", tmp/"out.json", "--hand-model",
                                       tmp/"model", *options], capture_output=True)
                self.assertNotEqual(done.returncode, 0, (text[:20], options))
                self.assertFalse((tmp/"out.json").exists())


if __name__ == "__main__":
    unittest.main()
