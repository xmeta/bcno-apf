import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from pig import evaluate


def write(path, labels):
    with path.open("w") as out:
        print("//Version: PianoFingering_v170101", file=out)
        for i, label in enumerate(labels):
            pitch = ("C4", "E3", "D4", "G3", "E4", "F3")[i % 6]
            print(i, i/4, (i+1)/4, pitch, 80, 64, int(label.startswith("-")), label, file=out, sep="\t")
    return path


class Metrics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_hands_and_substitution(self):
        pred = write(self.root/"p", ["1", "-2"])
        a = write(self.root/"a", ["1_2", "-4"])
        b = write(self.root/"b", ["2", "-2"])
        self.assertEqual(list(evaluate(pred, [a, b]).values()), [.25, 1, 1, 1])
        write(b, ["1"])
        with self.assertRaises(ValueError):
            evaluate(pred, [b])

    def test_hand_policy(self):
        pred = write(self.root/"p", ["1", "-2"])
        ref = write(self.root/"r", ["-1", "-2"])
        with self.assertRaises(ValueError):
            evaluate(pred, [ref])
        self.assertEqual(evaluate(pred, [ref], predict_hands=True)["general"], .5)
        ref.write_text(ref.read_text().replace("-1", "1"))
        for mode in (True, False):
            with self.assertRaisesRegex(ValueError, "press sign"):
                evaluate(pred, [ref], predict_hands=mode)

    def test_switch(self):
        pred = write(self.root/"p", ["1","1","3","2","2"])
        a = write(self.root/"a", ["1","1","3","1","1"])
        b = write(self.root/"b", ["2","2","3","2","2"])
        self.assertEqual(list(evaluate(pred, [a, b]).values()), [.6, .6, 1, .8])

    @unittest.skipUnless(os.getenv("PIG_SOURCE"), "requires official programs")
    def test_published_tools(self):
        src = Path(os.environ["PIG_SOURCE"]).resolve()
        rng = random.Random(42)
        for case in range(32):
            files = []
            for j in range(2 + case % 4):
                labels = [("-" if i % 2 else "") + rng.choice(["1","2","3","4","5","2_1"])
                          for i in range(24)]
                files.append(write(self.root/str(j), labels))
            pred, *refs = files
            if case == 0:
                # Keep reference labels out of the baseline input.
                write(pred, ["1", "-1"] * 12)
                dest = self.root/"hmm"
                subprocess.run([src/"Binary/FingeringHMM1_Run", src/"Code/param_FHMM1.txt",
                                pred, dest, "0.964", "-5"], check=True)
                pred = dest
            output = subprocess.check_output([src/"Binary/Evaluate_MultipleGroundTruth",
                                              str(len(refs)), *refs, pred], text=True)
            expected = list(map(float, output.split(":")[-1].split()))
            self.assertEqual(len(expected), 4)
            for x, y in zip(evaluate(pred, refs).values(), expected):
                self.assertAlmostEqual(x, y, delta=1e-6)


class EqualPenaltyMetrics(unittest.TestCase):
    def test_equal_penalties_match_product_route(self):
        from unittest.mock import patch
        from pig import errors, evaluate_rows

        rng = random.Random(210)
        choices = ("1", "2_3", "5", "-1", "-4_-3", "-5")
        def presses(row):
            return [int(f.split("_")[0]) for f in row]

        for n in range(1, 9):
            keys = [(str(i), i, i+1, "C4", "0") for i in range(n)]
            for count in range(1, 7):
                for _ in range(20):
                    labels = rng.choices(choices, k=n)
                    rows = [rng.choices(choices, k=n) for _ in range(count)]
                    pred, refs = presses(labels), [presses(row) for row in rows]
                    expected = {name: (n - errors(pred, refs, soft, hard))/n
                                for name, soft, hard in (("highest", 10000, 10000),
                                                         ("soft", 0, 0),
                                                         ("recombination", 1, 10000))}
                    def only_recombination(p, r, s, h):
                        self.assertEqual((s, h), (1, 10000))
                        return errors(p, r, s, h)
                    with patch("pig.errors", side_effect=only_recombination):
                        value = evaluate_rows(keys, labels,
                                              ((i, keys, row) for i, row in enumerate(rows)))
                    self.assertEqual({k: value[k] for k in expected}, expected)
                    self.assertEqual(value["general"],
                                     sum(a == b for row in rows for a, b in zip(labels, row))
                                     / (n * count))

        # Direct calls with inconsistent label lengths still use the old route.
        keys = [("0", 0, 1, "C4", "0"), ("1", 1, 2, "C4", "0")]
        with patch("pig._equal_penalty_errors", side_effect=AssertionError("unexpected fast route")):
            with self.assertRaises(IndexError):
                evaluate_rows(keys, ["1", "2"], [(None, keys, ["1"])])


if __name__ == "__main__":
    unittest.main()
