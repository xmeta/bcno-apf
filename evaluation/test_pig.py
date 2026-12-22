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


if __name__ == "__main__":
    unittest.main()
