import os
import subprocess
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from history_cv import split, summarize, train

BIN = os.environ.get("BCNO_BIN")


def segment(fingers):
    pitches = [60, 62, 64, 65, 67]
    return [((Decimal(i), Decimal(i + 1), Decimal(i + 1), p, 64), f)
            for i, (p, f) in enumerate(zip(pitches, fingers))]


class HistoryCV(unittest.TestCase):
    def test_folds_partition_recordings(self):
        folds = split([str(i) for i in range(28)])
        self.assertEqual(sorted(k for f in folds for k in f), sorted(map(str, range(28))))
        self.assertEqual(folds, split([str(i) for i in reversed(range(28))]))

    def test_summary_counts_failures_as_incorrect(self):
        rows = [("BEM-1 + history relaxed", "a", 10, False, 8, 2, 1),
                ("BEM-1", "a", 10, True, 0, 0, 0)]
        result = summarize(rows)
        learned = result["BEM-1 + history relaxed"]
        self.assertEqual([learned[k] for k in ("covered", "released", "stretched")], [10, 2, 1])
        self.assertEqual(result["BEM-1"]["covered"], 0)
        with self.assertRaises(ValueError):
            summarize(rows + [("BEM-1", "a", 5, False, 5, 0, 0)])
        self.assertEqual(result["BEM-1"]["accuracy"], 0)
        self.assertEqual(result["BEM-1"]["failed_windows"], 1)
        self.assertEqual(result["BEM-1"]["gain_ci95"], (0.8, 0.8))

    @unittest.skipUnless(BIN, "BCNO_BIN not set")
    def test_trained_model_changes_fingering(self):
        # An unusual but playable pattern, repeated until it outweighs BEM-1.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = train(BIN, [segment([2, 3, 4, 5, 5])] * 200, root)
            again = root/"again"
            again.mkdir()
            self.assertEqual(train(BIN, [segment([2, 3, 4, 5, 5])] * 200, again).read_bytes(),
                             model.read_bytes())
            source = root/"in.xml"
            from external import bcno, to_notes
            notes = to_notes(segment([1] * 5))
            plain, learned = bcno(BIN)(notes), bcno(BIN, "--history-model", model)(notes)
            self.assertNotEqual(plain, learned)
            source.write_bytes((root/"0.xml").read_bytes())
            for extra in (["--classic"], ["--auto-hands"], ["--context-model", model]):
                run = subprocess.run([BIN, source, root/"out.xml", "--history-model", model, *extra],
                                     capture_output=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertFalse((root/"out.xml").exists())
            (root/"bad").write_text("BEM-1-history-v1\n0\n0\n")
            run = subprocess.run([BIN, source, root/"out.xml", "--history-model", root/"bad"],
                                 capture_output=True)
            self.assertNotEqual(run.returncode, 0)


if __name__ == "__main__":
    unittest.main()
