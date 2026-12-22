import os
from pathlib import Path
import tempfile
import unittest

from pig import evaluate, read
from predict import predict, score


class Prediction(unittest.TestCase):
    def test_invalid_time(self):
        for end in [0.0000001, 2148]:
            with self.assertRaises(ValueError):
                score([("x", 0, end, "C4", "0")])

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_label_blind_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            # Out-of-order notes, chord, overlapping hands, gap and accidental.
            rows = """a 1 1.25 F#4 80 64 0 1
b 0 0.5 C4 80 64 0 2
c 0 0.5 E4 80 64 0 3
d 0 1 C3 80 64 1 -4
"""
            source.write_text(rows)
            other = root / "other"
            other.write_text("".join(row.rsplit(" ", 1)[0] + " " +
                                     ("-5" if "-" in row else "5") + "\n"
                                     for row in rows.splitlines()))
            for classic in (False, True):
                a, b = root/f"a{classic}", root/f"b{classic}"
                predict(source, a, os.environ["BCNO_BIN"], classic)
                predict(other, b, os.environ["BCNO_BIN"], classic)
                self.assertEqual(a.read_bytes(), b.read_bytes())
                self.assertEqual(read(source)[0], read(a)[0])
                self.assertEqual(evaluate(a, [b])["general"], 1)
                with self.assertRaises(FileExistsError):
                    predict(source, a, os.environ["BCNO_BIN"], classic)
