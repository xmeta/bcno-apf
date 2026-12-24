"""Synthetic diagnostic for exact relative-time/enharmonic split aliases."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import compare


class SplitAliases(unittest.TestCase):
    def test_normalized_aliases_and_existing_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pieces = []

            def add(piece, split, rows):
                ref = root / (piece + ".txt")
                ref.write_text(rows, encoding="utf8")
                pieces.append({"id": piece, "split": split, "references": [
                    {"file": ref.name, "sha256": hashlib.sha256(ref.read_bytes()).hexdigest()}
                ]})

            add("training", "train",
                "0 -3 -2 C#4 80 64 0 1\n1 -3 -2 C#4 80 64 1 -2\n2 -2 -1 Cb4 80 64 0 3\n")
            add("same", "test",
                "0 9 10 B3 80 64 0 2\n1 8 9 Db4 80 64 0 3\n2 8 9 Db4 80 64 0 4\n")
            add("tempo", "test",
                "0 8 10 Db4 80 64 0 3\n1 8 10 Db4 80 64 1 -4\n2 10 12 B3 80 64 0 2\n")
            add("tempo_copy", "test",
                "0 108 110 C#4 80 64 0 3\n1 108 110 C#4 80 64 1 -4\n2 110 112 Cb4 80 64 0 2\n")
            add("transposed", "test",
                "0 8 9 D4 80 64 0 3\n1 8 9 D4 80 64 1 -4\n2 9 10 C4 80 64 0 2\n")
            add("missing", "test", "0 8 9 Db4 80 64 0 3\n1 9 10 B3 80 64 0 2\n")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"version": 1, "dataset": "toy", "pieces": pieces}))
            groups = []
            ordinary = compare.load_manifest(manifest)
            self.assertEqual(compare.load_manifest(manifest, alias_report=groups), ordinary)
            cross = [[{"id":"same", "split":"test"}, {"id":"training", "split":"train"}]]
            expected = cross + [[{"id":"tempo", "split":"test"},
                                 {"id":"tempo_copy", "split":"test"}]]
            self.assertEqual(groups, expected)
            out = subprocess.check_output([sys.executable, "-B", compare.__file__,
                                           "--audit-aliases", str(manifest)], text=True)
            report = json.loads(out)
            self.assertEqual(report["dataset"], "toy")
            self.assertEqual(report["manifest_sha256"], ordinary[1])
            self.assertEqual(report["relative_alias_groups"], expected)
            self.assertEqual(report["cross_split_alias_groups"], cross)
            self.assertEqual(report["cross_split_group_count"], 1)
            self.assertIn("parsed-float", report["note"])

            # Original exact-note duplicate rejection remains mandatory.
            add("exact", "test",
                "7 -3 -2 C#4 80 64 0 2\n8 -3 -2 C#4 80 64 1 -2\n9 -2 -1 Cb4 80 64 0 3\n")
            manifest.write_text(json.dumps({"version": 1, "dataset": "toy", "pieces": pieces}))
            with self.assertRaisesRegex(ValueError, "note sequence"):
                compare.load_manifest(manifest, alias_report=[])

    def test_octave_boundary_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "a"
            source.write_text("1 0 1 B#3 80 64 0 1\n")
            other = root / "b"
            other.write_text("1 5 6 C4 80 64 0 1\n")
            self.assertEqual(compare.relative_score(compare.read(source)[0]),
                             compare.relative_score(compare.read(other)[0]))
            # Parsed-float matching is not raw decimal identity.
            source.write_text("1 0.1234567890123456789 1 C4 80 64 0 1\n")
            other.write_text("1 0.1234567890123456790 1 C4 80 64 0 1\n")
            self.assertEqual(compare.relative_score(compare.read(source)[0]),
                             compare.relative_score(compare.read(other)[0]))
            for line in ("1 nan 2 C4 80 64 0 1", "1 0 inf C4 80 64 0 1",
                         "1 1 0 C4 80 64 0 1", "1 0 1 H4 80 64 0 1"):
                source.write_text(line + "\n")
                with self.assertRaises(ValueError):
                    compare.read(source)


if __name__ == "__main__":
    unittest.main()
