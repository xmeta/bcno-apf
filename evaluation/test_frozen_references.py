"""Standalone compare must score both predictions against the same verified reference rows."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare
from pig import read, parse


class FrozenReferences(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base"
        self.candidate = self.root / "candidate"
        self.base.mkdir()
        self.candidate.mkdir()
        self.refs = []
        entries = []
        for piece, pitch in (("a", "C4"), ("b", "D4")):
            ref = self.root / (piece + ".txt")
            text = f"1 0 1 {pitch} 80 64 0 1\n"
            ref.write_text(text, encoding="utf8")
            self.refs.append(ref)
            entries.append(dict(id=piece, split="test", references=[
                dict(file=ref.name, sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
            ]))
            for model in (self.base, self.candidate):
                (model / ref.name).write_text(text, encoding="utf8")
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=entries)))

    def test_mutation_after_first_score_uses_frozen_rows(self):
        original = compare.evaluate_rows
        calls = 0

        def score(keys, labels, frozen):
            nonlocal calls
            result = original(keys, labels, frozen)
            if calls % 2 == 0:
                ref = frozen[0][0]
                ref.write_text(ref.read_text().replace("64 0 1", "64 0 2"))
            calls += 1
            return result

        with patch.object(compare, "evaluate_rows", side_effect=score):
            result = compare.compare(self.manifest, self.base, self.candidate, trials=10)
        self.assertEqual(calls, 4)
        self.assertTrue(all(row["delta"] == 0 for row in result["summary"].values()))
        self.assertTrue(all(ref.read_text().endswith("0 2\n") for ref in self.refs))
        for pair in result["pieces"].values():
            self.assertEqual(pair[0], pair[1])
            self.assertEqual(pair[0]["general"], 1)

    def test_mutation_after_manifest_check_is_rejected(self):
        original = compare.load_manifest

        def load(*args, **kwargs):
            result = original(*args, **kwargs)
            ref = self.refs[0]
            ref.write_text(ref.read_text().replace("64 0 1", "64 0 2"))
            return result

        with patch.object(compare, "load_manifest", side_effect=load), \
             patch.object(compare, "evaluate_rows") as score:
            with self.assertRaisesRegex(ValueError, "changed reference"):
                compare.compare(self.manifest, self.base, self.candidate, trials=10)
        score.assert_not_called()

    def test_parser_preserves_bom_crlf(self):
        path = self.refs[0]
        raw = b"\xef\xbb\xbf//comment\r\n1 0 1 C4 80 64 0 1\r\n"
        path.write_bytes(raw)
        self.assertEqual(read(path), parse(raw.decode("utf-8-sig"), path))


if __name__ == "__main__":
    unittest.main()
