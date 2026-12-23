"""Artificial reference races in batch inference and development training."""
import hashlib
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import batch
import compare
import develop


class FrozenBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.binary = self.root / "binary"
        self.binary.write_bytes(b"mock binary")

    def manifest(self, development=False):
        entries = []
        refs = []
        for name, pitch, split in (("a", "C4", "train" if development else "test"),
                                   ("b", "D4", "validation" if development else "test")):
            ref = self.root / name
            ref.write_text(f"1 0 1 {pitch} 80 64 0 1\n", encoding="utf8")
            refs.append(ref)
            entries.append(dict(id=name, split=split, references=[
                dict(file=name, sha256=hashlib.sha256(ref.read_bytes()).hexdigest())]))
        path = self.root / "manifest.json"
        path.write_text(json.dumps(dict(version=1, dataset="toy", pieces=entries)))
        return path, refs

    def test_transient_batch_mutation_and_snapshot_cleanup(self):
        manifest, refs = self.manifest()
        original = batch.evaluate_rows
        seen = []
        scores = 0

        def predict(source, out, *args, **kwargs):
            seen.append(source)
            self.assertNotIn(source, refs)
            self.assertTrue(source.read_text().endswith("0 1\n"))
            out.write_bytes(source.read_bytes())

        def evaluate(keys, labels, frozen):
            nonlocal scores
            result = original(keys, labels, frozen)
            scores += 1
            if scores == 1:
                refs[0].write_text(refs[0].read_text().replace("64 0 1", "64 0 2"))
            elif scores == 2:
                refs[0].write_text(refs[0].read_text().replace("64 0 2", "64 0 1"))
            return result

        with patch.object(batch, "predict", side_effect=predict), \
             patch.object(batch, "evaluate_rows", side_effect=evaluate):
            result = batch.run(manifest, self.binary)
        self.assertEqual(scores, 4)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[2], seen[3])
        self.assertNotEqual(seen[0], seen[2])
        self.assertTrue(all(not p.exists() for p in seen))
        self.assertEqual(result["paired_count"], 2)
        self.assertTrue(all(s["delta"] == 0 for s in result["paired"]["summary"].values()))

    def test_development_freezes_training_rows(self):
        manifest, refs = self.manifest(development=True)
        digests = {}
        _, _, train, validation = compare.load_manifest(
            manifest, development=True, reference_digests=digests)
        self.assertEqual(set(digests), set(refs))
        original = develop.freeze_references

        def freeze(*args, **kwargs):
            result = original(*args, **kwargs)
            refs[0].write_text(refs[0].read_text().replace("64 0 1", "64 0 2"))
            return result

        def trainer(cmd, **kwargs):
            xml = ET.parse(cmd[3])
            self.assertEqual(xml.findtext(".//fingering"), "1")
            return None

        with patch.object(develop, "freeze_references", side_effect=freeze), \
             patch.object(develop.subprocess, "run", side_effect=trainer) as run:
            develop.train_model(train, self.binary, self.root/"model",
                                reference_digests=digests)
        run.assert_called_once()
        with patch.object(develop.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "changed reference"):
                develop.train_model(train, self.binary, self.root/"model2",
                                    reference_digests=digests)
        run.assert_not_called()
        self.assertEqual(set(validation), {"b"})


if __name__ == "__main__":
    unittest.main()
