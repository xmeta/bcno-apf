"""Synthetic weight-file races in batch evaluation."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch


class FrozenModels(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.binary = root / "binary"
        self.binary.write_bytes(b"mock")
        self.weights = root / "model.weights"
        self.weights.write_bytes(b"A")
        entries = []
        for name, pitch in (("a", "C4"), ("b", "D4")):
            ref = root / name
            ref.write_text(f"1 0 1 {pitch} 80 64 0 1\n")
            entries.append(dict(id=name, split="test", references=[
                dict(file=name, sha256=hashlib.sha256(ref.read_bytes()).hexdigest())]))
        self.manifest = root / "manifest.json"
        self.manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=entries)))

    def test_persistently_changed_snapshot_is_rejected_and_cleaned_up(self):
        seen = []

        def predict(source, out, binary, classic=False, weights=None, **kwargs):
            out.write_bytes(source.read_bytes())
            if weights is not None:
                seen.append(weights)
                weights.write_bytes(b"B")

        with patch.object(batch, "predict", side_effect=predict):
            with self.assertRaisesRegex(ValueError, "evaluation inputs changed"):
                batch.run(self.manifest, self.binary, self.weights)
        self.assertEqual(self.weights.read_bytes(), b"A")
        self.assertEqual(len(seen), 2)
        self.assertFalse(seen[0].exists())

    def test_transient_weight_mutation_does_not_change_evaluated_bytes(self):
        for restore in (True, False):
            with self.subTest(restore=restore):
                self.weights.write_bytes(b"A")
                calls = 0
                seen = []

                def predict(source, out, binary, classic=False, weights=None, **kwargs):
                    nonlocal calls
                    calls += 1
                    if weights is not None:
                        self.assertNotEqual(weights, self.weights)
                        self.assertEqual(weights.name, self.weights.name)
                        self.assertEqual(weights.read_bytes(), b"A")
                        seen.append(weights)
                    out.write_bytes(source.read_bytes())
                    if calls == 1:
                        self.weights.write_bytes(b"B")
                    if calls == 2 and restore:
                        self.weights.write_bytes(b"A")

                with patch.object(batch, "predict", side_effect=predict):
                    if restore:
                        report = batch.run(self.manifest, self.binary, self.weights)
                        self.assertEqual(report["weights_sha256"], hashlib.sha256(b"A").hexdigest())
                        self.assertEqual(report["paired"]["summary"]["general"]["delta"], 0)
                    else:
                        with self.assertRaisesRegex(ValueError, "evaluation inputs changed"):
                            batch.run(self.manifest, self.binary, self.weights)
                self.assertEqual(calls, 4)
                self.assertEqual(len(seen), 2)
                self.assertEqual(seen[0], seen[1])
                self.assertFalse(seen[0].exists())


if __name__ == "__main__":
    unittest.main()
