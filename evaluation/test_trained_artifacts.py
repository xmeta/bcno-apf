"""Bind development evaluation to weights captured after each mock training."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import batch
import develop


class TrainedArtifacts(unittest.TestCase):
    def test_capture_before_later_training(self):
        for mutate in (False, True):
            with self.subTest(mutate=mutate), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                entries = []
                for name, pitch, split in (("t", "E4", "train"),
                                           ("a", "C4", "validation"),
                                           ("b", "D4", "validation")):
                    ref = root / name
                    ref.write_text(f"1 0 1 {pitch} 80 64 0 1\n")
                    entries.append(dict(id=name, split=split, references=[
                        dict(file=name, sha256=hashlib.sha256(ref.read_bytes()).hexdigest())]))
                manifest = root / "manifest.json"
                manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=entries)))
                binary = root / "binary"
                binary.write_bytes(b"mock")
                model, crf, context = (root / n for n in ("p.weights", "c.weights", "x.weights"))
                seen = []

                def train(train, binary, path, crf=False, context=False, **kwargs):
                    self.assertEqual(set(train), {"t"})
                    path.write_bytes(b"X" if context else b"C" if crf else b"A")
                    if crf and mutate:
                        model.write_bytes(b"B")
                    return {} if crf or context else None

                def predict(source, out, binary, classic=False, weights=None, context_model=None):
                    path = weights if weights is not None else context_model
                    if path is not None:
                        seen.append(path)
                        self.assertIn(path.read_bytes(), (b"A", b"C", b"X"))
                    out.write_bytes(source.read_bytes())

                with patch.object(develop, "train_model", side_effect=train), \
                     patch.object(batch, "predict", side_effect=predict):
                    if mutate:
                        with self.assertRaisesRegex(ValueError, "perceptron: model changed after training capture"):
                            develop.develop(manifest, binary, model, crf, context)
                        self.assertFalse(seen)
                    else:
                        report = develop.develop(manifest, binary, model, crf, context)
                        self.assertEqual(report["model_hashes"], {
                            n: hashlib.sha256(value).hexdigest()
                            for n, value in (("perceptron", b"A"), ("crf", b"C"), ("context", b"X"))})
                        self.assertEqual(report["common"]["count"], 2)
                        self.assertEqual(len(seen), 6)
                        self.assertTrue(all(not path.exists() for path in seen))

    def test_expected_digest_set_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights"
            weights.write_bytes(b"A")
            with self.assertRaisesRegex(ValueError, "digest set mismatch"):
                batch.snapshot_models({"classic": None, "bem": weights}, root, {})
            self.assertFalse((root / "1").exists())


if __name__ == "__main__":
    unittest.main()
