import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from compare import load_manifest
from develop import develop, parse_crf_diagnostics


def fixture(root):
    pieces = []
    for name, text in [
        ("train", "1 0 0.1 C4 80 64 0 1\n2 0.1 0.2 C4 80 64 0 1\n"),
        ("right", "1 0 1 C4 80 64 0 1\n2 1 2 D4 80 64 0 2\n"),
        ("left", "1 0 1 C3 80 64 1 -5\n2 0 1 E3 80 64 1 -3\n"),
        ("wide", "1 0 1 A0 80 64 0 1\n2 0 1 C8 80 64 0 5\n"),
    ]:
        path = root/name
        path.write_bytes(text.encode())
        pieces.append(dict(id=name, split="train" if name=="train" else "validation",
                           references=[dict(file=name, sha256=hashlib.sha256(
                               path.read_bytes()).hexdigest())]))
    manifest = root/"dev.json"
    manifest.write_bytes(json.dumps(dict(version=1, dataset="toy-v1", pieces=pieces)).encode())
    return manifest


class Development(unittest.TestCase):
    def test_diagnostic_schema(self):
        row = dict(iterations=1, nodes=5, edges=12, stop="no_improving_step",
                   initial_objective=2., objective=1., quantized_objective=1.1)
        encode = lambda x: "CRF " + json.dumps(x)
        self.assertEqual(parse_crf_diagnostics(encode(row)), row)
        for bad in ({}, dict(row, nodes=True), dict(row, objective=float("nan")),
                    dict(row, objective=3.), dict(row, stop="unknown")):
            with self.assertRaises(ValueError):
                parse_crf_diagnostics(encode(bad))
        for bad in ("", encode(row) + "\n" + encode(row)):
            with self.assertRaises(ValueError):
                parse_crf_diagnostics(bad)

    def test_no_test_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(Path(tmp))
            data = json.loads(path.read_bytes())
            data["pieces"].append(dict(id="hidden", split="test",
                                       references=[dict(file="absent")]))
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "exclude test"):
                load_manifest(path, development=True)

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_context_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = develop(fixture(root), Path(os.environ["BCNO_BIN"]),
                             root/"perceptron", root/"crf", root/"context")
            self.assertEqual(result["protocol"], "development-context-v1")
            self.assertEqual(set(result["model_hashes"]), {"perceptron", "crf", "context"})
            self.assertEqual(result["context_training"]["model_version"], "BEM-2-context-v1")
            self.assertEqual(result["common"]["count"], 2)
            self.assertEqual(result["models"]["context"]["failures"], 1)
            self.assertIn("context_minus_crf", result["common"]["comparisons"])
            self.assertIn("context_minus_bem", result["zero_on_failure"]["comparisons"])

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_crf_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = fixture(root)
            result = develop(manifest, Path(os.environ["BCNO_BIN"]),
                             root/"perceptron", root/"crf")
            self.assertIn("crf_training", result)
            self.assertEqual(set(result["model_hashes"]), {"perceptron", "crf"})
            self.assertEqual(result["common"]["count"], 2)
            self.assertIn("crf_minus_perceptron", result["common"]["comparisons"])
            self.assertEqual(result["models"]["crf"]["failures"], 1)

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_train_only_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = fixture(root)
            binary = Path(os.environ["BCNO_BIN"])
            report = develop(path, binary, root/"model")
            self.assertEqual(report["common"]["count"], 2)
            self.assertEqual(report["zero_on_failure"]["count"], 3)
            for m in ("classic", "bem", "perceptron"):
                self.assertAlmostEqual(report["common"]["means"][m]["general"] * 2/3,
                                       report["zero_on_failure"]["means"][m]["general"])
            data = json.loads(path.read_bytes())
            ref = data["pieces"][1]["references"][0]
            changed = (root/"right").read_bytes().replace(b"0 2\n", b"0 5\n")
            (root/"right").write_bytes(changed)
            ref["sha256"] = hashlib.sha256(changed).hexdigest()
            path.write_text(json.dumps(data))
            second = develop(path, binary, root/"other")
            self.assertEqual(report["weights_sha256"], second["weights_sha256"])

if __name__ == "__main__":
    import sys
    destination = Path(sys.argv[1])
    destination.mkdir()
    print(fixture(destination))
