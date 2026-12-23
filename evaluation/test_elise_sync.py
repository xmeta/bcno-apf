import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import subprocess
import json
from elise_sync import coverage, audit


class CoverageTests(unittest.TestCase):
    def test_boundary(self):
        t = 60 * 1001 / 60000
        notes = [{"onset_seconds": 0, "end_seconds": t},
                 {"onset_seconds": t, "end_seconds": t+1}]
        self.assertEqual(coverage(60, notes), (2, t, t+1, -1, 1, 1))

    def test_invalid(self):
        for a, b in ((-1, 1), (1, 1), (2, 1), (0, float("inf")), (False, 1), ("0", 1)):
            with self.assertRaises(ValueError):
                coverage(60, [{"onset_seconds": a, "end_seconds": b}])
        with self.assertRaises(ValueError):
            coverage(0, [])

    def test_audit_integration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "fake.exe"
            binary.write_bytes(b"fake")
            d = root / "dataset" / "sample"
            (d / "vis").mkdir(parents=True)
            midi = d / "midi.mid"
            midi.write_bytes(b"midi")
            metadata = d / "vis" / "metadata.json"
            metadata.write_text(json.dumps({"num_frames": 60}))

            def fake(args, **kwargs):
                Path(args[-1]).write_text(json.dumps({"version": 1, "notes": [
                    {"onset_seconds": 0, "end_seconds": 1}]}))
                return subprocess.CompletedProcess(args, 0, b"", b"")

            with patch("elise_sync.subprocess.run", side_effect=fake):
                result = audit(root, binary)
                self.assertEqual(result["notes"], 1)
                self.assertEqual(len(result["ordered_input_sha256"]), 64)
                metadata.write_text(json.dumps({"num_frames": True}))
                with self.assertRaises(ValueError):
                    audit(root, binary)
            metadata.write_text(json.dumps({"num_frames": 60}))
            with patch("elise_sync.subprocess.run", return_value=
                       subprocess.CompletedProcess([], 2, b"", b"failure")):
                with self.assertRaises(RuntimeError):
                    audit(root, binary)

            def changed(args, **kwargs):
                midi.write_bytes(b"changed")
                return fake(args, **kwargs)

            with patch("elise_sync.subprocess.run", side_effect=changed):
                with self.assertRaisesRegex(ValueError, "input changed"):
                    audit(root, binary)
