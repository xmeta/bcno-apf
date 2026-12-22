import hashlib
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from batch import run
from predict import score


class Batch(unittest.TestCase):
    def test_cursor_roundtrip(self):
        keys = [("a", 1, 2, "C3", "1"), ("b", 0, 2, "E3", "1"),
                ("c", 0, 1, "G3", "1"), ("d", 3, 2147.483647, "C4", "0")]
        cursor, times = 0, []
        for node in ET.fromstring(score(keys)).find(".//measure"):
            if node.tag == "attributes":
                self.assertEqual(node.findtext("divisions"), "500000")
                continue
            duration = int(node.findtext("duration"))
            if node.tag == "note":
                times.append((cursor, cursor + duration, int(node.findtext("staff"))))
            cursor += -duration if node.tag == "backup" else duration
        self.assertEqual(times, [(1000000, 2000000, 2), (0, 2000000, 2),
                                 (0, 1000000, 2), (3000000, 2147483647, 1)])

    def test_malformed_output_only_fails_one_prediction(self):
        def solver(cmd, **kwargs):
            tree = ET.parse(cmd[1])
            note = tree.find(".//note")
            if "--classic" in cmd and note.findtext("pitch/step") == "C":
                cmd[2].write_text("<broken>")
                return
            technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
            ET.SubElement(technical, "fingering").text = "1"
            tree.write(cmd[2])

        with tempfile.TemporaryDirectory() as tmp, patch("predict.subprocess") as cli:
            root = Path(tmp)
            pieces = []
            for step in "CDE":
                ref = root/step
                ref.write_text(f"1 0 1 {step}4 80 64 0 1\n")
                digest = hashlib.sha256(ref.read_bytes()).hexdigest()
                pieces.append(dict(id=step, split="test",
                                   references=[dict(file=step, sha256=digest)]))
            manifest = root/"split.json"
            manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=pieces)))
            cli.run.side_effect = solver
            report = run(manifest, Path(__file__))
            self.assertEqual(cli.run.call_count, 6)
            self.assertEqual(report["total"], 3)
            self.assertEqual(report["models"]["classic"]["failure_rate"], 1/3)
            self.assertEqual(report["models"]["bem"]["failures"], 0)
            self.assertIn("invalid prediction XML", report["pieces"]["C"]["classic"]["failure"])
            self.assertEqual(set(report["paired"]["pieces"]), {"D", "E"})
            # Missing output remains a file access error and aborts the run.
            cli.run.side_effect = None
            with self.assertRaises(FileNotFoundError):
                run(manifest, Path(__file__))

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_success_and_failure_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root/"model"
            weights.write_text("BEM-1-semitone-v2 2 2 16 3 5 12 6 2 10")
            pieces = []
            for name, text in [
                ("left", "1 0 1 C3 80 64 1 -5\n2 0 1 E3 80 64 1 -3\n"),
                ("right", "1 0 1 G4 80 64 0 1\n"),
                ("invalid", "1 0 2148 C4 80 64 0 2\n"),
                ("train", "1 0 1 D3 80 64 0 3\n"),
            ]:
                ref = root/name
                ref.write_text(text)
                pieces.append(dict(id=name, split="train" if name=="train" else "test",
                                   references=[dict(file=name, sha256=hashlib.sha256(
                                       ref.read_bytes()).hexdigest())]))
            manifest = root/"split.json"
            manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=pieces)))
            binary = Path(os.environ["BCNO_BIN"])
            report = run(manifest, binary, weights)
            self.assertEqual(report["total"], 3)
            self.assertEqual(report["paired_count"], 2)
            self.assertEqual(set(report["paired"]["pieces"]), {"left", "right"})
            for stats in report["models"].values():
                self.assertEqual(stats["failure_rate"], 1/3)
                self.assertLessEqual(stats["p50_ms"], stats["p95_ms"])
            weights.write_text("invalid")
            failed = run(manifest, binary, weights)
            self.assertIsNone(failed["paired"])
            self.assertEqual(failed["models"]["bem"]["failures"], 3)
            self.assertEqual(failed["models"]["classic"]["failures"], 1)
