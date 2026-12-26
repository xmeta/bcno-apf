import os
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

from pig import evaluate, read
from predict import predict, score


class Prediction(unittest.TestCase):
    def test_invalid_time(self):
        for end in [0.0000001, 2148]:
            with self.assertRaises(ValueError):
                score([("x", 0, end, "C4", "0")])

    def test_prediction_rejects_score_drift(self):
        rows = "a 1 1.25 F#4 80 64 0 1\nb 0 0.5 C4 80 64 0 1\nc 0 1 C3 80 64 1 -1\n"
        changes = {
            "pitch": lambda tree, note: setattr(note.find("pitch/step"), "text", "G"),
            "duration": lambda tree, note: setattr(note.find("duration"), "text", "100"),
            "hand": lambda tree, note: setattr(note.find("staff"), "text", "2"),
            "cursor": lambda tree, note: setattr(tree.find(".//backup/duration"), "text", "1"),
            "divisions": lambda tree, note: setattr(tree.find(".//divisions"), "text", "480"),
            "tempo": lambda tree, note: ET.SubElement(tree.find(".//measure"), "sound", tempo="90"),
            "attribute": lambda tree, note: note.set("id", "wrong"),
            "notation": lambda tree, note: ET.SubElement(note.find("notations"), "articulations"),
            "finger-attribute": lambda tree, note: note.find(".//fingering").set("alternate", "yes"),
            "finger-child": lambda tree, note: ET.SubElement(note.find(".//fingering"), "other"),
            "namespace": lambda tree, note: setattr(note, "tag", "{urn:other}note"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, dest = root / "source", root / "prediction"
            source.write_text(rows, encoding="utf-8")
            for name in ("valid", *changes, "input-rewritten", "relaxation"):
                with self.subTest(name=name):
                    def solver(cmd, **kwargs):
                        tree = ET.parse(cmd[1])
                        notes = tree.findall(".//note")
                        for note in notes:
                            technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                            ET.SubElement(technical, "fingering").text = "1"
                        if name in changes:
                            changes[name](tree, notes[0])
                        elif name == "input-rewritten":
                            changes["pitch"](tree, notes[0])
                            tree.write(cmd[1], encoding="utf-8")
                        ET.indent(tree)
                        tree.write(cmd[2], encoding="utf-8", xml_declaration=True)
                        if name == "relaxation":
                            cmd[2].write_bytes(b"<!--bcno-apf-relaxation-v1 fake-->\n"
                                               + ET.tostring(tree.getroot(), encoding="utf-8"))

                    with patch("predict.subprocess.run", side_effect=solver):
                        if name == "valid":
                            predict(source, dest, "synthetic")
                            self.assertEqual(read(source)[0], read(dest)[0])
                            self.assertEqual(evaluate(dest, [source])["general"], 1.0)
                            dest.unlink()
                        else:
                            with self.assertRaises(ValueError):
                                predict(source, dest, "synthetic")
                            self.assertFalse(dest.exists())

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
