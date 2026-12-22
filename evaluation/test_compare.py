import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from compare import compare
from test_pig import write


class Comparison(unittest.TestCase):
    def test_paired_and_frozen(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = root/"base", root/"candidate"
            a.mkdir()
            b.mkdir()
            manifest = root/"split.json"
            pieces = []
            for name, label in [("A", "1"), ("B", "2"), ("C", "3")]:
                ref = write(root/name, [label, "-2"])
                if name == "B":
                    ref.write_text(ref.read_text().replace("C4", "D4"))
                pieces.append(dict(id=name, split="train" if name=="C" else "test",
                                   references=[dict(file=name, sha256=hashlib.sha256(
                                       ref.read_bytes()).hexdigest())]))
                if name != "C":
                    write(a/(name+".txt"), ["5", "-2"])
                    write(b/(name+".txt"), [label, "-2"])
            manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=pieces)))
            for folder in (a,b):
                path = folder/"B.txt"
                path.write_text(path.read_text().replace("C4", "D4"))
            with self.assertRaisesRegex(ValueError, "note sequence"):
                compare(manifest, a, b)
            ref.write_text(ref.read_text().replace("C4", "E4"))
            pieces[-1]["references"][0]["sha256"] = hashlib.sha256(ref.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(dict(version=1, dataset="toy", pieces=pieces)))
            result = compare(manifest, a, b, trials=100)
            self.assertEqual(set(result["pieces"]), {"A","B"})
            self.assertEqual(result["summary"]["general"]["ci95"], [.5, .5])
            write(root/"B", ["5", "-2"])
            with self.assertRaises(ValueError):
                compare(manifest, a, b)
