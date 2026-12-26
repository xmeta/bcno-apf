import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from compare import compare, load_manifest
from test_pig import write


class Comparison(unittest.TestCase):
    def test_ambiguous_manifest_fields_are_rejected_before_split_or_references(self):
        # Opaque metadata bytes; never parse or produce any musical material.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root/"split.json"
            paths = [root/"a", root/"b"]
            payloads = [b"opaque-a", b"opaque-b"]
            for path, data in zip(paths, payloads):
                path.write_bytes(data)
            pieces = [dict(id=name, split=split, references=[
                dict(file=path.name, sha256=hashlib.sha256(data).hexdigest())])
                for name, split, path, data in zip(("A", "B"), ("train", "validation"),
                                                  paths, payloads)]
            ordinary = json.dumps(dict(version=1, dataset="abstract", pieces=pieces))
            # This stand-in returns distinct symbolic rows of the parser
            # contract; they are not notes from any score.
            def opaque_parse(data, path):
                return [(0, 0, 1, data, 0)], []
            with patch("compare.parse", side_effect=opaque_parse) as parse:
                manifest.write_text(ordinary)
                digests = {}
                dataset, manifest_sha, train, validation = load_manifest(
                    manifest, development=True, reference_digests=digests)
                self.assertEqual((dataset, manifest_sha), ("abstract",
                    hashlib.sha256(ordinary.encode()).hexdigest()))
                self.assertEqual(train, {"A": [paths[0]]})
                self.assertEqual(validation, {"B": [paths[1]]})
                self.assertEqual(digests, {path: hashlib.sha256(data).hexdigest()
                                          for path, data in zip(paths, payloads)})
                self.assertEqual(parse.call_count, 2)
                parse.reset_mock()

                # A real plain test split is still a hard error.
                manifest.write_text(ordinary.replace('"split": "train"', '"split": "test"'))
                with self.assertRaisesRegex(ValueError, "development manifest must exclude test"):
                    load_manifest(manifest, development=True)
                parse.assert_not_called()

                # This used to pass the development gate as train (last wins).
                # Reject all nesting levels before any reference reads.
                first_hash = hashlib.sha256(payloads[0]).hexdigest()
                ambiguous = [
                    ordinary.replace('"split": "train"', '"split": "test", "split": "train"'),
                    ordinary.replace('"version": 1', '"version": 0, "version": 1'),
                    ordinary.replace('"id": "A"', '"id": "other", "id": "A"'),
                    ordinary.replace('"file": "a"', '"file": "other", "file": "a"'),
                    ordinary.replace(f'"sha256": "{first_hash}"',
                                     f'"sha256": "{"0"*64}", "sha256": "{first_hash}"'),
                ]
                real_read = Path.read_bytes
                def manifest_only(path):
                    self.assertEqual(path, manifest)
                    return real_read(path)
                for raw in ambiguous:
                    with self.subTest(raw=raw):
                        manifest.write_text(raw)
                        with patch.object(Path, "read_bytes", autospec=True,
                                          side_effect=manifest_only):
                            with self.assertRaisesRegex(ValueError, "duplicate manifest JSON field"):
                                load_manifest(manifest, development=True)
                parse.assert_not_called()

                manifest.write_text(ordinary.replace(first_hash, "0"*64))
                with self.assertRaisesRegex(ValueError, "changed or duplicated reference"):
                    load_manifest(manifest, development=True)
                parse.assert_not_called()

    def test_prediction_digests_identify_exact_scored_bytes(self):
        # Opaque metadata strings, not musical notes or predictions.
        # Keep the actual comparison/bootstrap orchestration; substitute the
        # corpus and parser/evaluator with abstract score inputs.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base, candidate = root/"base", root/"candidate"
            base.mkdir()
            candidate.mkdir()
            tests = {"A": [], "B": []}
            files = [folder/(piece + ".txt") for piece in tests
                     for folder in (base, candidate)]
            initial = [b"\xef\xbb\xbfopaque-a\r\n", b"opaque-b\r",
                       b"opaque-c\n", b"opaque-d"]
            raw_by_file = dict(zip(files, initial))
            for path, raw in raw_by_file.items():
                path.write_bytes(raw)
            parsed = []
            def parse_prediction(text, path):
                parsed.append((path, text))
                return [path.name], [text]
            def read_prediction(path):
                return parse_prediction(path.read_text(encoding="utf-8-sig"), path)
            def evaluate_prediction(keys, labels, frozen):
                # Different opaque inputs deliberately have equal scores.
                return {"general": 0.5}
            with patch("compare.load_manifest", return_value=("abstract", "manifest", tests)), \
                 patch("compare.freeze_references", return_value=(None, [])), \
                 patch("compare.read", side_effect=read_prediction) as read, \
                 patch("compare.parse", side_effect=parse_prediction), \
                 patch("compare.evaluate_rows", side_effect=evaluate_prediction):
                normal = compare(root/"unused", base, candidate, trials=10)
                normal_parsed = parsed[:]
                self.assertEqual(read.call_count, 4)
                parsed.clear()
                read.reset_mock()
                fixed = compare(root/"unused", base, candidate, trials=10, prediction_digests=True)
                read.assert_not_called()
                self.assertEqual(parsed, normal_parsed)
                expected = {piece: {
                    role: hashlib.sha256(raw_by_file[folder/(piece + ".txt")]).hexdigest()
                    for role, folder in (("baseline", base), ("candidate", candidate))}
                    for piece in tests}
                self.assertEqual(fixed.pop("prediction_sha256"), expected)
                self.assertEqual(json.dumps(fixed), json.dumps(normal))

                # Replace content after each parse begins. The report still
                # binds the bytes already in memory, not a later file read.
                def replace_after_parse(text, path):
                    path.write_bytes(b"changed")
                    return parse_prediction(text, path)
                with patch("compare.parse", side_effect=replace_after_parse):
                    changed = compare(root/"unused", base, candidate, trials=10,
                                      prediction_digests=True)
                self.assertEqual(changed.pop("prediction_sha256"), expected)
                self.assertEqual(json.dumps(changed), json.dumps(normal))
                later = compare(root/"unused", base, candidate, trials=10, prediction_digests=True)
                self.assertNotEqual(later.pop("prediction_sha256"), expected)
                self.assertEqual(json.dumps(later), json.dumps(normal))

                files[0].unlink()
                with self.assertRaises(FileNotFoundError):
                    compare(root/"unused", base, candidate, prediction_digests=True)
                files[0].write_bytes(b"\xff")
                with self.assertRaises(UnicodeDecodeError):
                    compare(root/"unused", base, candidate, prediction_digests=True)
                files[0].write_bytes(b"invalid")
                with patch("compare.parse", side_effect=ValueError("invalid opaque prediction")):
                    with self.assertRaisesRegex(ValueError, "invalid opaque prediction"):
                        compare(root/"unused", base, candidate, prediction_digests=True)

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
