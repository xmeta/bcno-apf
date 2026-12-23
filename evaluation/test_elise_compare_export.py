import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from elise_compare_export import COHORTS, COUNT_KEYS, export, verify_source, _export_verified_archive, checked_counts, sha256, ARCHIVED_SHA256, CORPUS_REVISION


def count():
    return {
        "notes": 12, "labelled": 10, "presses": 11, "matched": 11,
        "unmatched": 1, "both": 8, "same": 7, "sure": 6,
        "sure_same": 5, "added": 2, "other_hand": 1,
        "absolute_offset_us": 100,
    }


class ExportTests(unittest.TestCase):
    def test_sha256_strict_format(self):
        for value in ("+" + "a" * 63, "_" + "a" * 63, " " + "a" * 63, "g" * 64):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    sha256(value, "test")

    def test_zero_match_offset(self):
        values = {key: 0 for key in COUNT_KEYS}
        values["absolute_offset_us"] = 1
        with self.assertRaisesRegex(ValueError, "nonzero offset"):
            checked_counts(values, "test")

    def test_sure_disagreement_subset(self):
        values = count()
        values["sure_same"] = 4
        with self.assertRaisesRegex(ValueError, "sure disagreement"):
            checked_counts(values, "test")

    def test_metadata_digest_rejected(self):
        from unittest.mock import patch
        self.full.write_bytes(b"synthetic")
        self.meta.write_bytes(b"wrong metadata")
        with patch("elise_compare_export.ARCHIVED_SHA256", hashlib.sha256(b"synthetic").hexdigest()):
            with self.assertRaisesRegex(ValueError, "metadata digest"):
                export(self.full, self.meta, self.source)

    def test_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.py"
            path.write_bytes(b"x=1\ny=2\n")
            for raw in (b"x=1\ny=2\n", b"x=1\r\ny=2\r\n"):
                verify_source(path, hashlib.sha256(raw).hexdigest())
            with self.assertRaises(ValueError):
                verify_source(path, hashlib.sha256(b"x=2\ny=2\n").hexdigest())

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "sources"
        self.source.mkdir()
        self.hashes = {}
        for name in ("elise_compare.py", "elise_labels.py", "elise_contact.py", "for_elise.py"):
            raw = (name + "\n").encode()
            (self.source / name).write_bytes(raw)
            self.hashes[name] = hashlib.sha256(raw).hexdigest()
        self.hashes["index"] = "0" * 64
        self.hashes["key_bounds"] = "1" * 64
        self.full = self.root / "full.json"
        self.meta = self.root / "metadata.json"
        self.rows = [{"piece_id": n, "subject_id": group}
                     for group in range(15)
                     for n in range((0, 15, 23, 30, 34, 36, 46, 68, 79, 96, 104, 105, 122, 133, 146)[group],
                                    (15, 23, 30, 34, 36, 46, 68, 79, 96, 104, 105, 122, 133, 146, 153)[group])]
        self.data = {
            "corpus_revision": "ea14b581cbc33d8f2d0aca8e609e3e5c62423e50",
            "sha256": self.hashes,
            "counts": {**{f"pianist {i}": count() for i in range(15)},
                       **{key: ({field: value * 15 for field, value in count().items()}
                                if key == "all" else count()) for key in COHORTS}},
            "private_performer": {"identity": "DO NOT EXPORT"},
        }

    def generate(self):

        self.full.write_text(json.dumps(self.data), encoding="utf-8")
        self.meta.write_text(json.dumps(self.rows), encoding="utf-8")
        return _export_verified_archive(self.full.read_bytes(), self.meta, self.source)

    def test_allowlist_and_derived_count(self):
        result = self.generate()
        self.assertEqual(result["counts"]["all"]["unmatched_presses"], 0)
        self.assertEqual(set(result["counts"]), set(COHORTS))
        self.assertEqual(set(result["counts"]["all"]), set(COUNT_KEYS))
        self.assertNotIn("private_performer", result)
        self.assertNotIn("identity", json.dumps(result))
        self.assertNotIn("private-", json.dumps(result))
        self.assertEqual(len(result["sha256"]), 6)

    def test_unknown_private_counts_are_suppressed(self):
        self.data["counts"]["pianist 0"]["secret"] = "IDENTIFIER"
        self.data["counts"]["all"]["secret"] = "IDENTIFIER"
        self.assertNotIn("IDENTIFIER", json.dumps(self.generate()))

    def test_source_tampering_rejected(self):
        self.generate()
        (self.source / "for_elise.py").write_text("tampered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.generate()

    def test_invalid_counts_rejected(self):
        for key, value in (
            ("matched", 13), ("unmatched", 0), ("both", 12),
            ("same", 9), ("sure_same", 8), ("presses", -1),
            ("notes", True), ("unmatched_presses", 1),
        ):
            with self.subTest(key=key):
                original = copy.deepcopy(self.data)
                self.data["counts"]["all"][key] = value
                with self.assertRaises(ValueError):
                    self.generate()
                self.data = original

    def test_pinned_archive_rejected_for_synthetic_input(self):
        self.full.write_text(json.dumps(self.data), encoding="utf-8")
        self.meta.write_text(json.dumps(self.rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "archive digest"):
            export(self.full, self.meta, self.source)

    def test_missing_required_count_rejected(self):
        del self.data["counts"]["all"]["notes"]
        with self.assertRaisesRegex(ValueError, "missing required count"):
            self.generate()

    def test_sparse_counter_optional_zero(self):
        del self.data["counts"]["pianist 3"]["other_hand"]
        self.data["counts"]["all"]["other_hand"] -= 1
        self.assertEqual(self.generate()["counts"]["all"]["other_hand"], 14)

    def test_invalid_new_invariants(self):
        for key,value in (("labelled", 200), ("other_hand", 4), ("added", 3)):
            with self.subTest(key=key):
                original=copy.deepcopy(self.data)
                self.data["counts"]["second test"][key]=value
                with self.assertRaises(ValueError):
                    self.generate()
                self.data=original

    def test_performer_sum_rejected(self):
        self.data["counts"]["pianist 1"]["absolute_offset_us"] += 1
        with self.assertRaisesRegex(ValueError, "per-pianist sum"):
            self.generate()

    def test_second_test_performer_bound_rejected(self):
        self.data["counts"]["second test"]["absolute_offset_us"] = 500
        with self.assertRaisesRegex(ValueError, "second test performer-bound"):
            self.generate()

    def test_missing_cohort_rejected(self):
        del self.data["counts"]["second test"]
        with self.assertRaises(ValueError):
            self.generate()

    def test_duplicate_metadata_rejected(self):
        self.rows[0]["piece_id"] = 1
        with self.assertRaisesRegex(ValueError, "membership"):
            self.generate()

    def test_subject_mapping_rejected(self):
        self.rows[0]["subject_id"] = 99
        with self.assertRaisesRegex(ValueError, "mapping"):
            self.generate()

    def test_invalid_subject_id_rejected(self):
        for value in (True, -1, "0", None):
            with self.subTest(value=value):
                self.rows[0]["subject_id"] = value
                with self.assertRaisesRegex(ValueError, "invalid metadata subject"):
                    self.generate()

    def test_boolean_piece_id_rejected(self):
        self.rows[0]["piece_id"] = False
        with self.assertRaisesRegex(ValueError, "membership"):
            self.generate()

    def test_extra_cohort_count_rejected(self):
        self.data["counts"]["second test"]["notes"] = 200
        self.data["counts"]["second test"]["unmatched"] = 189
        with self.assertRaisesRegex(ValueError, "exceeds all"):
            self.generate()


if __name__ == "__main__":
    unittest.main()
