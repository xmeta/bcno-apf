import csv
import gzip
import tempfile
import unittest
from pathlib import Path

from sky_release_audit import audit, interval_overlaps


class ReleaseAuditTest(unittest.TestCase):
    def test_interval_overlaps_nested_and_touching(self):
        rows = [dict(source="s", start=a, end=b)
                for a, b in [(0, 10), (1, 2), (3, 4), (5, 5.0005), (10, 11)]]
        rows.append(dict(source="other", start=1, end=2))
        self.assertEqual(interval_overlaps(rows), (2, 1))

    def test_metadata_reservation_and_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "metadata").mkdir()
            (root / "download_manifest.json").write_text("{}", encoding="utf-8")
            fields = ["path", "participant_id", "source_take", "piece_id", "task",
                      "take_start_sec", "take_end_sec"]
            metadata = [
                ["data/a", "1", "a", "p", "graded", "0", "1"],
                ["data/b", "1", "b", "q", "graded", "0", "1"],
                ["data/c", "2", "c", "p", "graded", "0", "1"],
                ["data/d", "2", "d", "q", "graded", "0", "1"],
            ]
            with (root / "metadata" / "performances.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(fields)
                w.writerows(metadata)
            for path, *_ in metadata:
                p = root / path
                p.mkdir(parents=True)
                with gzip.open(p / "fingering_imputed.csv.gz", "wt") as f:
                    f.write("note_idx,hand,finger,tier\n0,R,2,A\n")
            (root / "data/a/fingering_human.csv.gz").touch()
            result = audit(root)
            self.assertEqual(result["label_files"], 4)
            self.assertEqual(result["candidate_pool_excluding_human_people_and_exact_pieces"],
                             {"graded": {"A": 1}})
            (root / "data/a/fingering_imputed.csv.gz").unlink()
            result = audit(root)
            self.assertEqual(result["human_files"], 1)
            self.assertEqual(result["candidate_pool_excluding_human_people_and_exact_pieces"],
                             {"graded": {"A": 1}})
            (root / "data/extra").mkdir()
            (root / "data/extra/fingering_human.csv.gz").touch()
            with self.assertRaisesRegex(ValueError, "human label files absent"):
                audit(root)
            (root / "data/extra/fingering_human.csv.gz").unlink()
            (root / "data/extra/fingering_imputed.csv.gz").touch()
            with self.assertRaisesRegex(ValueError, "absent"):
                audit(root)


if __name__ == "__main__":
    unittest.main()
