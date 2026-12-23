import copy
import json
import tempfile
import unittest
from pathlib import Path

from final_test import RIVALS, SYSTEM, RunLog, check_recordings, check_size, summarize


def row(work, pianist):
    return dict(composer="c", piece=work, work=work, pianist=pianist)


class FinalTest(unittest.TestCase):
    def test_overlap_with_used_recordings_is_refused(self):
        audit = dict(splits={"a": dict(role="train"), "h": dict(role="excluded"), "x": dict(role="excluded"),
                             "t": dict(role="excluded")},
                     sha256={"Fingering_GT/h.tsv": "0"})
        good = dict(test={"t": row("new", "P")},
                    used={"a": row("old", "Q"), "h": row("other", "P")}, tried={"x": row("third", "R")})

        def check(listed, works={"a": "old"}, **changes):
            metadata = {k: dict(composer="c", piece=r["piece"], P1_name=r["pianist"],
                                P2_name=None, performance_method="Solo")
                        for part in listed.values() for k, r in part.items()}
            metadata.get("t", {}).update(changes)
            check_recordings(listed, audit, metadata, works)
        check(good)
        for part, key, value in (("test", "t", row("old", "P")),      # training work
                                 ("test", "t", row("other", "P")),    # human-labelled work
                                 ("test", "t", row("new", "Q")),      # training pianist
                                 ("test", "t", row("third", "P")),    # work tried in training
                                 ("test", "t", row("new", "R")),      # pianist tried
                                 ("test", "t", row("New", "P")),      # not the canonical form
                                 ("test", "z", row("newer", "P")),    # not in the audit
                                 ("tried", "a", row("old", "Q")),     # listed twice
                                 ("test", "a", row("new", "P")),      # training recording
                                 ("test", "h", row("new", "P")),      # human-labelled one
                                 ("test", "t", dict(row("new", "P"), work=""))):
            bad = copy.deepcopy(good)
            bad[part][key] = value
            with self.assertRaises(ValueError, msg=(key, value)):
                check(bad)
        for part, key in (("test", "t"), ("used", "a"), ("used", "h")):
            bad = copy.deepcopy(good)
            del bad[part][key]
            with self.assertRaises(ValueError):
                check(bad)
        for changes in (dict(P1_name="other"), dict(P2_name="S"), dict(piece="other"),
                        dict(performance_method="4 hands"), dict(works={"a": "older"})):
            with self.assertRaises(ValueError, msg=changes):
                check(good, **changes)
        with self.assertRaises(ValueError):
            check_size(good["test"], dict(splits={"t": dict(labelled=29281)}))

    def test_only_one_run_is_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            listed = Path(tmp)/"list.json"
            log = RunLog(listed, commit="c")
            with self.assertRaises(FileExistsError):
                RunLog(listed)
            log = RunLog(listed, "crashed", commit="d")
            log.add("scored", cells={})
            for reason in (None, "again"):
                with self.assertRaises((FileExistsError, ValueError)):
                    RunLog(listed, reason)
            rows = [json.loads(x) for x in log.path.read_text().splitlines()]
            self.assertEqual([(r["event"], r.get("repeat")) for r in rows],
                             [("start", None), ("start", "crashed"), ("scored", None)])
        with tempfile.TemporaryDirectory() as tmp:  # nothing to repeat
            with self.assertRaises(FileNotFoundError):
                RunLog(Path(tmp)/"list.json", "crashed")

    def test_ahead_of_all_needs_every_rival(self):
        listed = {"a": row("x", "P"), "b": row("y", "Q")}
        cells = {n: {"a": [10, 5, 0, 1], "b": [30, 15, 0, 2]} for n in RIVALS}
        cells[SYSTEM] = {"a": [10, 8, 0, 1], "b": [30, 21, 0, 2]}
        result = summarize(cells, listed)
        self.assertEqual((result["labels"], result["works"]), (40, 2))
        self.assertAlmostEqual(result["systems"][SYSTEM]["agreement"], 29/40)
        self.assertEqual(result["systems"][SYSTEM]["by_pianist"], {"P": 0.8, "Q": 0.7})
        self.assertAlmostEqual(result["systems"]["BEM-1"]["gain"], 9/40)
        self.assertEqual(result["systems"]["BEM-1"]["works_ahead"], 2)
        self.assertTrue(result["ahead_of_all"])

        tied = copy.deepcopy(cells)
        tied["ArGNN"]["a"][1] = 8  # equal on one work: the interval reaches zero
        self.assertFalse(summarize(tied, listed)["ahead_of_all"])
        missing = {k: v for k, v in cells.items() if k != "ArGNN"}
        with self.assertRaises(ValueError):
            summarize(missing, listed)
        listed["c"] = row("z", "P")
        with self.assertRaises(ValueError):
            summarize(cells, listed)
        empty = {n: dict(c, c=[0, 0, 0, 0]) for n, c in cells.items()}
        self.assertEqual(summarize(empty, listed), result)
        del listed["c"]
        cells["ArGNN"]["a"][0] = 9
        with self.assertRaises(ValueError):
            summarize(cells, listed)


if __name__ == "__main__":
    unittest.main()
