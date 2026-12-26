import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from final_test import (RIVALS, SYSTEM, RunLog, check_recordings, check_size, score,
                        summarize)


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
                                 ("tried", "y", row("fourth", "R")),  # not in the audit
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
            check_size(good, dict(splits={"t": dict(labelled=29281)}))

    def test_failed_windows_score_nothing(self):
        windows = [("a", [(None, 1), (None, 2)]), ("a", [(None, -3), (None, -4)])]

        def cell(first, second=([-3, -5], None)):
            return score([first, second], windows, ["s"])["s"]["a"]
        self.assertEqual(cell(([1, 2], None)), [4, 3, 0, 2])
        for bad in (([1, 2], "TimeoutExpired"), (None, None), ([1], None), ([1, 2, 3], None),
                    ([], None), ([1, 6], None), ([1, -2], None), ([1, True], None),
                    ([1, 2.0], None), ([1, None], None)):
            self.assertEqual(cell(bad), [4, 1, 1, 2], bad)
        self.assertEqual(cell(([1, 2], None), ([-3, 4], None)), [4, 2, 1, 2])
        with self.assertRaises(ValueError):
            score([([1, 2], None)], windows, ["s"])

    def test_only_one_run_is_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            listed = Path(tmp)/"list.json"
            with self.assertRaises(FileNotFoundError):  # nothing to repeat
                RunLog(listed, "crashed")
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with RunLog(listed, commit="c") as log:
                    raise RuntimeError("stop")
            with self.assertRaises(FileExistsError):
                RunLog(listed)
            for blank in ("", " "):
                with self.assertRaises(ValueError):
                    RunLog(listed, blank)
            RunLog(listed, "crashed").file.close()  # as if killed
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with RunLog(listed, "killed") as log:
                    log.add("scored", cells={})
                    raise RuntimeError("stop")  # a check failed after scoring
            for reason in (None, "again"):
                with self.assertRaises((FileExistsError, ValueError)):
                    RunLog(listed, reason)
            rows = [json.loads(x) for x in log.path.read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows],
                             ["start", "failed", "start", "abandoned", "start", "scored",
                              "failed"])
            self.assertEqual([r["repeat"] for r in rows if r["event"] == "start"],
                             [None, "crashed", "killed"])

    def test_runs_cannot_overlap(self):
        code = ("import sys; from pathlib import Path; from final_test import RunLog\n"
                "try: RunLog(Path(sys.argv[1]), 'again')\n"
                "except BlockingIOError: print('blocked')\n"
                "else: print('started')")

        def other():
            return subprocess.run([sys.executable, "-B", "-c", code, listed], check=True,
                                  cwd=Path(__file__).parent, capture_output=True,
                                  text=True).stdout.strip()
        with tempfile.TemporaryDirectory() as tmp:
            listed = Path(tmp)/"list.json"
            with RunLog(listed) as log:
                self.assertEqual(other(), "blocked")
                self.assertEqual(len(log.path.read_text().splitlines()), 1)
            with RunLog(listed, "again"):  # a repeat blocks another repeat
                self.assertEqual(other(), "blocked")
            self.assertEqual(other(), "started")

    def test_ahead_of_all_needs_every_rival(self):
        listed = {"a": row("x", "P"), "b": row("y", "Q")}
        cells = {n: {"a": [10, 5, 0, 1], "b": [30, 15, 0, 2]} for n in RIVALS}
        cells[SYSTEM] = {"a": [10, 8, 0, 1], "b": [30, 21, 0, 2]}
        result = summarize(cells, listed)
        self.assertEqual((result["labels"], result["works"], result["pianists"]), (40, 2, 2))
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
        self.assertEqual(summarize(empty, listed), dict(result, unscored_recordings=["c"]))
        del listed["c"]
        cells["ArGNN"]["a"][0] = 9
        with self.assertRaises(ValueError):
            summarize(cells, listed)


if __name__ == "__main__":
    unittest.main()
