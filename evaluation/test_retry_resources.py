import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import retry_resources


class Roster(unittest.TestCase):
    def test_every_score_gets_its_own_file(self):
        names = [retry_resources.file_name(n, p, g) for n, p, g, _ in retry_resources.ROSTER]
        self.assertEqual(len(names), 23)
        self.assertEqual(len(set(names)), 23)
        self.assertIn("schubert_Lindenbaum.piano.musicxml", names)
        self.assertIn("weber_concertino_clarinet.piano.nograce.musicxml", names)
        self.assertIn("beach_prayer_of_a_tired_child.musicxml", names)

    def test_cases_cover_every_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k in range(3):
                Path(tmp, f"r{k:03d}.musicxml").write_text("")
            Path(tmp, "notes.txt").write_text("")
            found = retry_resources.cases("scores", tmp, ["private.mid::--repair-midi"])
        self.assertEqual(len(found), 23 * 4 + 3 * 2 + 1)
        self.assertEqual(found[-1], ("private.mid", "--repair-midi", False))
        self.assertTrue(all(public for _, _, public in found[:-1]))


FAKE = """#!/bin/sh
echo {name} >> "{log}"
if [ "{name}" = after ]; then printf 'b' > "$2"; else printf 'a' > "$2"; fi
"""


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "needs Linux and cc")
class Measure(unittest.TestCase):
    def test_alternates_the_order_and_compares_the_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp, "runs.log")
            programs = []
            for name in ("before", "after"):
                path = Path(tmp, name)
                path.write_text(FAKE.format(name=name, log=log))
                path.chmod(0o755)
                programs.append(str(path))
            helper = retry_resources.build_helper(tmp)
            row = retry_resources.measure_case(helper, *programs, "in.musicxml", "", 3)
            runs = log.read_text().split()
        self.assertEqual(runs, ["before", "after", "after", "before", "before", "after"])
        self.assertFalse(row["same_output"])
        for name in ("before", "after"):
            self.assertEqual(row[name]["status"], 0)
            self.assertTrue(row[name]["consistent"])
            self.assertGreater(row[name]["rss_kib"], 0)

    def test_the_helper_reports_the_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = retry_resources.build_helper(tmp)
            outcome, seconds, rss = retry_resources.once(helper, "/bin/false", "-", "")
        self.assertEqual(outcome[0], 1)
        self.assertIsNone(outcome[1])
        self.assertGreaterEqual(seconds, 0)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("cc"), "needs Linux and cc")
class Stops(unittest.TestCase):
    def fake(self, tmp, body):
        path = Path(tmp, "fake")
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)
        return str(path)

    def test_a_run_past_the_timeout_ends_the_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = retry_resources.build_helper(tmp)
            slow = self.fake(tmp, "sleep 5")
            with self.assertRaises(retry_resources.Stop) as stop:
                retry_resources.once(helper, slow, "in.musicxml", "", timeout=0.5)
        self.assertIn("still running", str(stop.exception))

    def test_every_run_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            helper = retry_resources.build_helper(tmp)
            quick = self.fake(tmp, "true")
            row = retry_resources.measure_case(helper, quick, quick, "in.musicxml", "", 3)
        self.assertEqual(len(row["before"]["runs_ms"]), 3)
        self.assertEqual(len(row["after"]["runs_rss_kib"]), 3)

    def test_binaries_and_scores_are_checked_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            quick = self.fake(tmp, "true")
            missing = str(Path(tmp, "missing"))
            out = str(Path(tmp, "out.json"))
            data = str(Path(tmp, "x"))
            Path(data).write_text("")
            with self.assertRaises(retry_resources.Stop):
                retry_resources.measure(missing, quick, out, None, None, [data + "::"], 1)
            # A relative path is found from the current directory.
            cwd = os.getcwd()
            os.chdir(tmp)
            try:
                retry_resources.measure("fake", "./fake", out, None, None, [data + "::"], 1)
            finally:
                os.chdir(cwd)
            record = json.loads(Path(out).read_text())
            self.assertEqual(record["cases"][0]["input"], "x")
            self.assertEqual(record["before"], record["after"])
            # The scores must be the files that `corpus` writes.
            with self.assertRaises(retry_resources.Stop) as stop:
                retry_resources.measure(quick, quick, out, tmp, None, [], 1)
        self.assertIn("not the file", str(stop.exception))

    def test_inputs_and_timeout_are_checked_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            quick = self.fake(tmp, "true")
            out = str(Path(tmp, "out.json"))
            data = str(Path(tmp, "x"))
            Path(data).write_text("")
            for private, timeout, words in (([str(Path(tmp, "gone")) + "::"], 10, "no such input"),
                                            ([], 10, "no cases"),
                                            ([data + "::"], 0, "positive"),
                                            ([data + "::"], -1, "positive"),
                                            ([data + "::"], float("nan"), "positive"),
                                            ([data + "::"], float("inf"), "positive")):
                with self.assertRaises(retry_resources.Stop) as stop:
                    retry_resources.measure(quick, quick, out, None, None, private, 1, timeout)
                self.assertIn(words, str(stop.exception))
            empty = Path(tmp, "synthetic")
            empty.mkdir()
            with self.assertRaises(retry_resources.Stop):
                retry_resources.measure(quick, quick, out, None, str(empty), [], 1)
            self.assertFalse(Path(out).exists())

    def test_a_file_that_changes_during_the_measurement_is_caught(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "x")
            path.write_text("a")
            files = retry_resources.fingerprints([str(path)])
            retry_resources.check_unchanged(files)
            path.write_text("b")
            with self.assertRaises(retry_resources.Stop):
                retry_resources.check_unchanged(files)

    @unittest.skipUnless(sys.platform == "linux", "checks the Linux path by pretending to be elsewhere")
    def test_runs_on_linux_only(self):
        with mock.patch.object(retry_resources.sys, "platform", "darwin"):
            with self.assertRaises(retry_resources.Stop):
                retry_resources.measure("a", "b", "out.json", None, None, [], 1)


class Summary(unittest.TestCase):
    def test_counts_each_group(self):
        def side(status, ms, rss):
            return dict(status=status, ms=ms, rss_kib=rss, consistent=True)

        record = dict(repeat=5, cases=[
            dict(before=side(0, 10, 100), after=side(0, 11, 100), same_output=True),
            dict(before=side(1, 2, 50), after=side(0, 40, 120), same_output=False),
            dict(before=side(1, 2, 50), after=side(1, 3, 60), same_output=True),
        ])
        text = retry_resources.summary(json.loads(json.dumps(record)))
        self.assertIn("solved before: 1, same output after: 1", text)
        self.assertIn("newly solved: 1", text)
        self.assertIn("failing both: 1", text)


if __name__ == "__main__":
    unittest.main()
