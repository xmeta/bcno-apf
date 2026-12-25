import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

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


@unittest.skipUnless(os.name == "posix" and shutil.which("cc"), "needs a POSIX shell and cc")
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
