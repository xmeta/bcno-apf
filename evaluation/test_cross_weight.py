import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cross_weight

CSV = """onset,offset,pitch,hand,finger,finger_name,distance_mm
0.5,1.0,74,R,5,RLF,
0.5,1.5,55,L,,LLF,
1.0,1.2,67,,,RTF,
1.00,1.2,67,R,1,RTF,
1.5,1.7,69,,2,RIF,
"""


class ReadEvents(unittest.TestCase):
    def test_fills_hand_from_name_and_drops_repeats(self):
        rows = cross_weight.read_events(CSV)
        # Hand and finger are filled one by one; 1.0 and 1.00 are one onset.
        self.assertEqual([(r["p"], r["hand"], r["finger"]) for r in rows],
                         [(74, "R", 5), (55, "L", 5), (67, "R", 1), (69, "R", 2)])

    def test_refuses_a_name_that_disagrees(self):
        with self.assertRaises(ValueError):
            cross_weight.read_events(CSV.replace("74,R,5,RLF", "74,R,4,RLF"))
        with self.assertRaises(ValueError):
            cross_weight.read_events(CSV.replace("55,L,,LLF", "55,R,,LLF"))
        with self.assertRaises(ValueError):
            cross_weight.read_events(CSV.replace("69,,2,RIF", "69,,3,RIF"))
        with self.assertRaises(ValueError):
            cross_weight.read_events(CSV.replace("RTF", "RXF"))


class Align(unittest.TestCase):
    def test_ornament_stays_unmatched(self):
        notes = [(0.0, 72), (0.5, 71), (1.0, 72)]
        played = [dict(on=t, p=p) for t, p in [(0.1, 72), (0.3, 71), (0.35, 72), (0.6, 71), (1.1, 72)]]
        pairs = sorted(cross_weight.align(notes, played))
        # Pitch order alone pairs the first C5 with the one after the ornament (0.35 s);
        # the local tempo pairs it with the C5 played on time.
        self.assertEqual(pairs, [(0, 0), (1, 3), (2, 4)])

    def test_follows_a_tempo_drift(self):
        notes = [(t * 0.5, 60 + t % 2) for t in range(20)]
        played = [dict(on=t * 0.45 + 1, p=p) for t, (_, p) in enumerate(notes)]
        self.assertEqual(sorted(cross_weight.align(notes, played)), [(i, i) for i in range(20)])


class MatchTimed(unittest.TestCase):
    def test_repeated_notes_pair_one_to_one_in_order(self):
        played = [(0.030, 60), (0.010, 60), (1.0, 62)]
        rows = [dict(on=t, p=p) for t, p in [(0.015, 60), (0.040, 60), (1.5, 62)]]
        # Taking the first row in reach for each note in output order would give the
        # 0.015 s row to the 0.030 s note and leave the 0.010 s note unmatched.
        self.assertEqual(cross_weight.match_timed(played, rows), [(0, 1), (1, 0)])


class TempoSeconds(unittest.TestCase):
    def test_follows_the_tempo_map(self):
        output = dict(ppqn=480, default_bpm=120, override_bpm=None, tempo_changes=[[0, 120], [960, 60]])
        seconds = cross_weight.tempo_seconds(output)
        self.assertEqual([seconds(t) for t in (0, 480, 960, 1440)], [0.0, 0.5, 1.0, 2.0])

    def test_starts_at_the_default_and_obeys_bpm(self):
        output = dict(ppqn=480, default_bpm=120, override_bpm=None, tempo_changes=[[480, 60]])
        self.assertEqual(cross_weight.tempo_seconds(output)(960), 1.5)
        output["override_bpm"] = 240
        self.assertEqual(cross_weight.tempo_seconds(output)(960), 0.5)


class Transformations(unittest.TestCase):
    TWO = ('<score-partwise><part-list><score-part id="P1"><part-name>Voice</part-name></score-part>'
           '<score-part id="P2"><part-name>Piano</part-name></score-part></part-list>'
           '<part id="P1"><measure/></part><part id="P2"><measure><note><grace/></note><note/></measure></part>'
           '</score-partwise>')

    def test_keeps_one_part(self):
        kept = cross_weight.keep_part(self.TWO, "P2")
        self.assertNotIn("P1", kept)
        self.assertEqual(kept.count("<part "), 1)
        with self.assertRaises(ValueError):
            cross_weight.keep_part(self.TWO, "P3")

    def test_drops_only_grace_notes(self):
        self.assertEqual(cross_weight.drop_grace(self.TWO).count("<note"), 1)
        self.assertNotIn("grace", cross_weight.drop_grace(self.TWO))


class SameReference(unittest.TestCase):
    def test_needs_two_scored_weights(self):
        self.assertEqual(cross_weight.same_reference([]), dict(scored_weights=0, same_reference_set=None))
        one = frozenset({1})
        self.assertEqual(cross_weight.same_reference([one]), dict(scored_weights=1, same_reference_set=None))
        self.assertTrue(cross_weight.same_reference([one, one])["same_reference_set"])
        self.assertFalse(cross_weight.same_reference([one, frozenset()])["same_reference_set"])


FAKE = """#!/usr/bin/env python3
import json, sys, pathlib
name = pathlib.Path(sys.argv[0]).name
count = pathlib.Path(sys.argv[0] + ".count")
n = int(count.read_text()) if count.exists() else 0
count.write_text(str(n + 1))
with open(pathlib.Path(sys.argv[1]).with_name("runs.log"), "a") as log:
    log.write(name + "\\n")
if {fail}:
    sys.stderr.write("stopped\\n")
    sys.exit(1 + n % 2)
weight = 0 if "--cross-weight" in sys.argv else {default}
inverted = n if {drift} else 0
pathlib.Path(sys.argv[2]).write_text(json.dumps(dict(cross_weight=weight, divisions=1, inverted_key_pairs=inverted, notes=[])))
"""


@unittest.skipUnless(os.name == "posix", "the fake binaries are scripts with a shebang")
class Paired(unittest.TestCase):
    def binary(self, tmp, name, default=20, drift=False, fail=False):
        path = Path(tmp, name)
        path.write_text(FAKE.format(default=default, drift=drift, fail=fail))
        path.chmod(0o755)
        return str(path)

    def run_pair(self, **new):
        with tempfile.TemporaryDirectory() as tmp:
            score = Path(tmp, "s.musicxml")
            score.write_text(SCORE)
            row = cross_weight.paired(self.binary(tmp, "base", default=0), self.binary(tmp, "new", **new),
                                      [str(score)], 3)[0]
            return row, Path(tmp, "runs.log").read_text().split()

    def test_reports_whether_repeats_agree(self):
        steady, _ = self.run_pair()
        drifting, _ = self.run_pair(drift=True)
        self.assertTrue(steady["zero_identical"])
        self.assertTrue(steady["repeat_consistent"])
        self.assertFalse(drifting["repeat_consistent"])

    def test_exit_status_counts_even_with_the_same_error_text(self):
        failing, _ = self.run_pair(fail=True)
        self.assertEqual(failing["new"]["error"], "stopped")
        self.assertFalse(failing["zero_identical"])
        # The same text, but exit status 2 and then 1 again.
        self.assertFalse(failing["repeat_consistent"])

    def test_alternates_the_order(self):
        _, runs = self.run_pair()
        # Base, the new binary at weight 0, the new default; then AB, BA, AB.
        self.assertEqual(runs, ["base", "new", "new", "base", "new", "new", "base", "base", "new"])


class Synthetic(unittest.TestCase):
    def test_same_seed_same_score_and_staves_split_the_range(self):
        self.assertEqual(cross_weight.synthetic_score(7, 3), cross_weight.synthetic_score(7, 3))
        rows = cross_weight.scores.read(cross_weight.synthetic_score(7, 3).encode())
        self.assertEqual(len(rows), 5 + 4 + 3 + 1 + 5 + 1)
        self.assertTrue(all((p <= 62) == bool(left) for _, _, p, left, _ in rows))


SCORE = """<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><staves>2</staves></attributes><note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note><note><pitch><step>B</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><staff>1</staff></note><backup><duration>2</duration></backup><note><pitch><step>G</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><staff>2</staff></note></measure></part></score-partwise>"""


class Staff(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("BCNO_BIN"), "set BCNO_BIN to the release binary")
    def test_counts_staff_agreement_for_each_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            score = Path(tmp, "s.musicxml")
            score.write_text(SCORE)
            with mock.patch("builtins.print") as printed:
                cross_weight.main(["staff", os.environ["BCNO_BIN"], str(score)])
            rows = json.loads(printed.call_args.args[0])
        weights = rows[0]["weights"]
        self.assertEqual(sorted(int(w) for w in weights), list(cross_weight.WEIGHTS))
        self.assertEqual(rows[0]["reference"], 3)
        self.assertTrue(rows[0]["same_reference_set"])
        for w in weights.values():
            self.assertEqual((w["staff"], w["matched"], w["unmatched_output"], w["unmatched_reference"],
                              w["inverted"]), (3, 3, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
