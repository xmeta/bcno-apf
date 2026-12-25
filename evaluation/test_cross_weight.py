import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cross_weight

CSV = """onset,offset,pitch,hand,finger,finger_name,distance_mm
0.5,1.0,74,R,5,RLF,
0.5,1.5,55,L,5,LLF,
1.0,1.2,67,,,RTF,
1.0,1.2,67,,,RTF,
"""


class ReadEvents(unittest.TestCase):
    def test_fills_hand_from_name_and_drops_repeats(self):
        rows = cross_weight.read_events(CSV)
        self.assertEqual([(r["p"], r["hand"], r["finger"]) for r in rows],
                         [(74, "R", 5), (55, "L", 5), (67, "R", 1)])

    def test_refuses_a_name_that_disagrees(self):
        with self.assertRaises(ValueError):
            cross_weight.read_events(CSV.replace("74,R,5,RLF", "74,R,4,RLF"))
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
        for w in weights.values():
            self.assertEqual((w["staff"], w["notes"], w["inverted"]), (3, 3, 0))


if __name__ == "__main__":
    unittest.main()
