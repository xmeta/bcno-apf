import json
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from candidate_diagnostics import evaluate


class CandidateDiagnostics(unittest.TestCase):
    def setUp(self):
        events = [dict(pitch=60, onset_tick=i, end_tick=i+1, track=0, channel=0,
                       velocity=90, onset_seconds=i) for i in range(5)]
        self.timeline = dict(ppqn=100, notes=events)
        self.result = dict(ppqn=100, selected_hand_candidate=1, hand_candidate_scores=[1, 2],
                           notes=[dict(e, hand="right", finger=1, candidate_fingers=[1, f],
                                       alternative_fingers=[3, f])
                                  for e, f in zip(events, [2] * 5)])
        self.refs = [dict(pitch=60, onset=i, hand=h, finger=f)
                     for i, (h, f) in enumerate(zip("RRRRL", "12231"))]

    def test_partition(self):
        a = evaluate(self.result, self.timeline, self.refs)
        self.assertEqual(a["candidate_hits"], [1, 2])
        for key in ("ranking_gap", "combination_gap", "missing_hand", "missing_finger",
                    "extra_covered", "selected"):
            self.assertEqual(a[key], 1)
        self.assertEqual(a["best_path"], 2)
        self.assertEqual(a["any_path"], 3)

    def test_no_reuse_or_misaligned_rows(self):
        refs = [self.refs[0], self.refs[0], dict(self.refs[1], onset=1.1)]
        a = evaluate(self.result, self.timeline, refs)
        self.assertEqual((a["labelled"], a["matched"]), (3, 1))
        self.result["notes"][0]["track"] = 1
        with self.assertRaises(ValueError):
            evaluate(self.result, self.timeline, refs)

    def test_indexed_greedy_matches_linear_at_ties_and_float_edges(self):
        import math
        from candidate_diagnostics import _indexed, _match

        rng = random.Random(212)
        times = [0., -0., .1, .2, 1., math.nextafter(1., 0.),
                 math.nextafter(1., 2.), 2**53, -1e308, 1e308]
        for _ in range(250):
            linear = {i: rng.choice(times) for i in range(rng.randrange(1, 35))}
            indexed = _indexed(linear.copy())
            self.assertIsInstance(indexed, list)
            for _ in range(40):
                onset = rng.choice(times)
                tolerance = rng.choice([0., .1, .5, 1., 1e305])
                distance, idx = min(((abs(t - onset), i) for i, t in linear.items()),
                                    default=(math.inf, None))
                if distance <= tolerance:
                    del linear[idx]
                else:
                    idx = None
                self.assertEqual(_match(indexed, onset, tolerance), idx)
                self.assertEqual(dict((i, t) for t, i in indexed), linear)

        # Nonfinite or unusual original timeline values are not normalized.
        for value in (math.nan, math.inf, -math.inf, 10**400, True, None, "bad"):
            group = {0: value, 1: 0.}
            self.assertIs(_indexed(group), group)
            try:
                distance, idx = min((abs(t - 0.), i) for i, t in group.items())
            except (TypeError, OverflowError) as exc:
                with self.assertRaises(type(exc)):
                    _match(group, 0., 0.)
            else:
                self.assertEqual(_match(group, 0., 0.), idx if distance <= 0 else None)

    def test_unlabelled_reference_consumes_earliest_duplicate(self):
        self.timeline["notes"][0]["onset_seconds"] = 1.
        self.timeline["notes"][1]["onset_seconds"] = 0.
        self.timeline["notes"][2]["onset_seconds"] = 1.
        self.result["notes"][2]["candidate_fingers"][1] = 3
        refs = [dict(pitch=60, onset=1., hand="", finger=""),
                dict(pitch=60, onset=1., hand="R", finger="3"),
                dict(pitch=60, onset=1., hand="R", finger="2")]
        a = evaluate(self.result, self.timeline, refs, tolerance_ms=0)
        self.assertEqual((a["labelled"], a["matched"], a["candidate_hits"]), (2, 1, [0, 1]))

    @unittest.skipUnless(os.getenv("BCNO_BIN"), "requires release binary")
    def test_recurrent_alternatives_are_diagnostic(self):
        from test_recurrent import random_model, write
        from test_midi_cli import EOT, smf
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sizes = (1, 2, 1)
            write(random_model(random.Random(7), *sizes), sizes, root/"model")
            track = b"".join(bytes([0, 144, p, 64, 96, 128, p, 0]) for p in (60, 64, 60))
            src = root/"in.mid"
            src.write_bytes(smf(0, track + EOT))
            def run(name, *opts):
                out = root/name
                subprocess.run([os.environ["BCNO_BIN"], src, out, "--auto-hands",
                                "--history-model", root/"model", "--hand-candidates", "8",
                                *opts], check=True, capture_output=True)
                return json.loads(out.read_bytes())
            plain = run("plain.json")
            detailed = run("details.json", "--candidate-details")
            for note in detailed["notes"]:
                fs = note.pop("candidate_fingers")
                alt = note.pop("alternative_fingers")
                self.assertEqual(len(fs), len(detailed["hand_candidate_scores"]))
                self.assertEqual(len(fs), len(alt))
                self.assertTrue(all(f*a > 0 and abs(a) <= 5 for f, a in zip(fs, alt)))
            self.assertEqual(plain, detailed)
