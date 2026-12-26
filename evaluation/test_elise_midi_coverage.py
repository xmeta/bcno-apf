"""Opaque event protocol fixtures only, no MIDI/score/corpus files."""
import ast
import io
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from elise_midi_coverage import count_events, count_files, FIELDS, main


def event(kind, time=0, channel=0, note=60, velocity=64):
    return SimpleNamespace(type=kind, time=time, channel=channel,
                           note=note, velocity=velocity)


def old_read(events):
    # Execute only the exact public historical function, without importing
    # numpy or reading a MIDI file; the input objects are opaque fixtures.
    source = Path(__file__).with_name("for_elise.py").read_text(encoding="utf8")
    reader = next(n for n in ast.parse(source).body
                  if isinstance(n, ast.FunctionDef) and n.name == "read_midi")
    namespace = {}
    exec(compile(ast.Module(body=[reader], type_ignores=[]), "<historical>", "exec"), namespace)
    with patch.dict(sys.modules, {"mido": SimpleNamespace(MidiFile=lambda _: events)}):
        return namespace["read_midi"]("unused")


class EventCoverage(unittest.TestCase):
    def conservation(self, r):
        self.assertEqual(r["starts"], r["pitch_completed"]
                         + r["pitch_same_channel_overwrites"]
                         + r["pitch_different_channel_overwrites"] + r["pitch_dangling_starts"])
        self.assertEqual(r["ends"], r["pitch_completed"] + r["pitch_unmatched_ends"])
        self.assertEqual(r["starts"], r["channel_completed"] + r["channel_overwrites"]
                         + r["channel_dangling_starts"])
        self.assertEqual(r["ends"], r["channel_completed"] + r["channel_unmatched_ends"])
        self.assertLessEqual(r["velocity_zero_ends"], r["ends"])
        self.assertLessEqual(r["pitch_channel_mismatch_ends"], r["pitch_completed"])

    def test_old_pitch_overwrite_and_ambiguous_channel_pair(self):
        repeated = [event("note_on"), event("note_on", .1), event("note_off", .1),
                    event("note_off", .1)]
        self.assertEqual(len(old_read(repeated)), 1)
        r = count_events(repeated)
        self.assertEqual((r["starts"], r["pitch_completed"], r["pitch_same_channel_overwrites"],
                          r["pitch_unmatched_ends"], r["channel_overwrites"]), (2, 1, 1, 1, 1))
        self.conservation(r)
        cross = [event("note_on"), event("note_on", .1, 1), event("note_off", .05),
                 event("note_off", .05, 1)]
        old = old_read(cross)
        self.assertEqual(len(old), 1)
        self.assertAlmostEqual(old[0][0], .1)
        self.assertAlmostEqual(old[0][1], .15)
        r = count_events(cross)
        self.assertEqual((r["starts"], r["pitch_completed"], r["pitch_different_channel_overwrites"],
                          r["pitch_channel_mismatch_ends"], r["pitch_unmatched_ends"],
                          r["channel_completed"], r["cross_channel_overlap_starts"]), (2, 1, 1, 1, 1, 2, 1))
        self.conservation(r)

    def test_zero_duration_velocity_zero_dangling_and_unmatched(self):
        events = [event("note_off", note=1), event("note_on", .2), event("note_on", velocity=0),
                  event("note_on", .1, note=127)]
        self.assertEqual(len(old_read(events)), 1)
        r = count_events(events)
        self.assertEqual((r["starts"], r["ends"], r["velocity_zero_ends"], r["pitch_completed"],
                          r["pitch_zero_duration"], r["channel_zero_duration"],
                          r["pitch_unmatched_ends"], r["channel_unmatched_ends"],
                          r["pitch_dangling_starts"], r["channel_dangling_starts"],
                          r["out_of_piano_starts"], r["out_of_piano_ends"]),
                         (2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1))
        self.conservation(r)
        normal = [event("note_on", note=21), event("tempo", .2), event("note_off", note=21),
                  event("note_on", channel=1, note=108), event("note_on", .1, 1, 108, 0)]
        r = count_events(normal)
        self.assertEqual((r["starts"], r["pitch_completed"], r["channel_completed"],
                          r["velocity_zero_ends"], r["pitch_zero_duration"]), (2, 2, 2, 1, 0))
        self.assertEqual(len(old_read(normal)), 2)
        self.conservation(r)

    def test_random_conservation_and_actual_historical_row_count(self):
        rng = random.Random(72)
        for _ in range(100):
            rows = [event(rng.choice(("note_on", "note_off", "tempo")),
                          rng.choice((0, .02, .04)), rng.randrange(4),
                          rng.randrange(58, 64), rng.choice((0, 64)))
                    for _ in range(100)]
            r = count_events(rows)
            self.conservation(r)
            self.assertEqual(r["pitch_completed"], len(old_read(rows)))

    def test_invalid_event_values(self):
        for row in [event("note_on", float("nan")), event("note_on", -1),
                    event("note_on", channel=16), event("note_on", note=128),
                    event("note_on", velocity=-1), event("note_on", note=True)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                count_events([row])

    def test_cli_aggregate_only(self):
        a = [event("note_on"), event("note_off", .1)]
        b = [event("note_on"), event("note_on", .1), event("note_off", .1)]
        with patch.dict(sys.modules, {"mido": SimpleNamespace(MidiFile=lambda p: {"first": a, "second": b}[p])}):
            with patch.object(sys, "argv", ["coverage", "first", "second"]), patch("sys.stdout", new_callable=io.StringIO) as out:
                main()
            result = json.loads(out.getvalue())
            self.assertEqual(set(result), {"protocol", "files", "counts"})
            self.assertEqual(result["files"], 2)
            self.assertEqual(set(result["counts"]), set(FIELDS))
            self.assertEqual(result["counts"]["starts"], 3)
            self.assertEqual(result["counts"]["pitch_completed"], 2)
            self.assertNotIn("first", out.getvalue())
            self.assertNotIn("second", out.getvalue())
            self.conservation(result["counts"])
            with self.assertRaises(ValueError):
                count_files([])

    def test_failed_cli_does_not_echo_input_or_reader_details(self):
        def bad(path):
            print("PRIVATE-PATH diagnostic")
            print("PRIVATE-PATH warning timestamp=1.23", file=sys.stderr)
            if path == "opaque-good":
                return [event("note_on"), event("note_off", .1)]
            raise ValueError("PRIVATE-PATH timestamp=1.23 pitch=61")
        with patch.dict(sys.modules, {"mido": SimpleNamespace(MidiFile=bad)}):
            for argv, code, msg in [
                (["coverage", "opaque-good", "PRIVATE-PATH"], 1,
                 "MIDI coverage failed; no aggregate published.\n"),
                (["coverage", "--PRIVATE-PATH"], 2,
                 "invalid arguments; supply explicit paths (use --help)\n"),
            ]:
                with patch.object(sys, "argv", argv), patch("sys.stdout", new_callable=io.StringIO) as out, \
                     patch("sys.stderr", new_callable=io.StringIO) as err:
                    with self.assertRaises(SystemExit) as exit:
                        main()
                    self.assertEqual(exit.exception.code, code)
                    self.assertEqual(out.getvalue(), "")
                    self.assertEqual(err.getvalue(), msg)


if __name__ == "__main__":
    unittest.main()
