import json
import os
import pathlib
import struct
import subprocess
import tempfile
import unittest

BIN = os.environ.get("BCNO_BIN")
EOT = bytes.fromhex("00 ff 2f 00")
NOTES = bytes.fromhex("00 90 30 40 60 80 30 00 00 91 3c 50 60 91 3c 00")

def smf(fmt, *tracks):
    return b"MThd" + struct.pack(">IHHH", 6, fmt, len(tracks), 96) + b"".join(
        b"MTrk" + struct.pack(">I", len(t)) + t for t in tracks)

@unittest.skipUnless(BIN, "BCNO_BIN not set")
class MidiCLI(unittest.TestCase):
    def test_formats_and_no_overwrite(self):
        for fmt, tracks in [(0, [NOTES + EOT]), (1, [bytes.fromhex("00 ff 51 03 07 a1 20 60 ff 51 03 0f 42 40") + EOT, NOTES + EOT])]:
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                src = pathlib.Path(tmp) / "input.mid"
                dst = pathlib.Path(tmp) / "output.json"
                src.write_bytes(smf(fmt, *tracks))
                cmd = [BIN, str(src), str(dst), "--split-midi", "60"]
                subprocess.run(cmd, check=True, capture_output=True)
                raw = dst.read_bytes()
                data = json.loads(raw)
                self.assertEqual(set(data), {"ppqn", "notes"})
                self.assertEqual(data["ppqn"], 96)
                self.assertEqual(len(data["notes"]), 2)
                for row, expected in zip(data["notes"], [(48, 0, 96, fmt, 0, 64, "left"), (60, 96, 192, fmt, 1, 80, "right")]):
                    self.assertEqual(set(row), {"pitch", "onset_tick", "end_tick", "track", "channel", "velocity", "hand", "finger"})
                    self.assertEqual(tuple(row[k] for k in ("pitch", "onset_tick", "end_tick", "track", "channel", "velocity", "hand")), expected)
                    self.assertIn(row["finger"], range(1, 6))
                self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
                self.assertEqual(dst.read_bytes(), raw)

    def test_auto_hands_releases_a_blocking_key(self):
        # Three widely separated keys cannot all be held. The last two fit two hands.
        track = bytes.fromhex("00 90 30 40 30 90 48 41 00 90 60 42 "
                              "30 80 30 00 00 80 48 00 00 80 60 00")
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "input.midi"
            dst = pathlib.Path(tmp) / "output.json"
            src.write_bytes(smf(1, EOT, track + EOT))
            cmd = [BIN, src, dst, "--auto-hands", "--repair-midi", "--cross-weight", "20"]
            for extra in (["--split-midi", "60"], ["--left"],
                          ["--release-on-block", "--adaptive-beam"]):
                self.assertNotEqual(subprocess.run(cmd + extra, capture_output=True).returncode, 0)
                self.assertFalse(dst.exists())
            # Every search stops, so the last one lets go of the blocking key (#333).
            for extra in ([], ["--adaptive-beam"]):
                subprocess.run(cmd + extra, check=True, capture_output=True)
                data = json.loads(dst.read_bytes())
                self.assertEqual(data["blocked_releases"], [
                    {"pitch": 48, "onset_tick": 0, "previous_end_tick": 96, "release_tick": 48}])
                self.assertNotIn("early_releases", data)
                self.assertEqual((data["notes"][0]["end_tick"], data["notes"][0]["physical_end_tick"]), (96, 48))
                dst.unlink()
            # --release-on-block keeps its own single retry instead.
            subprocess.run(cmd + ["--release-on-block"], check=True, capture_output=True)
            data = json.loads(dst.read_bytes())
            self.assertEqual(data["early_releases"], [
                {"pitch": 48, "onset_tick": 0, "previous_end_tick": 96, "release_tick": 48}])
            self.assertEqual(data["ppqn"], 96)
            self.assertIn("midi_repairs", data)
            self.assertEqual(data["attempted_beams"], [16, 16])
            self.assertNotIn("blocked_releases", data)
            first, low, high = data["notes"]
            self.assertEqual((first["end_tick"], first["physical_end_tick"]), (96, 48))
            self.assertEqual((low["hand"], high["hand"]), ("left", "right"))
            self.assertEqual((high["track"], high["channel"], high["velocity"]), (1, 0, 66))
            self.assertNotEqual(subprocess.run(cmd + ["--release-on-block"], capture_output=True).returncode, 0)

    def test_relaxed_output_records_broken_limits(self):
        # C4 and G5 together: 19 semitones, 4 beyond the practical maximum.
        chord = bytes.fromhex("00 90 3c 40 00 90 4f 40 60 80 3c 00 00 80 4f 00")
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "input.mid"
            dst = pathlib.Path(tmp) / "output.json"
            report = pathlib.Path(tmp) / "report.json"
            src.write_bytes(smf(0, chord + EOT))
            cmd = [BIN, str(src), str(dst), "--split-midi", "60"]
            self.assertNotEqual(subprocess.run(cmd + ["--strict"], capture_output=True).returncode, 0)
            subprocess.run(cmd + ["--relaxation-report", str(report)], check=True, capture_output=True)
            record = json.loads(dst.read_bytes())["relaxation"]
            self.assertEqual(record, {"ticks_per_quarter": 96, "released": [], "stretched": [
                {"hand": "right", "onset_tick": 0, "pitches": [60, 79], "fingers": [1, 5],
                 "excess_semitones": 4}]})
            full = json.loads(report.read_bytes())
            self.assertEqual({k: full[k] for k in record}, record)
            # Independent FNV-1a over existing bytes; no change to the fixture.
            def fingerprint(data):
                h = 0xcbf29ce484222325
                for byte in data:
                    h = ((h ^ byte) * 0x100000001b3) & 0xffffffffffffffff
                return f"fnv1a64:{h:016x}"
            self.assertEqual(full["schema"], "relaxation-report-v1")
            self.assertEqual(full["input"], fingerprint(src.read_bytes()))
            self.assertEqual(full["output"], fingerprint(dst.read_bytes()))
            # An existing report must still cause the newly created output
            # to be rolled back, without replacing the original report.
            existing_report = report.read_bytes()
            second = pathlib.Path(tmp) / "second.json"
            failed = subprocess.run([BIN, str(src), str(second), "--split-midi", "60",
                                     "--relaxation-report", str(report)], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(second.exists())
            self.assertEqual(report.read_bytes(), existing_report)

    def test_malformed_after_complete_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "bad.mid"
            dst = pathlib.Path(tmp) / "output.json"
            src.write_bytes(smf(0, NOTES + bytes.fromhex("00 ff 51 03 07")))
            result = subprocess.run([BIN, str(src), str(dst), "--split-midi", "60"], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(dst.exists())

    def test_timeline_tempo_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "input.mid"
            dst = pathlib.Path(tmp) / "output.json"
            tempo = bytes.fromhex("00 ff 51 03 07 a1 20 60 ff 51 03 0f 42 40")
            src.write_bytes(smf(1, tempo + EOT, NOTES + EOT))
            cmd = [BIN, "midi-timeline", str(src), str(dst)]
            subprocess.run(cmd, check=True, capture_output=True)
            raw = dst.read_bytes()
            self.assertEqual(json.loads(raw), {"version": 1, "ppqn": 96, "notes": [
                {"pitch": 48, "onset_tick": 0, "end_tick": 96, "onset_seconds": 0,
                 "end_seconds": 0.5, "track": 1, "channel": 0, "velocity": 64},
                {"pitch": 60, "onset_tick": 96, "end_tick": 192, "onset_seconds": 0.5,
                 "end_seconds": 1.5, "track": 1, "channel": 1, "velocity": 80},
            ]})
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(dst.read_bytes(), raw)
            dst.unlink()
            src.write_bytes(b"invalid")
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse(dst.exists())


def track_of(notes):
    """One MIDI track from (pitch, on, off) ticks."""
    events = sorted([(on, 1, 0x90, p, 64) for p, on, off in notes] +
                    [(off, 0, 0x80, p, 0) for p, on, off in notes])
    out, last = b"", 0
    for at, _, status, p, v in events:
        delta = at - last
        varlen = [delta & 0x7F]
        delta >>= 7
        while delta:
            varlen.insert(0, (delta & 0x7F) | 0x80)
            delta >>= 7
        out += bytes(varlen) + bytes([status, p, v])
        last = at
    return out + EOT


@unittest.skipUnless(BIN, "BCNO_BIN not set")
class LongAndRolledMidi(unittest.TestCase):
    """Rolled chords and pieces solved in parts play in real time (#362)."""

    def run_cli(self, notes, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "input.mid"
            dst = pathlib.Path(tmp) / "output.json"
            src.write_bytes(smf(0, track_of(notes)))
            done = subprocess.run([BIN, src, dst, "--auto-hands", *extra], capture_output=True, text=True)
            return done, (json.loads(dst.read_bytes()) if dst.exists() else None)

    def assert_playable(self, data, count):
        self.assertEqual(len(data["notes"]), count)
        fingers = {}
        for n in data["notes"]:
            on = n.get("physical_onset_tick", n["onset_tick"])
            self.assertLessEqual(n["onset_tick"], on)
            self.assertLess(on, n["physical_end_tick"])
            fingers.setdefault((n["hand"], n["finger"]), []).append((on, n["physical_end_tick"]))
        # No finger holds two keys at once.
        for spans in fingers.values():
            spans.sort()
            for (_, end), (on, _) in zip(spans, spans[1:]):
                self.assertLessEqual(end, on)

    def test_a_chord_no_split_can_play_is_rolled_in_real_time(self):
        # Ten bars of C major, then F2 C3 A3 F5 at once, which no split reaches.
        notes = [(60 + [0, 2, 4, 5][i % 4], i * 96, i * 96 + 96) for i in range(40)]
        notes += [(p, 3840, 4032) for p in (41, 48, 57, 77)] + [(60, 4032, 4128)]
        for extra in ([], ["--adaptive-beam"]):
            done, data = self.run_cli(notes, extra)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assert_playable(data, len(notes))
            self.assertEqual([r["pitches"] for r in data["rolled_chords"]], [[41, 48, 57, 77]])
            rolled = sorted(n["physical_onset_tick"] for n in data["notes"] if "physical_onset_tick" in n)
            self.assertEqual(rolled, [3844, 3848, 3852])
        done, data = self.run_cli(notes, ["--strict"])
        self.assertNotEqual(done.returncode, 0)
        self.assertIsNone(data)
        self.assertIn("両手: tick 3840（", done.stderr)

    def test_a_long_piece_is_solved_in_parts_in_real_time(self):
        notes = [(60 + [0, 2, 4, 5, 7, 5, 4, 2][i % 8], i * 48, i * 48 + (72 if i % 4 == 3 else 48))
                 for i in range(4200)]
        done, data = self.run_cli(notes)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assert_playable(data, len(notes))
        self.assertEqual(len(data["segments"]), 2)
        self.assertTrue(all(s["attacks"] <= 4096 for s in data["segments"]))
        self.assertEqual((data["divisions"], data["default_bpm"]), (96, 120))
        self.assertIn("区間に分けて解きました", done.stderr)
        done, data = self.run_cli(notes, ["--strict"])
        self.assertNotEqual(done.returncode, 0)
