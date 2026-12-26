"""Synthetic fixed-hand MIDI/MusicXML parity tests for #200.

This tests the native MIDI timeline and a fixed, manually constructed MusicXML
fixture. It neither implements a MIDI-to-XML converter nor asserts real-score
accuracy or general tempo-map equivalence.
Matching fingers on this fixture does not prove the solver used every tempo
change; the fixed endpoint times and XML tempo metadata are separate checks.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import struct
import re
import zipfile
from tempfile import TemporaryDirectory
import unittest
from fractions import Fraction
from xml.etree import ElementTree as ET

BIN = os.environ.get("BCNO_BIN")
SMF = bytes.fromhex(
    "4d546864000000060001000201e04d54726b0000001a00ff510307a120"
    "7bff51030a2c2b8265ff51030668a000ff2f004d54726b0000001f"
    "0190304000914846817081480000914a46816f8030008171814a0000ff2f00"
)
SCORE = """<score-partwise version="4.0">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1">
<attributes><divisions>480</divisions><staves>2</staves></attributes>
<direction><direction-type><words>Tempo 1</words></direction-type><offset>0</offset><sound tempo="120"/></direction>
<direction><direction-type><words>Tempo 2</words></direction-type><offset>123</offset><sound tempo="89.9999550000225"/></direction>
<direction><direction-type><words>Tempo 3</words></direction-type><offset>480</offset><sound tempo="142.85714285714286"/></direction>
<forward><duration>1</duration></forward>
<note><pitch><step>C</step><octave>3</octave></pitch><duration>479</duration><voice>2</voice><staff>2</staff></note>
<backup><duration>479</duration></backup>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>240</duration><voice>1</voice><staff>1</staff></note>
<note><pitch><step>D</step><octave>5</octave></pitch><duration>480</duration><voice>1</voice><staff>1</staff></note>
</measure></part></score-partwise>"""
MODEL = (
    "BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150\n"
    "span displacement non_thumb_crossing thumb_pass short_black "
    "rapid_repetition three_note speed_excess same_finger_pitch\n"
    + "".join(f"{name} 2 2 16 3 5 12 6 2 10\n" for name in
              ("single_normal", "chord_normal", "single_short", "chord_short"))
)
EXPECTED = [(48, 1, 480, 1, 0, 64, "left"),
            (72, 1, 241, 1, 1, 70, "right"),
            (74, 241, 721, 1, 1, 70, "right")]
SECONDS = {1: Fraction(1, 960), 241: Fraction(70083353, 240000000),
           480: Fraction(99833373, 160000000),
           721: Fraction(133573373, 160000000)}


def fast_fixture():
    faster = SMF
    fast_xml = SCORE
    for us, fast, old_bpm, new_bpm in (
            (500000, 100000, "120", "600"),
            (666667, 150000, "89.9999550000225", "400"),
            (420000, 120000, "142.85714285714286", "500")):
        faster = faster.replace(b"\xff\x51\x03" + us.to_bytes(3, "big"),
                                b"\xff\x51\x03" + fast.to_bytes(3, "big"))
        fast_xml = fast_xml.replace(f'tempo="{old_bpm}"', f'tempo="{new_bpm}"')
    return faster, fast_xml


def poly_fixture():
    track = bytes.fromhex("00 90 3c 40 00 90 40 41 81 70 80 40 00 "
                          "00 90 3e 42 81 70 80 3c 00 00 80 3e 00 00 ff 2f 00")
    raw = (b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480)
           + b"MTrk" + struct.pack(">I", len(track)) + track)
    score = """<score-partwise><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>480</divisions></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>480</duration><staff>1</staff></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>240</duration><staff>1</staff></note>
<backup><duration>240</duration></backup>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>240</duration><staff>1</staff></note>
</measure></part></score-partwise>"""
    expected = [(60, 0, 480, 0, 0, 64, "right"),
                (64, 0, 240, 0, 0, 65, "right"),
                (62, 240, 480, 0, 0, 66, "right")]
    return raw, score, expected


def xml_events(text):
    """Read the limited fixture vocabulary, not arbitrary MusicXML."""
    measure = ET.fromstring(text).find("./part/measure")
    cursor, rows = 0, []
    previous = None
    tempos = []
    for node in measure:
        if node.tag == "direction":
            tempos.append((cursor + int(node.findtext("offset")),
                           float(node.find("sound").attrib["tempo"])))
        elif node.tag in ("forward", "backup", "note"):
            ticks = int(node.findtext("duration"))
            if node.tag == "note":
                chord = node.find("chord") is not None
                onset = previous if chord else cursor
                if onset is None:
                    raise ValueError("chord without a leading note")
                pitch = (12 * (int(node.findtext("pitch/octave")) + 1)
                         + {"C": 0, "D": 2, "E": 4}[node.findtext("pitch/step")])
                hand = {"1": "right", "2": "left"}[node.findtext("staff")]
                marks = node.findall("./notations/technical/fingering")
                finger = None if not marks else int(marks[0].text)
                if len(marks) > 1:
                    raise ValueError("duplicate fingering")
                rows.append((pitch, onset, onset + ticks, hand, finger))
                previous = onset
                if not chord:
                    cursor += ticks
            else:
                previous = None
                cursor += ticks if node.tag == "forward" else -ticks
    return int(measure.findtext("./attributes/divisions")), tempos, rows


class RepresentationFixture(unittest.TestCase):
    def test_oracle(self):
        self.assertEqual(hashlib.sha256(SMF).hexdigest(),
                         "7e2bd1558884629b46e657f82a683c264d5cdf1e04f063645f2146d9fc272596")
        div, tempos, rows = xml_events(SCORE)
        self.assertEqual(div, 480)
        self.assertEqual(tempos, [(tick, 60_000_000 / us) for tick, us in
                                  ((0, 500000), (123, 666667), (480, 420000))])
        self.assertEqual(rows, [(*r[:3], r[-1], None) for r in EXPECTED])
        faster, fast_xml = fast_fixture()
        self.assertEqual(hashlib.sha256(faster).hexdigest(),
                         "613a15f9f95c3ccaab5f1ecb505795d7dfb037ce1566dccc9416d069f0c06f5f")
        self.assertEqual(xml_events(fast_xml),
                         (480, [(0, 600.0), (123, 400.0), (480, 500.0)], rows))
        poly, poly_xml, poly_events = poly_fixture()
        self.assertEqual(hashlib.sha256(poly).hexdigest(),
                         "c81b3ef926e5896470e8fd6507adfbf882f2da24ecf99b16ef845d3a2b2f75b9")
        self.assertEqual(xml_events(poly_xml),
                         (480, [], [(*r[:3], r[-1], None) for r in poly_events]))


@unittest.skipUnless(BIN, "BCNO_BIN not set")
class RepresentationCLI(unittest.TestCase):
    def test_native_readonly_clock_and_attack_comparison(self):
        # Reuse only the preexisting artificial technical fixtures. All
        # negative variants below alter metadata or compare two existing
        # fixtures, never create/retime new musical note material.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            smf, xml = root / "fixture.mid", root / "fixture.musicxml"

            def check(raw, text, opts=("--split-midi", "60"), status="ALIGNED"):
                smf.write_bytes(raw)
                xml.write_text(text, encoding="utf-8")
                before = (smf.read_bytes(), xml.read_bytes())
                result = subprocess.run([BIN, "compare-timeline", str(smf), str(xml), *opts],
                                        capture_output=True, timeout=30)
                self.assertEqual((smf.read_bytes(), xml.read_bytes()), before)
                if status == "ALIGNED":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    row = json.loads(result.stdout)
                    self.assertEqual(set(row), {"version", "status", "ppqn", "tempo_entries",
                                                "physical_attacks", "left", "right"})
                    self.assertEqual((row["version"], row["status"], row["ppqn"],
                                      row["physical_attacks"]), (1, "ALIGNED", 480, 3))
                    self.assertEqual(row["left"] + row["right"], 3)
                    return row
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
                self.assertIn(status.encode(), result.stderr)
                return None

            row = check(SMF, SCORE)
            self.assertEqual((row["tempo_entries"], row["left"], row["right"]), (3, 1, 2))
            faster, fast_xml = fast_fixture()
            check(faster, fast_xml)
            poly, poly_xml, _ = poly_fixture()
            row = check(poly, poly_xml)
            self.assertEqual((row["tempo_entries"], row["left"], row["right"]), (1, 0, 3))
            self.assertEqual(check(poly, poly_xml, opts=("--left",))["left"], 3)

            check(SMF, SCORE.replace('tempo="89.9999550000225"', 'tempo="90"'),
                  status="MISMATCH: effective native clock")
            conflict = SCORE.replace("<forward>", '<direction><offset>0</offset>'
                                     '<sound tempo="121"/></direction><forward>', 1)
            check(SMF, conflict, status="INCOMPARABLE: conflicting MusicXML tempos")
            check(SMF, SCORE.replace("<divisions>480</divisions>", "<divisions>960</divisions>"),
                  status="INCOMPARABLE: different PPQN")
            pin = SCORE.replace("</note>", "<notations><technical><fingering>1</fingering>"
                                "</technical></notations></note>", 1)
            check(SMF, pin, status="INCOMPARABLE: MusicXML finger pins")
            tie = SCORE.replace("</note>", '<tie type="start"/></note>', 1)
            check(SMF, tie, status="INCOMPARABLE: MusicXML tie")
            pedal = SCORE.replace("<forward>", '<direction><direction-type><pedal type="start"/></direction-type></direction><forward>', 1)
            check(SMF, pedal, status="INCOMPARABLE: MusicXML pedal")
            tempo_free = re.sub(r"<direction>.*?</direction>", "", SCORE)
            check(poly, tempo_free, status="MISMATCH: fixed-hand physical attack tuples")

            # The existing --left XML rule rejects staff 2. A supplied split
            # assigns by pitch independently of either original staff.
            check(SMF, SCORE, opts=("--left",),
                  status="INCOMPARABLE: native MusicXML parser rejected input")
            swapped = SCORE.replace("<staff>1</staff>", "<staff>2</staff>", 1)
            check(SMF, swapped)

            # Prepend only a delta-zero metadata/control event to the existing
            # first (tempo) track; note-track bytes and delta times remain intact.
            def with_first_track_metadata(event):
                self.assertEqual(SMF[14:18], b"MTrk")
                length = struct.unpack(">I", SMF[18:22])[0]
                raw = SMF[:18] + struct.pack(">I", length + len(event)) + event + SMF[22:]
                self.assertEqual(raw[22+len(event):], SMF[22:])
                return raw
            check(with_first_track_metadata(b"\x00\xff\x51\x03\x09\x27\xc0"),
                  SCORE, status="INCOMPARABLE: conflicting MIDI tempos")
            check(with_first_track_metadata(b"\x00\xb0\x40\x7f"), SCORE,
                  status="INCOMPARABLE: MIDI pedal controller")

            # Reuse the existing Rust simultaneous_same_key_normalization
            # technical fixture verbatim; remove its finger metadata only.
            overlap_source = "<score-partwise><part><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><notations><technical><fingering>2</fingering></technical></notations></note><backup><duration>2</duration></backup><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>"
            overlap = overlap_source.replace(
                "<notations><technical><fingering>2</fingering></technical></notations>", "")
            check(SMF, overlap, status="INCOMPARABLE: overlapping copies of one physical key")
            cross_staff = overlap.replace("</attributes>", "<staves>2</staves></attributes>", 1)
            last = cross_staff.rfind("</note>")
            cross_staff = cross_staff[:last] + "<staff>2</staff>" + cross_staff[last:]
            check(SMF, cross_staff, status="INCOMPARABLE: overlapping copies of one physical key")

            # Archive the same preexisting synthetic SCORE bytes, unmodified.
            smf.write_bytes(SMF)
            mxl = root / "fixture.mxl"
            container = ('<?xml version="1.0"?><container><rootfiles>'
                         '<rootfile full-path="score.musicxml" media-type="application/vnd.recordare.musicxml+xml"/>'
                         '</rootfiles></container>')
            with zipfile.ZipFile(mxl, "w") as archive:
                archive.writestr("mimetype", "application/vnd.recordare.musicxml")
                archive.writestr("META-INF/container.xml", container)
                archive.writestr("score.musicxml", SCORE.encode("utf-8"))
            before = (smf.read_bytes(), mxl.read_bytes())
            result = subprocess.run([BIN, "compare-timeline", str(smf), str(mxl),
                                     "--split-midi", "60"], capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "ALIGNED")
            self.assertEqual((smf.read_bytes(), mxl.read_bytes()), before)

    def test_fixed_hand_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            smf, xml, model = (root / name for name in ("fixture.mid", "fixture.musicxml", "constant.model"))
            smf.write_bytes(SMF)
            xml.write_text(SCORE, encoding="utf-8")
            model.write_text(MODEL, encoding="utf-8")

            def invoke(*args):
                subprocess.run([BIN, *map(str, args)], check=True, capture_output=True, timeout=30)

            timeline = root / "timeline.json"
            invoke("midi-timeline", smf, timeline)
            data = json.loads(timeline.read_bytes())
            self.assertEqual((data["version"], data["ppqn"]), (1, 480))
            self.assertEqual(len(data["notes"]), len(EXPECTED))
            fields = ("pitch", "onset_tick", "end_tick", "track", "channel", "velocity")
            for row, expected in zip(data["notes"], EXPECTED):
                self.assertEqual(tuple(row[k] for k in fields), expected[:-1])
                self.assertAlmostEqual(row["onset_seconds"], float(SECONDS[expected[1]]), delta=1e-12)
                self.assertAlmostEqual(row["end_seconds"], float(SECONDS[expected[2]]), delta=1e-12)

            dst = root / "midi.json"
            invoke(smf, dst, "--split-midi", 60, "--strict")
            result = json.loads(dst.read_bytes())
            self.assertEqual(set(result), {"ppqn", "notes"})
            self.assertEqual(result["ppqn"], 480)
            self.assertEqual([tuple(row[k] for k in (*fields, "hand")) for row in result["notes"]], EXPECTED)
            midi_marks = [tuple(row[k] for k in ("pitch", "onset_tick", "end_tick", "hand", "finger"))
                          for row in result["notes"]]
            self.assertTrue(all(row[-1] in range(1, 6) for row in midi_marks))

            native_context = root / "constant-bem2.json"
            invoke(smf, native_context, "--split-midi", 60, "--strict", "--context-model", model)
            self.assertEqual(json.loads(native_context.read_bytes()), result)

            for name, extra in (("bem1", ()), ("constant_bem2", ("--context-model", model))):
                with self.subTest(model=name):
                    out = root / (name + ".musicxml")
                    invoke(xml, out, "--split-midi", 60, "--strict", *extra)
                    div, tempos, rows = xml_events(out.read_text(encoding="utf-8"))
                    self.assertEqual((div, tempos), xml_events(SCORE)[:2])
                    self.assertEqual(rows, midi_marks)

    def test_variable_context_and_tempo(self):
        # On C5 -> D5 with an ordinary interval, the zero-cost normal row
        # makes [1,1] the deterministic lexicographic winner. At a short IOI
        # the DEFAULT short row makes [1,2] cost zero and [1,1] positive.
        variable = MODEL.replace("single_normal 2 2 16 3 5 12 6 2 10",
                                 "single_normal 0 0 0 0 0 0 0 0 0")
        faster, fast_xml = fast_fixture()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "variable.model"
            model.write_text(variable, encoding="utf-8")
            for name, raw, score, expected, extra in (
                    ("normal", SMF, SCORE, [1, 1], []),
                    ("short", faster, fast_xml, [1, 2], []),
                    ("override", faster, fast_xml, [1, 1], ["--bpm", "120"])):
                with self.subTest(tempo=name):
                    smf, xml = root / (name + ".mid"), root / (name + ".musicxml")
                    smf.write_bytes(raw)
                    xml.write_text(score, encoding="utf-8")
                    timeline = root / (name + "-timeline.json")
                    subprocess.run([BIN, "midi-timeline", str(smf), str(timeline)],
                                   check=True, capture_output=True, timeout=30)
                    timeline_notes = json.loads(timeline.read_bytes())["notes"]
                    times = SECONDS if name == "normal" else {
                        1: Fraction(1, 4800), 241: Fraction(1, 16),
                        480: Fraction(439, 3200), 721: Fraction(3159, 16000)}
                    self.assertEqual(len(timeline_notes), len(EXPECTED))
                    for row, expected_note in zip(timeline_notes, EXPECTED):
                        self.assertAlmostEqual(row["onset_seconds"],
                                               float(times[expected_note[1]]), delta=1e-12)
                        self.assertAlmostEqual(row["end_seconds"],
                                               float(times[expected_note[2]]), delta=1e-12)
                    flags = ["--split-midi", "60", "--strict", "--context-model", str(model), *extra]
                    dst, out = root / (name + ".json"), root / (name + "-out.musicxml")
                    for src, target in ((smf, dst), (xml, out)):
                        subprocess.run([BIN, str(src), str(target), *flags],
                                       check=True, capture_output=True, timeout=30)
                    data = json.loads(dst.read_bytes())
                    self.assertEqual(set(data), {"ppqn", "notes"})
                    self.assertEqual(data["ppqn"], 480)
                    self.assertEqual([tuple(row[k] for k in
                                            ("pitch", "onset_tick", "end_tick", "track",
                                             "channel", "velocity", "hand"))
                                      for row in data["notes"]], EXPECTED)
                    marked = [tuple(row[k] for k in
                                    ("pitch", "onset_tick", "end_tick", "hand", "finger"))
                              for row in data["notes"]]
                    self.assertEqual([r[-1] for r in marked if r[3] == "right"], expected)
                    self.assertEqual(xml_events(out.read_text(encoding="utf-8")),
                                     (*xml_events(score)[:2], marked))

    def test_polyphonic_context_same_model(self):
        # Native sparse contextual route: C4 remains held during the second
        # attack. Same model, exact event identities, no relaxed limits.
        raw, score, expected = poly_fixture()
        variable = MODEL.replace("single_normal 2 2 16 3 5 12 6 2 10",
                                 "single_normal 0 0 0 0 0 0 0 0 0")
        zero_chord = variable.replace("chord_normal 2 2 16 3 5 12 6 2 10",
                                      "chord_normal 0 0 0 0 0 0 0 0 0")
        # C4/E4 span cost is zero for [1,3] (same wrist); [1,2] has
        # positive wrist strain. A zero chord row chooses the earlier [1,2].
        # The second attack uses the zero single_normal row at 250ms.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            smf, xml = root / "chord.mid", root / "chord.musicxml"
            smf.write_bytes(raw)
            xml.write_text(score, encoding="utf-8")
            for name, weights, fingers in (("weighted", variable, [1, 3, 2]),
                                            ("zero-chord", zero_chord, [1, 2, 2])):
                with self.subTest(model=name):
                    model = root / (name + ".model")
                    model.write_text(weights, encoding="utf-8")
                    dst, out = root / (name + ".json"), root / (name + ".musicxml")
                    flags = ["--split-midi", "60", "--strict", "--context-model", str(model)]
                    for src, target in ((smf, dst), (xml, out)):
                        subprocess.run([BIN, str(src), str(target), *flags],
                                       check=True, capture_output=True, timeout=30)
                    data = json.loads(dst.read_bytes())
                    self.assertEqual(set(data), {"ppqn", "notes"})
                    self.assertEqual(data["ppqn"], 480)
                    self.assertEqual([tuple(r[k] for k in ("pitch", "onset_tick", "end_tick",
                                                           "track", "channel", "velocity", "hand"))
                                      for r in data["notes"]], expected)
                    marked = [tuple(r[k] for k in
                                    ("pitch", "onset_tick", "end_tick", "hand", "finger"))
                              for r in data["notes"]]
                    self.assertEqual([r[-1] for r in marked], fingers)
                    self.assertEqual(xml_events(out.read_text(encoding="utf-8")),
                                     (480, [], marked))

    def test_context_midi_eligibility(self):
        def track(events, timing=480, fmt=0):
            return b"MThd" + struct.pack(">IHHH", 6, fmt, 1, timing) + (
                b"MTrk" + struct.pack(">I", len(events) + 4) + events + b"\0\xff\x2f\0")

        overlap = track(bytes.fromhex("00 90 3c 40 0a 91 3c 41 0a 80 3c 00 0a 81 3c 00"))
        duplicate = track(bytes.fromhex("00 90 3c 40 00 91 3c 41 0a 80 3c 00 00 81 3c 00"))
        adjacent = bytes.fromhex("00 90 3c 40 0a 80 3c 00 00 91 3c 41 0a 81 3c 00")
        duplicate_track = bytes.fromhex("00 90 3c 40 0a 80 3c 00 00 ff 2f 00")
        cross_track = (b"MThd" + struct.pack(">IHHH", 6, 1, 2, 480)
                       + (b"MTrk" + struct.pack(">I", len(duplicate_track)) + duplicate_track) * 2)
        conflict = track(bytes.fromhex("00 ff 51 03 07 a1 20 00 ff 51 03 06 68 a0") + adjacent)
        high = track(bytes.fromhex("00 ff 51 03 00 c3 50") + adjacent)
        cases = (
            (overlap, [], b"overlapping copies"),
            (duplicate, [], b"overlapping copies"),
            (cross_track, [], b"overlapping copies"),
            (conflict, [], b"conflicting MIDI tempos"),
            (high, [], b"tempo outside"),
            (high, ["--bpm", "120"], b"tempo outside"),
            (track(adjacent, fmt=2), [], b"MIDI type 2"),
            (track(adjacent, timing=0xe728), [], b"SMPTE"),
            (track(adjacent), ["--repair-midi"], b"does not support --repair-midi"),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            smf, model, dst = root / "input.mid", root / "constant.model", root / "output.json"
            model.write_text(MODEL, encoding="utf-8")
            command = [BIN, str(smf), str(dst), "--left", "--strict",
                       "--context-model", str(model)]
            for raw, extra, message in cases:
                with self.subTest(message=message, extra=extra):
                    smf.write_bytes(raw)
                    failed = subprocess.run(command + extra, capture_output=True, timeout=30)
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertIn(message, failed.stderr + failed.stdout)
                    self.assertFalse(dst.exists())
            smf.write_bytes(track(adjacent))
            joint = subprocess.run([BIN, str(smf), str(dst), "--auto-hands",
                                    "--context-model", str(model)],
                                   capture_output=True, timeout=30)
            self.assertNotEqual(joint.returncode, 0)
            self.assertIn(b"does not support --auto-hands", joint.stderr + joint.stdout)
            self.assertFalse(dst.exists())
            # Same physical key on another channel precisely at release is
            # permitted. Native BEM-2 keeps both identities and all-left mode.
            smf.write_bytes(track(adjacent))
            subprocess.run(command, check=True, capture_output=True, timeout=30)
            data = json.loads(dst.read_bytes())
            self.assertEqual(set(data), {"ppqn", "notes"})
            self.assertEqual([tuple(r[k] for k in ("pitch", "onset_tick", "end_tick",
                                                   "track", "channel", "velocity", "hand"))
                              for r in data["notes"]],
                             [(60, 0, 10, 0, 0, 64, "left"),
                              (60, 10, 20, 0, 1, 65, "left")])
            self.assertTrue(all(r["finger"] in range(1, 6) for r in data["notes"]))
            # Legacy BEM-1 remains able to run an ineligible BEM-2 tempo.
            dst.unlink()
            smf.write_bytes(high)
            subprocess.run(command[:-2], check=True, capture_output=True, timeout=30)
            dst.unlink()

            # The shared contextual relaxed solver reports the same broken
            # span and event identities as BEM-1 with constant weights.
            chord = bytes.fromhex("00 90 3c 40 00 90 4f 40 60 80 3c 00 00 80 4f 00")
            smf.write_bytes(track(chord))
            base = [BIN, str(smf), str(dst), "--split-midi", "60"]
            contextual = base + ["--context-model", str(model)]
            failed = subprocess.run(contextual + ["--strict"], capture_output=True, timeout=30)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(dst.exists())
            subprocess.run(base, check=True, capture_output=True, timeout=30)
            legacy = json.loads(dst.read_bytes())
            self.assertIn("relaxation", legacy)
            dst.unlink()
            report = root / "relaxation.json"
            subprocess.run(contextual + ["--relaxation-report", str(report)],
                           check=True, capture_output=True, timeout=30)
            self.assertEqual(json.loads(dst.read_bytes()), legacy)
            full = json.loads(report.read_bytes())
            self.assertEqual({k: full[k] for k in legacy["relaxation"]}, legacy["relaxation"])


if __name__ == "__main__":
    unittest.main()
