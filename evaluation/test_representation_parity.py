"""Synthetic BEM-1 representation baseline for the BEM-2 parity issue (#200).

This tests the native MIDI timeline and a fixed, manually constructed MusicXML
fixture. It neither implements a MIDI-to-XML converter nor asserts contextual
MIDI support, real-score accuracy, or general tempo-map equivalence.
Matching fingers on this fixture does not prove the solver used every tempo
change; the fixed endpoint times and XML tempo metadata are separate checks.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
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


def xml_events(text):
    """Read the limited fixture vocabulary, not arbitrary MusicXML."""
    measure = ET.fromstring(text).find("./part/measure")
    cursor, rows = 0, []
    tempos = []
    for node in measure:
        if node.tag == "direction":
            tempos.append((cursor + int(node.findtext("offset")),
                           float(node.find("sound").attrib["tempo"])))
        elif node.tag in ("forward", "backup", "note"):
            ticks = int(node.findtext("duration"))
            if node.tag == "note":
                pitch = (12 * (int(node.findtext("pitch/octave")) + 1)
                         + {"C": 0, "D": 2}[node.findtext("pitch/step")])
                hand = {"1": "right", "2": "left"}[node.findtext("staff")]
                marks = node.findall("./notations/technical/fingering")
                finger = None if not marks else int(marks[0].text)
                if len(marks) > 1:
                    raise ValueError("duplicate fingering")
                rows.append((pitch, cursor, cursor + ticks, hand, finger))
            cursor += ticks if node.tag != "backup" else -ticks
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


@unittest.skipUnless(BIN, "BCNO_BIN not set")
class RepresentationCLI(unittest.TestCase):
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

            for name, extra in (("bem1", ()), ("constant_bem2", ("--context-model", model))):
                with self.subTest(model=name):
                    out = root / (name + ".musicxml")
                    invoke(xml, out, "--split-midi", 60, "--strict", *extra)
                    div, tempos, rows = xml_events(out.read_text(encoding="utf-8"))
                    self.assertEqual((div, tempos), xml_events(SCORE)[:2])
                    self.assertEqual(rows, midi_marks)


if __name__ == "__main__":
    unittest.main()
