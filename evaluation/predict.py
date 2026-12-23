"""Generate fixed-hand PIG predictions through the BCNO-APF MusicXML CLI."""
import argparse
from decimal import Decimal
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from pig import read


def score(keys):
    # At the CLI default 120 BPM, 500000 divisions per quarter = 1 us/tick.
    root = ET.Element("score-partwise", version="4.0")
    part_list = ET.SubElement(root, "part-list")
    part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(part, "part-name").text = "Piano"
    measure = ET.SubElement(ET.SubElement(root, "part", id="P1"), "measure", number="1")
    attrs = ET.SubElement(measure, "attributes")
    ET.SubElement(attrs, "divisions").text = "500000"
    ET.SubElement(attrs, "staves").text = "2"
    origin = Decimal(str(min(k[1] for k in keys)))

    def tick(t):
        value = (Decimal(str(t)) - origin) * 1000000
        if not 0 <= value <= 2147483647 or value != int(value):
            raise ValueError("time outside exact microsecond range")
        return int(value)

    cursor = 0
    for i, (_, start, end, pitch, hand) in enumerate(keys):
        on, off = tick(start), tick(end)
        if on != cursor:
            move = ET.SubElement(measure, "backup" if on < cursor else "forward")
            ET.SubElement(move, "duration").text = str(abs(on - cursor))
        note = ET.SubElement(measure, "note", id=f"n{i}")
        p = ET.SubElement(note, "pitch")
        ET.SubElement(p, "step").text = pitch[0]
        ET.SubElement(p, "alter").text = str(pitch.count("#") - pitch.count("b"))
        ET.SubElement(p, "octave").text = pitch[-1]
        ET.SubElement(note, "duration").text = str(off - on)
        ET.SubElement(note, "staff").text = str(int(hand) + 1)
        cursor = off
    return ET.tostring(root, encoding="utf-8")


def predict(source, dest, binary, classic=False, weights=None, context_model=None):
    if sum((classic, weights is not None, context_model is not None)) > 1:
        raise ValueError("classic, weights and context model are mutually exclusive")
    keys, _ = read(source)
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/"input.xml", Path(tmp)/"output.xml"
        src.write_bytes(score(keys))
        cmd = [binary, src, out]
        # Keep hard-limit failures visible, as the recorded protocols expect.
        cmd.append("--classic" if classic else "--strict")
        if weights is not None:
            cmd.extend(["--weights", weights])
        if context_model is not None:
            cmd.extend(["--context-model", context_model])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        try:
            notes = ET.parse(out).findall(".//note")
        except ET.ParseError as exc:
            raise ValueError(f"invalid prediction XML: {exc}") from exc
    if len(notes) != len(keys):
        raise ValueError("unexpected note count")
    rows = []
    for i, (key, note) in enumerate(zip(keys, notes)):
        ident, on, off, pitch, hand = key
        marks = note.findall("notations/technical/fingering")
        if (note.get("id") != f"n{i}" or len(marks) != 1
                or marks[0].text not in {"1", "2", "3", "4", "5"}):
            raise ValueError(f"invalid output at note {i}")
        label = ("-" if hand == "1" else "") + marks[0].text
        rows.append(f"{ident}\t{on}\t{off}\t{pitch}\t80\t64\t{hand}\t{label}\n")
    with dest.open("x", encoding="utf8") as stream:
        stream.writelines(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--binary", default="bcno-apf")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--classic", action="store_true")
    model.add_argument("--weights", type=Path)
    model.add_argument("--context-model", type=Path)
    args = parser.parse_args()
    predict(args.source, args.dest, args.binary, args.classic, args.weights, args.context_model)
