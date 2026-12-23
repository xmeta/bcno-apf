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


def same_score(expected, actual):
    """Compare the generated score's element structure, ignoring formatting."""
    pending = [(expected, actual)]
    while pending:
        first, second = pending.pop()
        if (first.tag != second.tag or first.attrib != second.attrib
                or (first.text or "").strip() != (second.text or "").strip()
                or (first.tail or "").strip() != (second.tail or "").strip()
                or len(first) != len(second)):
            return False
        pending.extend(zip(first, second))
    return True


def validated_fingers(expected, stream, *, allow_relaxation=False):
    """Verify a generated score; relaxed callers must check their report separately."""
    try:
        parser = ET.iterparse(stream, events=("comment",))
        for _, node in parser:
            if (not allow_relaxation
                    and (node.text or "").lstrip().startswith("bcno-apf-relaxation")):
                raise ValueError("unexpected relaxation in fixed-hand prediction")
        actual = parser.root
    except ET.ParseError as exc:
        raise ValueError(f"invalid prediction XML: {exc}") from exc
    original = ET.fromstring(expected)
    notes = actual.findall(".//note")
    if len(notes) != len(original.findall(".//note")):
        raise ValueError("unexpected note count")
    fingers = []
    for i, note in enumerate(notes):
        annotations = note.findall("notations")
        technical = annotations[0].findall("technical") if len(annotations) == 1 else []
        marks = technical[0].findall("fingering") if len(technical) == 1 else []
        if (note.get("id") != f"n{i}" or len(marks) != 1
                or (marks[0].text or "").strip() not in {"1", "2", "3", "4", "5"}
                or len(annotations[0]) != 1 or len(technical[0]) != 1 or len(marks[0])
                or (annotations[0].text or "").strip() or (technical[0].text or "").strip()
                or any(n.attrib or (n.tail or "").strip()
                       for n in (annotations[0], technical[0], marks[0]))):
            raise ValueError(f"invalid output at note {i}")
        fingers.append(marks[0].text.strip())
        note.remove(annotations[0])
    if not same_score(original, actual):
        raise ValueError("prediction XML changed generated score structure")
    return fingers


def output_fingers(expected, output):
    """Accept only fingering annotations on a strict generated score."""
    with output.open("rb") as stream:
        return validated_fingers(expected, stream)


def predict(source, dest, binary, classic=False, weights=None, context_model=None):
    if sum((classic, weights is not None, context_model is not None)) > 1:
        raise ValueError("classic, weights and context model are mutually exclusive")
    keys, _ = read(source)
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/"input.xml", Path(tmp)/"output.xml"
        expected = score(keys)
        src.write_bytes(expected)
        cmd = [binary, src, out]
        # Keep hard-limit failures visible, as the recorded protocols expect.
        cmd.append("--classic" if classic else "--strict")
        if weights is not None:
            cmd.extend(["--weights", weights])
        if context_model is not None:
            cmd.extend(["--context-model", context_model])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        fingers = output_fingers(expected, out)
    rows = []
    for key, finger in zip(keys, fingers):
        ident, on, off, pitch, hand = key
        label = ("-" if hand == "1" else "") + finger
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
