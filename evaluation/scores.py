"""Notes and printed fingering of piano scores in MusicXML.

`read` gives the rows of for_elise.label_piece: (onset, offset, pitch, left, finger),
in seconds at a steady 120 quarter notes a minute, with finger 0 for no fingering.
The upper staff is taken as the right hand and the lower as the left. Repeats are not
played out. Anything this cannot read with certainty is refused.
"""
import io
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction

MAX_XML = 50 << 20  # bytes of one unpacked score
QUARTER = Fraction(1, 2)  # seconds
STEPS = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


class Unreadable(ValueError):
    pass


def unpack(data):
    """The score inside a compressed MusicXML file."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        container = parse(member(archive, "META-INF/container.xml"))
        root = container.find(".//{*}rootfile")
        if root is None:
            raise Unreadable("no score in the container")
        return member(archive, root.get("full-path"))


def member(archive, name):
    try:
        with archive.open(name) as f:
            data = f.read(MAX_XML + 1)
    except KeyError as error:
        raise Unreadable("missing file in the container") from error
    if len(data) > MAX_XML:
        raise Unreadable("score too large")
    return data


def parse(data):
    if b"<!ENTITY" in data or b"<\0!\0E\0N\0T\0I\0T\0Y" in data:
        raise Unreadable("entity declaration")
    try:
        return ET.fromstring(data)
    except ET.ParseError as error:
        raise Unreadable("not XML") from error


def number(element, tag, default=None):
    text = element.findtext(tag)
    if text is None:
        if default is None:
            raise Unreadable(f"missing {tag}")
        return default
    try:
        return Fraction(text.strip())
    except (ValueError, ZeroDivisionError) as error:
        raise Unreadable(f"invalid {tag}") from error


def pitch(note):
    """MIDI number of a note, or None for a rest or an unpitched one."""
    p = note.find("pitch")
    if p is None:
        return None
    step = STEPS.get((p.findtext("step") or "").strip())
    if step is None:
        raise Unreadable("invalid step")
    value = 12 * (number(p, "octave") + 1) + step + number(p, "alter", Fraction(0))
    if value.denominator != 1 or not 21 <= value <= 108:
        raise Unreadable("pitch is not on the piano")
    return int(value)


def finger(note):
    """The finger that strikes the note: 1 to 5, or 0 if none or not certain.

    A substitution names the finger that takes over, and an alternative a second
    choice; neither strikes. Two plain numbers on one note are not certain.
    """
    marks = [f for f in note.findall("notations/technical/fingering")
             if f.get("substitution") != "yes" and f.get("alternate") != "yes"]
    values = {(f.text or "").strip() for f in marks}
    if len(values) == 1 and (value := values.pop()) in ("1", "2", "3", "4", "5"):
        return int(value)
    return 0


def piano_part(root):
    """The only part of a score, if it has two staves."""
    if root.tag != "score-partwise":
        raise Unreadable("not a partwise score")
    parts = root.findall("part")
    if len(parts) != 1:
        raise Unreadable("not a single part")
    staves = {s.text.strip() for s in parts[0].findall("measure/attributes/staves") if s.text}
    if staves != {"2"}:
        raise Unreadable("not on two staves")
    if parts[0].find("measure/attributes/transpose") is not None:
        raise Unreadable("transposed part")
    return parts[0]


def read(data):
    """Rows of a MusicXML document (bytes), in time order."""
    rows, open_ties = [], {}
    start = Fraction(0)  # of the measure, in quarter notes
    divisions = None
    for measure in piano_part(parse(data)).findall("measure"):
        now = longest = chord = Fraction(0)
        for item in measure:
            if item.tag == "attributes":
                if item.find("divisions") is not None:
                    divisions = number(item, "divisions")
                    if divisions <= 0:
                        raise Unreadable("invalid divisions")
                continue
            if item.tag not in ("note", "backup", "forward"):
                continue
            if item.tag == "note" and (item.find("grace") is not None
                                       or item.find("cue") is not None):
                continue
            if divisions is None:
                raise Unreadable("missing divisions")
            length = number(item, "duration") / divisions
            if length < 0:
                raise Unreadable("negative duration")
            if item.tag != "note":
                now += length if item.tag == "forward" else -length
                if now < 0:
                    raise Unreadable("backup before the measure")
                longest = max(longest, now)
                continue
            if item.find("chord") is None:
                chord = now
                now += length
                longest = max(longest, now)
            p = pitch(item)
            if p is None or not length:
                continue
            staff = (item.findtext("staff") or "1").strip()
            if staff not in ("1", "2"):
                raise Unreadable("invalid staff")
            on, off = start + chord, start + chord + length
            ties = {t.get("type") for t in item.findall("tie")}
            key = p, (item.findtext("voice") or "1").strip()
            held = open_ties.pop(key, None) if "stop" in ties else None
            if held is not None and rows[held][1] == on:
                rows[held][1] = off  # the same press goes on
            else:
                held = len(rows)
                rows.append([on, off, p, int(staff == "2"), finger(item)])
            if "start" in ties:
                open_ties[key] = held
        start += longest
    return merge(rows)


def merge(rows):
    """One row per press: two voices of one hand can share a note."""
    presses = {}
    for on, off, p, left, f in sorted(rows):
        key = on, p
        if key not in presses:
            presses[key] = [on, off, p, left, f]
            continue
        other = presses[key]
        if other[3] != left:
            raise Unreadable("both hands on one key")
        other[1] = max(other[1], off)
        if f and other[4] and f != other[4]:
            other[4] = -1  # two different fingers: not certain
        elif f and not other[4]:
            other[4] = f
    return [(float(on * QUARTER), float(off * QUARTER), p, left, max(f, 0))
            for on, off, p, left, f in presses.values()]
