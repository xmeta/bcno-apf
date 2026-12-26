"""Notes and printed fingering of piano scores in MusicXML.

`read` gives the rows of for_elise.label_piece: (onset, offset, pitch, left, finger),
in seconds at a steady 120 quarter notes a minute, with finger 0 for no fingering.
The upper staff is taken as the right hand and the lower as the left. That is a
convention: notation can cross the staves, so `left` is the staff, not an observed hand.
Repeats are not played out. Anything this cannot read with certainty is refused.
"""
import io
import xml.etree.ElementTree as ET
import zipfile
# Compression modules are optional in Python builds, just as in zipfile.
try:
    import zlib
except ImportError:
    zlib = None
try:
    import bz2
except ImportError:
    bz2 = None
try:
    import lzma
except ImportError:
    lzma = None

_CODECS = {zipfile.ZIP_DEFLATED: zlib, zipfile.ZIP_BZIP2: bz2,
           zipfile.ZIP_LZMA: lzma}
_DECODE_ERRORS = tuple(m.error if m is zlib else m.LZMAError
                       for m in (zlib, lzma) if m is not None)
from fractions import Fraction

MAX_XML = 50 << 20  # bytes of one unpacked score
QUARTER = Fraction(1, 2)  # seconds
STEPS = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


class Unreadable(ValueError):
    pass


def unpack(data):
    """The score inside a compressed MusicXML file."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            container = parse(member(archive, "META-INF/container.xml"))
            root = container.find(".//{*}rootfile")
            if root is None:
                raise Unreadable("no score in the container")
            return member(archive, root.get("full-path"))
    except zipfile.BadZipFile as error:
        raise Unreadable("invalid MXL archive") from error


def member(archive, name):
    try:
        info = archive.getinfo(name)
    except KeyError as error:
        raise Unreadable("missing file in the container") from error
    if info.flag_bits & 1:
        raise Unreadable("encrypted MXL entry")
    if info.compress_type in _CODECS and _CODECS[info.compress_type] is None:
        raise Unreadable("unsupported MXL archive feature")
    try:
        with archive.open(info) as f:
            data = f.read(MAX_XML + 1)
    except NotImplementedError as error:
        raise Unreadable("unsupported MXL archive feature") from error
    except _DECODE_ERRORS as error:
        raise Unreadable("invalid MXL archive") from error
    except OSError as error:
        # In-memory ZIP BZIP2 decompression reports malformed compressed
        # streams as OSError. Do not classify arbitrary other I/O failures.
        if info.compress_type != zipfile.ZIP_BZIP2:
            raise
        raise Unreadable("invalid MXL archive") from error
    if len(data) > MAX_XML:
        raise Unreadable("score too large")
    return data


def parse(data):
    """The root element of UTF-8 or UTF-16 XML that declares no entities."""
    if len(data) > MAX_XML:
        raise Unreadable("score too large")
    wide = data[:2] in (b"\xff\xfe", b"\xfe\xff")
    try:
        text = data.decode("utf-16" if wide else "utf-8-sig")
        if "<!ENTITY" in text or "\0" in text:
            raise Unreadable("entity declaration or null character")
        return ET.fromstring(text)
    except (UnicodeDecodeError, ET.ParseError) as error:
        raise Unreadable("not UTF-8 or UTF-16 XML") from error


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
    rows = []
    open_ties = {}  # (pitch, staff): (voice, row)
    start = Fraction(0)  # of the measure, in quarter notes
    divisions = None
    for measure in piano_part(parse(data)).findall("measure"):
        now = longest = Fraction(0)
        chord = None  # onset of the note that a chord member would join
        for item in measure:
            if item.tag == "attributes" and item.find("divisions") is not None:
                divisions = number(item, "divisions")
                if divisions <= 0:
                    raise Unreadable("invalid divisions")
            if item.tag not in ("note", "backup", "forward"):
                continue
            if item.find("grace") is not None:
                chord = None
                continue
            if divisions is None:
                raise Unreadable("missing divisions")
            length = number(item, "duration") / divisions
            if length < 0:
                raise Unreadable("negative duration")
            if item.tag != "note":
                chord = None
                now += length if item.tag == "forward" else -length
                if now < 0:
                    raise Unreadable("backup before the measure")
                longest = max(longest, now)
                continue
            p = pitch(item)
            if item.find("chord") is None:
                onset = now
                now += length
                chord = None if p is None else onset
            elif chord is None or p is None:
                raise Unreadable("chord member without a chord")
            else:
                onset = chord
            longest = max(longest, onset + length)
            if p is None or not length or item.find("cue") is not None:
                continue
            staff = (item.findtext("staff") or "1").strip()
            if staff not in ("1", "2"):
                raise Unreadable("invalid staff")
            on, off = start + onset, start + onset + length
            ties = {t.get("type") for t in item.findall("tie")}
            key = p, staff
            voice = (item.findtext("voice") or "1").strip()
            if "stop" in ties:
                begun, held = open_ties.pop(key, (None, None))
                if begun != voice or rows[held][1] != on:
                    raise Unreadable("tie without its first note")
                rows[held][1] = off  # the same press goes on
            else:
                held = len(rows)
                rows.append([on, off, p, int(staff == "2"), finger(item)])
            if "start" in ties:
                if key in open_ties:
                    raise Unreadable("two ties on one key")
                open_ties[key] = voice, held
        start += longest
    if open_ties:
        raise Unreadable("tie without its last note")
    return merge(rows)


def merge(rows):
    """One row per press: two voices of one hand can share a note.

    A key struck again while another voice still holds it is refused.
    """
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
    held = {}  # pitch: when it is released
    for on, off, p, _, _ in presses.values():
        if held.get(p, on) > on:
            raise Unreadable("key struck while it is down")
        held[p] = off
    return [(float(on * QUARTER), float(off * QUARTER), p, left, max(f, 0))
            for on, off, p, left, f in presses.values()]
