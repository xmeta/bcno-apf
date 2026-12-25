"""Compare `--auto-hands` hands under several `--cross-weight` values.

    python evaluation/cross_weight.py staff BINARY SCORE.{musicxml,mxl} ... [--extra='ARG ...']
    python evaluation/cross_weight.py events BINARY INPUT.{mxl,mid} EVENTS.csv [--extra='ARG ...']
    python evaluation/cross_weight.py synthetic OUTDIR [--count 100] [--seed 1000]
    python evaluation/cross_weight.py paired BASE_BINARY BINARY INPUT[::ARGS] ... [--repeat 5]
    python evaluation/cross_weight.py music21 music21-10.5.3-py3-none-any.whl OUTDIR

`staff` counts the notes whose hand matches their staff (upper staff right). A staff
is notation, not an observed hand, so this is only a rough check. `events` compares
hands and fingers with a performer's, read from a CSV with the columns onset, pitch,
hand, finger and finger_name (seconds; hand R or L; finger 1-5; a name such as RTF,
right thumb). An empty hand or finger is taken from finger_name, each on its own, and
a given one must agree with it. Rows that repeat (onset, pitch, hand, finger) count
once.

Score notes are aligned to the rows in onset and pitch order by edit distance, ties
broken towards the local tempo, so extra played notes such as ornaments stay
unmatched. The score side is in quarter notes of the written score; output notes are
found again by their written onset tick and pitch. MIDI notes are timed with the
output's own tempo map (or `--bpm`) and matched one to one, in time order for each
pitch, to rows within 20 ms.

`synthetic` writes random two-staff scores of 2 to 8 bars: the upper staff a
melody between F4 and G5, the lower staff a chord and then held notes between E3
and D4, so a staff gives the hand that a player would use.

`paired` runs an older binary (whose default weight was 0) and a newer one with
their defaults on the same inputs, each optionally with its own CLI options after
`::`. It reports whether the newer binary with `--cross-weight 0` writes the same
bytes as the older default, the staff agreement of both defaults on MusicXML, and the
median time of `--repeat` runs of each, in alternating order, with whether every run
gave the same exit status, output and error text as the first.

`music21` writes the public scores of cross_weight.md from the music21 wheel
(`pip download music21==10.5.3 --no-deps`), and checks the wheel's and each
file's SHA-256. A score is unpacked from MXL; from scores with other parts only
the piano part is kept (its score-part and part); `nograce` drops every `<note>`
that holds `<grace`.

Every run reports the fixed denominator (reference notes), how many output and
reference notes were matched, how many weights could be scored, and whether they
were all scored on the same reference notes (null with fewer than two). An unmatched reference note counts as wrong. See cross_weight.md for
results. Data stays outside the repository.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scores  # noqa: E402

WEIGHTS = (0, 1, 5, 20, 100, 1000)
FINGERS = dict(T=1, I=2, M=3, R=4, L=5)
TOLERANCE = 0.02  # seconds between a MIDI note and its row


def read_events(text):
    """Rows of a fingering CSV as dicts, with hand and finger filled in."""
    rows, seen = [], set()
    for line, row in enumerate(csv.DictReader(text.splitlines()), start=2):
        name = row["finger_name"]
        if len(name) != 3 or name[0] not in "RL" or name[1] not in FINGERS or name[2] != "F":
            raise ValueError(f"line {line}: unknown finger name {name!r}")
        hand, finger = name[0], FINGERS[name[1]]
        if row["hand"] and row["hand"] != hand:
            raise ValueError(f"line {line}: hand {row['hand']} does not match {name}")
        if row["finger"] and int(row["finger"]) != finger:
            raise ValueError(f"line {line}: finger {row['finger']} does not match {name}")
        on, pitch = float(row["onset"]), int(row["pitch"])
        key = (on, pitch, hand, finger)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(on=on, p=pitch, hand=hand, finger=finger))
    return rows


def _edit_align(n, m, cost):
    """Index pairs of an edit alignment of n and m items: gaps cost 1, a match
    `cost(i, j)` (None where the items cannot match)."""
    table = [[float(i + j) if i == 0 or j == 0 else 0.0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = min(table[i - 1][j], table[i][j - 1]) + 1
            c = cost(i - 1, j - 1)
            if c is not None:
                best = min(best, table[i - 1][j - 1] + c)
            table[i][j] = best
    pairs, i, j = [], n, m
    while i and j:
        c = cost(i - 1, j - 1)
        if c is not None and table[i][j] == table[i - 1][j - 1] + c:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif table[i][j] == table[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def align(notes, events):
    """Pairs (note index, event index) of score notes (onset, pitch) and events.
    Onsets of notes are in any steady unit; the local tempo is learnt from a first
    alignment by pitch order alone."""
    s = sorted(range(len(notes)), key=lambda k: notes[k])
    e = sorted(range(len(events)), key=lambda k: (events[k]["on"], events[k]["p"]))
    same = lambda i, j: 0.0 if notes[s[i]][1] == events[e[j]]["p"] else None
    first = _edit_align(len(s), len(e), same)
    points = [(notes[s[i]][0], events[e[j]]["on"] - notes[s[i]][0]) for i, j in first]
    if not points:
        return []

    def trend(t):
        near = [r for x, r in points if abs(x - t) <= 2] or [r for _, r in points]
        return statistics.median(near)

    def timed(i, j):
        if same(i, j) is None:
            return None
        on = notes[s[i]][0]
        return 0.5 * min(1.0, abs(events[e[j]]["on"] - on - trend(on)))

    return [(s[i], e[j]) for i, j in _edit_align(len(s), len(e), timed)]


def match_timed(played, events, tolerance=TOLERANCE):
    """One-to-one pairs (played index, event index) of (seconds, pitch) notes and
    events: for each pitch, both in time order, within `tolerance` seconds."""
    pairs = []
    for pitch in {p for _, p in played}:
        a = sorted((t, k) for k, (t, p) in enumerate(played) if p == pitch)
        b = sorted((e["on"], k) for k, e in enumerate(events) if e["p"] == pitch)

        def near(i, j):
            gap = abs(a[i][0] - b[j][0])
            return gap / tolerance * 0.5 if gap < tolerance else None

        pairs += [(a[i][1], b[j][1]) for i, j in _edit_align(len(a), len(b), near)]
    return sorted(pairs)


def tempo_seconds(output):
    """Seconds of a MIDI tick under the output's tempo map, or its --bpm."""
    per_quarter = output["ppqn"]
    if output.get("override_bpm"):
        changes = [(0, output["override_bpm"])]
    else:
        changes = sorted(output.get("tempo_changes") or [(0, output["default_bpm"])])
        if changes[0][0] > 0:
            changes.insert(0, (0, output["default_bpm"]))

    def seconds(tick):
        total = 0.0
        for (at, bpm), nxt in zip(changes, changes[1:] + [(float("inf"), None)]):
            if tick <= at:
                break
            total += (min(tick, nxt[0]) - at) / per_quarter * 60 / bpm
        return total

    return seconds


def run(binary, path, weight, extra):
    """Output JSON, stderr and seconds of one run; weight None leaves the default."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.json")
        args = [binary, path, out, "--auto-hands", *extra]
        if weight is not None:
            args += ["--cross-weight", str(weight)]
        start = time.perf_counter()
        result = subprocess.run(args, capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        if result.returncode:
            return None, result.stderr.strip(), elapsed
        return json.loads(Path(out).read_text()), result.stderr.strip(), elapsed


def read_score(path):
    data = Path(path).read_bytes()
    return scores.read(scores.unpack(data) if data[:2] == b"PK" else data)


def written(output, note):
    """Written onset of an output note in quarter notes."""
    return Fraction(note["onset_tick"], output["divisions"])


def score_keys(path):
    """(quarter, pitch) of each score note with its staff hand. scores.read times
    are seconds at 120 quarter notes a minute."""
    keys = {}
    for on, _, p, left, _ in read_score(path):
        key = (Fraction(on).limit_denominator(1 << 20) * 2, p)
        if key in keys:
            raise ValueError(f"{path}: two notes at {key}")
        keys[key] = "left" if left else "right"
    return keys


def same_reference(sets):
    """How many weights were scored, and whether they were scored on the same
    reference notes (None with fewer than two)."""
    return dict(scored_weights=len(sets), same_reference_set=len(set(sets)) == 1 if len(sets) > 1 else None)


def repairs(output):
    return {k: output[k] for k in ("midi_repairs", "score_repairs") if k in output}


def staff(args):
    rows = []
    for path in args.inputs:
        keys = score_keys(path)
        row = dict(score=Path(path).name, reference=len(keys), weights={})
        sets = []
        for w in WEIGHTS:
            output, error, elapsed = run(args.binary, path, w, args.extra)
            if output is None:
                row["weights"][w] = dict(error=error)
                continue
            found = {}
            for n in output["notes"]:
                key = (written(output, n), n["pitch"])
                if key in keys and key not in found:
                    found[key] = n["hand"]
            sets.append(frozenset(found))
            row["weights"][w] = dict(
                staff=sum(found[k] == keys[k] for k in found), matched=len(found),
                unmatched_output=len(output["notes"]) - len(found),
                unmatched_reference=len(keys) - len(found),
                inverted=output["inverted_key_pairs"], ms=round(elapsed * 1000), **repairs(output))
        row.update(same_reference(sets))
        rows.append(row)
    return rows


def events(args):
    path, table = args.inputs
    performed = read_events(Path(table).read_text())
    midi = path.lower().endswith((".mid", ".midi"))
    if not midi:
        keys = sorted(score_keys(path))
        truth = {keys[i]: j for i, j in align([(float(q), p) for q, p in keys], performed)}
    result = dict(input=Path(path).name, reference=len(performed), weights={})
    sets = []
    for w in WEIGHTS:
        output, error, elapsed = run(args.binary, path, w, args.extra)
        if output is None:
            result["weights"][w] = dict(error=error)
            continue
        notes = output["notes"]
        if midi:
            seconds = tempo_seconds(output)
            pairs = match_timed([(seconds(n["onset_tick"]), n["pitch"]) for n in notes], performed)
        else:
            pairs, used = [], set()
            for k, n in enumerate(notes):
                j = truth.get((written(output, n), n["pitch"]))
                if j is not None and j not in used:
                    used.add(j)
                    pairs.append((k, j))
        sets.append(frozenset(j for _, j in pairs))
        hand = sum(notes[k]["hand"][0].upper() == performed[j]["hand"] for k, j in pairs)
        finger = sum(notes[k]["hand"][0].upper() == performed[j]["hand"]
                     and notes[k]["finger"] == performed[j]["finger"] for k, j in pairs)
        result["weights"][w] = dict(
            hand=hand, finger=finger, matched=len(pairs), output=len(notes),
            unmatched_output=len(notes) - len(pairs), unmatched_reference=len(performed) - len(pairs),
            inverted=output["inverted_key_pairs"], beam=output["beam"], ms=round(elapsed * 1000),
            **repairs(output))
    result.update(same_reference(sets))
    return result


STEPS = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def synthetic_score(seed, bars):
    """A random two-staff score in MusicXML (see the module text)."""
    rnd = random.Random(seed)
    white = [(s, o) for o in (3, 4, 5) for s in "CDEFGAB"]
    midi = lambda w: 12 * (w[1] + 1) + STEPS[w[0]]
    high = [w for w in white if 65 <= midi(w) <= 79]
    low = [w for w in white if 52 <= midi(w) <= 62]

    def note(w, duration, staff, chord=False):
        return (f"<note>{'<chord/>' if chord else ''}<pitch><step>{w[0]}</step><octave>{w[1]}</octave>"
                f"</pitch><duration>{duration}</duration><voice>{staff}</voice><staff>{staff}</staff></note>")

    measures = []
    for b in range(bars):
        if b % 2 == 0:
            upper = [(rnd.choice(high), 2)] + [(rnd.choice(high), 1) for _ in range(4)]
        else:
            upper = [(rnd.choice(high), 2) for _ in range(3)]
        if b == 0:
            chord = sorted(rnd.sample(low, 3), key=midi)
            lower = "".join(note(w, 4, 2, i > 0) for i, w in enumerate(chord)) + note(rnd.choice(low), 2, 2)
        else:
            lower = note(rnd.choice(low), 6, 2)
        attributes = "<attributes><divisions>2</divisions><staves>2</staves></attributes>" if b == 0 else ""
        measures.append(f'<measure number="{b + 1}">{attributes}{"".join(note(w, d, 1) for w, d in upper)}'
                        f"<backup><duration>6</duration></backup>{lower}</measure>")
    return ('<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list>'
            '<score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1">'
            + "".join(measures) + "</part></score-partwise>")


def synthetic(out, count, seed):
    Path(out).mkdir()
    for k in range(count):
        Path(out, f"r{k:03d}.musicxml").write_text(synthetic_score(seed + k, 2 + k % 7))


def staff_agreement(keys, output):
    found = {}
    for n in output["notes"]:
        key = (written(output, n), n["pitch"])
        if key in keys and key not in found:
            found[key] = n["hand"]
    return dict(staff=sum(found[k] == keys[k] for k in found), matched=len(found), reference=len(keys),
                inverted=output["inverted_key_pairs"])


def paired(base, binary, inputs, repeat):
    def once(program, path, extra):
        """(exit status, output bytes or None, stderr) and seconds of one run."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.json")
            start = time.perf_counter()
            result = subprocess.run([program, path, out, "--auto-hands", *extra], capture_output=True, text=True)
            elapsed = time.perf_counter() - start
            data = Path(out).read_bytes() if result.returncode == 0 else None
            return (result.returncode, data, result.stderr.strip()), elapsed

    rows = []
    for item in inputs:
        path, _, extra = item.partition("::")
        extra = extra.split()
        midi = path.lower().endswith((".mid", ".midi"))
        keys = None if midi else score_keys(path)
        row = dict(input=Path(path).name, args=" ".join(extra))
        (old, _), (zero, _), (new, _) = (once(base, path, extra),
                                         once(binary, path, extra + ["--cross-weight", "0"]),
                                         once(binary, path, extra))
        row["zero_identical"] = old == zero
        for name, (code, data, error) in (("base", old), ("new", new)):
            if data is None:
                row[name] = dict(error=error, status=code)
            elif keys is None:
                row[name] = dict(inverted=json.loads(data)["inverted_key_pairs"])
            else:
                row[name] = staff_agreement(keys, json.loads(data))
        times = {"base": [], "new": []}
        first = {"base": old, "new": new}
        programs = {"base": base, "new": binary}
        consistent = True
        for k in range(repeat):
            for name in ("base", "new") if k % 2 == 0 else ("new", "base"):
                outcome, elapsed = once(programs[name], path, extra)
                consistent &= outcome == first[name]
                times[name].append(elapsed)
        for name, values in times.items():
            row[name]["ms"] = round(statistics.median(values) * 1000, 1)
        row["repeat_consistent"] = consistent
        rows.append(row)
    return rows


WHEEL_SHA256 = "55463b646957139b92970178276dc9d9658f279ac802dc4a0f48d913c682ffcf"
# corpus path, part to keep (None: the only part), drop grace notes, output SHA-256
MUSIC21 = [
    ("mozart/k545/movement1_exposition.mxl", None, False,
     "5b72d6c0ad5aa935865e30e80fc91422b5a131d3f72caf8303cc75d00c5a1556"),
    ("cpebach/h186.mxl", None, True, "4493ef73135b792639c79bf44f6f6d7e13ed0211ed72b58da053860e1d8d4a8c"),
    ("schumann_clara/polonaise_op1n2.mxl", None, True,
     "aa40fcde7ee38f018ad48b9450d96b880dc89fe78e5f0f2997b2f12c7ce842b3"),
    ("schumann_clara/polonaise_op1n3.mxl", None, True,
     "fb9c37c169c1fa877111717c6fe88df4e3835fcf1e62a8c5734cc9109f6bd612"),
    ("schoenberg/opus19/movement2.mxl", None, False,
     "99b51a60b16ba85f4303ebe0ad294a2ceb330a26b4475157880ac09e48acf35a"),
    ("handel/rinaldo/Lascia_chio_pianga.mxl", "P2", False,
     "d621ff0312744cd30c17f7a46abf796b889ef92cd7bc62af41f6294ac61665a3"),
    ("liliuokalani/aloha_oe.mxl", "P6", False,
     "099dee3b93044feb84b7d360d8bcb09eec3dc95ce96dcfd92aaed7e45c9134a8"),
    ("joplin/maple_leaf_rag.mxl", None, False,
     "5fe979be991095d18bb9ee3394bf70d26237e37903ab7e751ee32e30b8e6460a"),
]


def keep_part(text, part):
    """The score with only `part` in its part list and body."""
    found = re.search(r"<part-list>.*?</part-list>", text, re.S)
    entry = re.search(r'<score-part id="%s".*?</score-part>' % re.escape(part), found.group(0), re.S)
    body = re.search(r'<part id="%s">.*?</part>' % re.escape(part), text, re.S)
    if entry is None or body is None:
        raise ValueError(f"no part {part}")
    return text[:found.start()] + "<part-list>" + entry.group(0) + "</part-list>" + body.group(0) + "</score-partwise>"


def drop_grace(text):
    return re.sub(r"<note\b(?:(?!</note>).)*?<grace\b(?:(?!</note>).)*?</note>", "", text, flags=re.S)


def music21(wheel, out):
    data = Path(wheel).read_bytes()
    if hashlib.sha256(data).hexdigest() != WHEEL_SHA256:
        raise SystemExit(f"{wheel}: not the music21 10.5.3 wheel")
    Path(out).mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name, part, nograce, digest in MUSIC21:
            raw = archive.read("music21/corpus/" + name)
            if raw[:2] == b"PK":
                raw = scores.unpack(raw)
            stem = name.replace("/", "_").rsplit(".", 1)[0]
            if part is None and not nograce:
                result, path = archive.read("music21/corpus/" + name), Path(out, stem + Path(name).suffix)
            else:
                text = raw.decode("utf-8")
                if part:
                    text, stem = keep_part(text, part), stem + ".piano"
                if nograce:
                    text, stem = drop_grace(text), stem + ".nograce"
                result, path = text.encode("utf-8"), Path(out, stem + ".musicxml")
            if hashlib.sha256(result).hexdigest() != digest:
                raise SystemExit(f"{path.name}: SHA-256 differs")
            path.write_bytes(result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["staff", "events", "synthetic", "paired", "music21"])
    parser.add_argument("binary", help="the release binary, or OUTDIR for synthetic")
    parser.add_argument("inputs", nargs="*")
    parser.add_argument("--extra", default="", help="CLI options for every run, as one string")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_intermixed_args(argv)
    if args.mode == "synthetic":
        return synthetic(args.binary, args.count, args.seed)
    if args.mode == "music21":
        if len(args.inputs) != 1:
            parser.error("music21 needs WHEEL and OUTDIR")
        return music21(args.binary, args.inputs[0])
    if not args.inputs:
        parser.error("no input")
    if args.mode == "paired":
        base, binary, *inputs = [args.binary, *args.inputs]
        if not inputs:
            parser.error("paired needs BASE_BINARY BINARY INPUT ...")
        print(json.dumps(paired(base, binary, inputs, args.repeat), ensure_ascii=False, indent=1))
        return
    args.extra = args.extra.split()
    if any(a == "--cross-weight" for a in args.extra):
        parser.error("--extra must not set --cross-weight")
    if args.mode == "events" and len(args.inputs) != 2:
        parser.error("events needs INPUT and EVENTS.csv")
    print(json.dumps(staff(args) if args.mode == "staff" else events(args), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
