"""Compare `--auto-hands` hands under several `--cross-weight` values.

    python evaluation/cross_weight.py staff BINARY SCORE.{musicxml,mxl} ... [--extra='ARG ...']
    python evaluation/cross_weight.py events BINARY INPUT.{mxl,mid} EVENTS.csv [--extra='ARG ...']

`staff` counts the notes whose hand matches their staff (upper staff right). A staff
is notation, not an observed hand, so this is only a rough check. `events` compares
hands and fingers with a performer's, read from a CSV with the columns onset, pitch,
hand, finger and finger_name (seconds; hand R or L; finger 1-5; a name such as RTF,
right thumb). Rows with an empty hand or finger take them from finger_name, and a
repeated (onset, pitch, finger_name) row counts once. Score notes are aligned to the
rows in onset and pitch order by edit distance, with ties broken towards the local
tempo, so extra played notes such as ornaments stay unmatched. MIDI notes are matched
at 120 quarter notes a minute within 20 ms. See cross_weight.md for results. Data stays
outside the repository.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scores  # noqa: E402

WEIGHTS = (0, 1, 5, 20, 100, 1000)
FINGERS = dict(T=1, I=2, M=3, R=4, L=5)


def read_events(text):
    """Rows of a fingering CSV as dicts, with hand and finger filled in."""
    rows, seen = [], set()
    for row in csv.DictReader(text.splitlines()):
        name = row["finger_name"]
        if len(name) != 3 or name[0] not in "RL" or name[1] not in FINGERS:
            raise ValueError(f"unknown finger name {name!r}")
        hand, finger = name[0], FINGERS[name[1]]
        if row["hand"] and (row["hand"] != hand or int(row["finger"]) != finger):
            raise ValueError(f"finger name {name} does not match {row['hand']}{row['finger']}")
        key = (row["onset"], row["pitch"], name)
        if key in seen:
            continue
        seen.add(key)
        rows.append(dict(on=float(row["onset"]), p=int(row["pitch"]), hand=hand, finger=finger))
    return rows


def _edit_align(a, b, cost):
    """Index pairs of an edit alignment of a and b: gaps cost 1, a match `cost(i, j)`
    (None where the items differ)."""
    n, m = len(a), len(b)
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
    """Pairs (note index, event index) of score notes (onset, pitch) and events."""
    s = sorted(range(len(notes)), key=lambda k: notes[k])
    e = sorted(range(len(events)), key=lambda k: (events[k]["on"], events[k]["p"]))
    same = lambda i, j: 0.0 if notes[s[i]][1] == events[e[j]]["p"] else None
    first = _edit_align(s, e, same)
    points = [(notes[s[i]][0], events[e[j]]["on"] - notes[s[i]][0]) for i, j in first]

    def trend(t):
        near = [r for x, r in points if abs(x - t) <= 2] or [r for _, r in points]
        return statistics.median(near)

    def timed(i, j):
        if same(i, j) is None:
            return None
        on = notes[s[i]][0]
        return 0.5 * min(1.0, abs(events[e[j]]["on"] - on - trend(on)))

    return [(s[i], e[j]) for i, j in _edit_align(s, e, timed)] if points else []


def run(binary, path, weight, extra):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.json")
        start = time.perf_counter()
        result = subprocess.run([binary, path, out, "--auto-hands", "--cross-weight", str(weight), *extra],
                                capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        if result.returncode:
            return None, result.stderr.strip(), elapsed
        return json.loads(Path(out).read_text()), result.stderr.strip(), elapsed


def seconds(output, note):
    per_quarter = output.get("ppqn") or output["divisions"]
    return note["onset_tick"] / per_quarter * 0.5


def read_score(path):
    data = Path(path).read_bytes()
    return scores.read(scores.unpack(data) if data[:2] == b"PK" else data)


def staff(args):
    rows = []
    for path in args.inputs:
        notes = defaultdict(set)
        for on, _, p, left, _ in read_score(path):
            notes[(on, p)].add("left" if left else "right")
        row = dict(score=Path(path).name, weights={})
        for w in WEIGHTS:
            output, error, elapsed = run(args.binary, path, w, args.extra)
            if output is None:
                row["weights"][w] = dict(error=error)
                continue
            keyed = [n for n in output["notes"] if (seconds(output, n), n["pitch"]) in notes]
            agree = sum(n["hand"] in notes[(seconds(output, n), n["pitch"])] for n in keyed)
            row["weights"][w] = dict(staff=agree, notes=len(keyed), inverted=output["inverted_key_pairs"],
                                     ms=round(elapsed * 1000))
        rows.append(row)
    return rows


def events(args):
    path, table = args.inputs
    performed = read_events(Path(table).read_text())
    midi = path.lower().endswith((".mid", ".midi"))
    if not midi:
        notes = [(on, p) for on, _, p, _, _ in read_score(path)]
        truth = {notes[i]: performed[j] for i, j in align(notes, performed)}
    rows = []
    for w in WEIGHTS:
        output, error, elapsed = run(args.binary, path, w, args.extra)
        if output is None:
            rows.append(dict(weight=w, error=error))
            continue
        used, matched = set(), []
        for n in output["notes"]:
            on = seconds(output, n)
            if midi:
                hits = [j for j, e in enumerate(performed)
                        if j not in used and e["p"] == n["pitch"] and abs(e["on"] - on) < 0.02]
                if hits:
                    used.add(hits[0])
                    matched.append((n, performed[hits[0]]))
            elif (on, n["pitch"]) in truth:
                matched.append((n, truth[(on, n["pitch"])]))
        hand = sum(n["hand"][0].upper() == e["hand"] for n, e in matched)
        finger = sum(n["hand"][0].upper() == e["hand"] and n["finger"] == e["finger"] for n, e in matched)
        rows.append(dict(weight=w, notes=len(output["notes"]), matched=len(matched), events=len(performed),
                         hand=hand, finger=finger, inverted=output["inverted_key_pairs"], beam=output["beam"],
                         ms=round(elapsed * 1000)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["staff", "events"])
    parser.add_argument("binary")
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--extra", default="", help="CLI options for every run, as one string")
    args = parser.parse_args(argv)
    args.extra = args.extra.split()
    if args.mode == "events" and len(args.inputs) != 2:
        parser.error("events needs INPUT and EVENTS.csv")
    print(json.dumps(staff(args) if args.mode == "staff" else events(args), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
