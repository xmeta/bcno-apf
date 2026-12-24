"""Score frozen models once on the SKY-Piano sample pieces.

    python evaluation/sky_piano.py SKYPIANO BINARY out.json --hands model.hands \\
        --networks new.networks --recurrent recurrent.model

SKYPIANO holds a folder per piece with fingering_events.csv: onset, offset and pitch of
each played note, and a hand and finger where the dataset's authors accepted their
automatic label. Only those notes are scored. With given hands, a note without a label is
context: it goes to the hand its rejected label names, or to the nearer hand. The output
file is created before scoring, so a second run needs another file. Data and results stay
outside the repository.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import external
from hand_model import SEARCH, ask
from second_test import passages, prepare


def read(path):
    """Rows (onset, offset, pitch, left, finger or 0) in onset, then pitch order."""
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            side = r["hand"] or r["finger_name"][:1]
            left = {"L": 1, "R": 0, "": None}[side]
            finger = int(r["finger"]) if r["hand"] and r["finger"] else 0
            rows.append([float(r["onset"]), float(r["offset"]), int(r["pitch"]), left, finger])
    rows.sort(key=lambda r: (r[0], r[2]))
    known = [r for r in rows if r[3] is not None]
    for row in rows:
        if row[3] is None:
            near = min(known, key=lambda r: abs(r[0] - row[0])*12 + abs(r[2] - row[2]))
            row[3] = near[3]
    return [tuple(r) for r in rows]


def given(binary, rows, options):
    """Signed fingers from the CLI when the hands are given; 0 where it fails."""
    predict, found = external.bcno(binary, *options), []
    for part in passages(rows):
        # The data lists a few notes twice. A key is struck once, with one finger.
        once = list({(r[0], r[2]): r for r in reversed(part)}.values())[::-1]
        fingers, failure, *_ = external.attempt(predict, prepare(once)[0])
        by_key = {} if failure else {(r[0], r[2]): f for r, f in zip(once, fingers)}
        found += [by_key.get((r[0], r[2]), 0) for r in part]
    return np.array(found)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("skypiano", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    for name in ("hands", "networks", "recurrent"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    binary = a.binary.resolve()
    history = {"networks": ["--history-model", a.networks],
               "recurrent": ["--history-model", a.recurrent], "BEM-1": []}
    pieces = sorted(a.skypiano.glob("*/fingering_events.csv"))
    with a.output.open("x", encoding="utf-8") as f:
        result = {"sha256": {str(v.name): hashlib.sha256(v.read_bytes()).hexdigest()
                             for v in (a.binary, a.hands, a.networks, a.recurrent)}}
        for path in pieces:
            rows = read(path)
            left, finger = (np.array([r[i] for r in rows]) for i in (3, 4))
            truth, known = np.where(left == 1, -finger, finger), finger > 0
            right = {f"finger, hands given, {name}": given(binary, rows, options) == truth
                     for name, options in history.items()}
            for name, search in (
                    ("--hand-model + networks", ["--hand-model", a.hands, *history["networks"]]),
                    ("--auto-hands + recurrent", [*SEARCH, *history["recurrent"]])):
                found, tally = ask(binary, rows, search)
                right |= {f"hand, {name}": found*truth > 0, f"both, {name}": found == truth,
                          f"answered, {name}": found != 0}
                result.setdefault("tally", {})[f"{path.parent.name} {name}"] = dict(tally)
            right["hand, split at middle C"] = np.array([r[2] < 60 for r in rows]) == left
            result[path.parent.name] = {"notes": len(rows), "labels": int(known.sum()), **{
                name: int((v & known).sum()) for name, v in right.items()}}
        json.dump(result, f, indent=1)
    for name, row in result.items():
        if name not in ("sha256", "tally"):
            print(name, row["notes"], "notes", row["labels"], "labels")
            for k, v in row.items():
                if k not in ("notes", "labels"):
                    print(f"  {v/row['labels']*100:5.1f}%  {k}")


if __name__ == "__main__":
    main()
