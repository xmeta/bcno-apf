"""Score frozen models on the SKY-Piano sample pieces, in two steps.

    python evaluation/sky_piano.py freeze SKYPIANO record.json --binary BINARY \\
        --hands model.hands --networks new.networks --recurrent recurrent.model --works works.json \\
        --same same.json
    python evaluation/sky_piano.py score SKYPIANO record.json out.json --binary ... (as above)

SKYPIANO holds a folder per piece with fingering_events.csv: onset, offset and pitch of
each played note, and a hand and finger where the dataset's authors accepted their
automatic label.

works.json is the file all models were trained with, and same.json maps each piece to the
recordings in it of the same work, found by title. Both steps read the training record of
each model (training_record.py) and stop if a model was not trained on exactly the works
file's training recordings, or if one of those is a work that is scored.

`freeze` scores nothing. It records the SHA-256 of every file by its role, the options of
each method and the commit of this code, which must have no local change. `score` refuses
to start if any of that differs, and keeps a log next to the record: once scores are
written there, the same record cannot be scored again.

Every method gets the same attacks, in the same passages. Rows of one key in the same
millisecond are one attack, which lasts until the latest release. If their accepted labels
differ, the attack is not scored. A key struck again while it is held ends there. With given
hands, a note without a label is context: it goes to the hand its rejected label names, or
to the hand of the nearest note that has one. Records, logs and data stay outside the repository.
"""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path

import numpy as np

import external
import training_record
from final_test import RunLog, source
from hand_model import PASSAGE, SEARCH, ask
from second_test import prepare

MODELS = ("hands", "networks", "recurrent")
ROLES = ("binary", *MODELS, "works", "same")
# Files of each method, by role, and its other options.
GIVEN = {"networks": ["--history-model", "networks"],
         "recurrent": ["--history-model", "recurrent"], "BEM-1": []}
FREE = {"--hand-model + networks": ["--hand-model", "hands", "--history-model", "networks"],
        "--auto-hands + recurrent": [*SEARCH, "--history-model", "recurrent"]}


def read(path):
    """Attacks (onset, offset, pitch, left, finger or 0) in onset, then pitch order."""
    with path.open(encoding="utf-8", newline="") as f:
        return attacks(path, [(r, (r["hand"], int(r["finger"])) if r["hand"] and r["finger"] else None,
                               r["hand"] or r["finger_name"][:1]) for r in csv.DictReader(f)])


def attacks(path, notes):
    """The same from (row, label to score or None, hand or "") of each note."""
    copies = {}
    for r, label, side in notes:
        on, off = (round(float(r[k])*1000) for k in ("onset", "offset"))
        copies.setdefault((on, int(r["pitch"])), []).append((max(off, on + 1), label, side))
    rows, held = [], {}
    for (on, pitch), found in sorted(copies.items()):
        labels = {label for _, label, _ in found if label}
        side, finger = labels.pop() if len(labels) == 1 else ("", 0)
        sides = {s for *_, s in found if s}
        side = side or (sides.pop() if len(sides) == 1 else "")
        rows.append([on, max(off for off, *_ in found), pitch,
                     {"L": 1, "R": 0, "": None}[side], finger])
        if pitch in held:
            held[pitch][1] = min(held[pitch][1], on)
        held[pitch] = rows[-1]
    known = [r for r in rows if r[3] is not None]
    if not known:
        raise ValueError(f"{path}: no attack has a known hand")
    near = [r[3] if r[3] is not None else min(
        known, key=lambda k: abs(k[0] - r[0])*.012 + abs(k[2] - r[2]))[3] for r in rows]
    return [(on/1000, off/1000, pitch, left, finger)
            for (on, off, pitch, _, finger), left in zip(rows, near)]


def cut(rows):
    """Passages of at most PASSAGE notes that do not divide an onset."""
    part = []
    for _, group in groupby(rows, key=lambda r: r[0]):
        group = list(group)
        if part and len(part) + len(group) > PASSAGE:
            yield part
            part = []
        part += group
    yield part


def given(binary, parts, options):
    """Signed fingers from the CLI when the hands are given, 0 where it fails, and a tally."""
    predict, found, failed = external.bcno(binary, *options), [], 0
    for part in parts:
        fingers, failure, *_ = external.attempt(predict, prepare(part)[0])
        failed += failure is not None
        found += [0]*len(part) if failure else fingers
    return np.array(found), {"passages": len(parts), "failed": failed}


def free(binary, parts, options):
    """The same when the CLI also chooses the hands."""
    answers = [ask(binary, part, options) for part in parts]
    return np.concatenate([a for a, _ in answers]), dict(sum((t for _, t in answers[1:]),
                                                             answers[0][1]))


def evaluate(binary, rows, files):
    """Scored attacks of one piece, and how many of them each method gets right."""
    parts = list(cut(rows))
    left, finger = (np.array([r[i] for r in rows]) for i in (3, 4))
    truth, known = np.where(left == 1, -finger, finger), finger > 0
    right = {"hand, split at middle C": np.array([r[2] < 60 for r in rows]) == left}
    tally = {}
    for name, options in GIVEN.items():
        found, tally[f"hands given, {name}"] = given(
            binary, parts, [files.get(o, o) for o in options])
        right[f"finger, hands given, {name}"] = found == truth
    for name, options in FREE.items():
        found, tally[name] = free(binary, parts, [files.get(o, o) for o in options])
        right |= {f"hand, {name}": found*truth > 0, f"both, {name}": found == truth,
                  f"answered, {name}": found != 0}
    return dict(attacks=len(rows), labels=int(known.sum()), tally=tally,
                right={name: int((v & known).sum()) for name, v in right.items()})


def describe(files, pieces):
    """All that decides a score. Fails if a model learned from a work that is scored."""
    same = json.loads(files["same"].read_text(encoding="utf-8"))
    if set(same) != {p.parent.name for p in pieces}:
        raise ValueError("same.json must name every piece")
    training_record.check([files[k] for k in MODELS], files["works"], same)
    return dict(training={k: external.digest(training_record.file(files[k])) for k in MODELS},
                commit=source(), files={k: external.digest(v) for k, v in files.items()},
                pieces={p.parent.name: external.digest(p) for p in pieces},
                options=json.loads(json.dumps(dict(given=GIVEN, free=FREE, passage=PASSAGE))))


def show(result):
    total = dict(attacks=0, labels=0, right={})
    for row in result.values():
        for k in ("attacks", "labels"):
            total[k] += row[k]
        for k, v in row["right"].items():
            total["right"][k] = total["right"].get(k, 0) + v
    for name, row in [*result.items(), ("all", total)]:
        print(name, row["attacks"], "attacks", row["labels"], "labels")
        for k, v in row["right"].items():
            print(f"  {v/row['labels']*100:5.1f}%  {k}" if row["labels"] else f"    N/A   {k}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("freeze", "score"))
    p.add_argument("skypiano", type=Path)
    p.add_argument("record", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    for name in ROLES:
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    if (a.step == "score") != (a.output is not None):
        p.error("score needs an output file, freeze has none")
    files = {k: getattr(a, k).resolve() for k in ROLES}
    pieces = sorted(a.skypiano.glob("*/fingering_events.csv"))
    if not pieces:
        p.error("no pieces")
    now = describe(files, pieces)
    # Read before anything is written, so that bad input does not use up the record.
    attacks = {p.parent.name: read(p) for p in pieces}
    if not any(finger for rows in attacks.values() for *_, finger in rows):
        raise ValueError("no piece has an accepted label")
    if a.step == "freeze":
        with a.record.open("x", encoding="utf-8") as f:
            json.dump(now, f, indent=1)
        return
    if json.loads(a.record.read_text(encoding="utf-8")) != now:
        raise ValueError("a file, an option or the code is not the one of the record")
    if a.output.exists():
        p.error("output exists")
    with RunLog(a.record, sha256=external.digest(a.record)) as log:
        result = {k: evaluate(files["binary"], rows, files) for k, rows in attacks.items()}
        if describe(files, pieces) != now:
            raise ValueError("a file changed during the run")
        log.add("scored", result=result)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    show(result)


if __name__ == "__main__":
    main()
