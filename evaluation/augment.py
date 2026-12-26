"""Label-keeping data augmentation for fingering training, tested on synthetic scores (#274).

Rows are (onset, end, MIDI pitch, hand, finger): times in integer microseconds,
hand 0 right and 1 left, finger 1 to 5. Every transform keeps the hand and finger
of each row and the order of attacks, and notes struck together stay together.
Whether the fingering is still the right one afterwards is what `invariance`
measures; it is not assumed.

    python evaluation/augment.py invariance BINARY out.json
    python evaluation/augment.py history BINARY out.json

Both commands use only synthetic scores drawn here, so no corpus is read. The
teachers are the CLI's own models (BEM-1 and the classic model), not pianists, so
the figures say how these models see the transforms, not how people finger.
"""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from external import bootstrap
from predict import score, validated_fingers

NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
MAJOR = (0, 2, 4, 5, 7, 9, 11)
BLACK = {1, 3, 6, 8, 10}
PROTOCOL = "synthetic-augmentation-v2"


def black(pitch):
    return pitch % 12 in BLACK


def check(rows):
    """Refuse rows the transforms and the score writer cannot keep exact."""
    for on, off, pitch, hand, finger in rows:
        if (type(on) is not int or type(off) is not int or not 0 <= on < off
                or not 21 <= pitch <= 108 or hand not in (0, 1) or finger not in range(1, 6)):
            raise ValueError("invalid row")
    return rows


def shift(rows, semitones):
    """Move every pitch; an octave is 12. Refuses to leave the 88 keys."""
    moved = [(a, b, p + semitones, h, f) for a, b, p, h, f in check(rows)]
    if any(not 21 <= r[2] <= 108 for r in moved):
        raise ValueError("shift leaves the keyboard")
    return moved


def colours_kept(rows, semitones, fingers=(1, 5)):
    """True when no thumb or fifth finger moves from a white key to a black one."""
    return not any(f in fingers and not black(p) and black(p + semitones)
                   for _, _, p, _, f in rows)


def colour_runs(rows, semitones, minimum=8):
    """Shifted passages of one hand in which colours_kept holds throughout.

    Each hand is cut before and after every onset group in which a thumb or fifth
    finger would move onto a black key; passages of fewer than minimum notes are
    dropped. Notes held into a cut are not carried over.
    """
    runs = []
    for hand in (0, 1):
        mine = sorted((r for r in check(rows) if r[3] == hand), key=lambda r: (r[0], r[2]))
        groups = []
        for r in mine:
            if groups and groups[-1][0][0] == r[0]:
                groups[-1].append(r)
            else:
                groups.append([r])
        run = []
        for group in groups + [None]:
            if group is None or not colours_kept(group, semitones):
                if len(run) >= minimum:
                    runs.append(shift(run, semitones))
                run = []
            else:
                run += group
    return runs


def structure(rows):
    """Per row, its onset group's rank and the ranks of the onsets it is held over.

    Two scores with the same structure strike the same notes together, in the same
    order, and hold each note over the same attacks.
    """
    starts = sorted({r[0] for r in rows})
    rank = {t: i for i, t in enumerate(starts)}
    return [(rank[a], tuple(i for i, t in enumerate(starts) if a < t < b)) for a, b, *_ in rows]


def tempo(rows, factor):
    """Scale all times by factor (above 1 is slower).

    Rounding to microseconds can merge attacks or change which attacks a note is
    held over; such a result is refused rather than returned.
    """
    if not factor > 0:
        raise ValueError("tempo factor must be positive")
    scaled = [(round(a*factor), round(b*factor), p, h, f) for a, b, p, h, f in check(rows)]
    if any(a >= b for a, b, *_ in scaled):
        raise ValueError("tempo leaves a note without duration")
    if structure(scaled) != structure(rows):
        raise ValueError("tempo rounding changes which notes are struck or held together")
    return scaled


def jitter(rows, rng, width):
    """Move each onset group by up to width microseconds, keeping groups in order.

    All notes struck together, in either hand, move together, and each group moves
    by less than half the gap to its neighbours, so no two groups swap or merge.
    A note's end moves with its onset.
    """
    starts = sorted({r[0] for r in check(rows)})
    moves = {}
    for i, t in enumerate(starts):
        gaps = [t - starts[i - 1]] if i else []
        gaps += [starts[i + 1] - t] if i + 1 < len(starts) else []
        limit = min([width, *((g - 1)//2 for g in gaps)])
        moves[t] = rng.randint(-limit, limit) if limit > 0 else 0
    low = min(moves[t] + t for t in starts)
    base = -low if low < 0 else 0
    new = {t: t + moves[t] + base for t in starts}
    result = []
    for a, b, p, h, f in rows:
        # The end stays between the same two attacks as before, so every note is
        # still held over exactly the attacks it was held over.
        before = [new[t] for t in starts if t < b]
        after = [new[t] for t in starts if t >= b]
        end = b + moves[a] + base
        end = max(end, max(before) + 1)
        if after:
            end = min(end, after[0])
        result.append((new[a], end, p, h, f))
    if structure(result) != structure(rows):
        raise AssertionError("jitter changed the score's structure")
    return result


def name(pitch):
    return NAMES[pitch % 12] + str(pitch//12 - 1)


def to_xml(rows, labelled):
    """Two-staff MusicXML starting at the first onset; with labelled, each note carries its finger."""
    origin = min(r[0] for r in check(rows))
    keys = [(str(i), f"{(a - origin)/1e6:.6f}", f"{(b - origin)/1e6:.6f}", name(p), str(h))
            for i, (a, b, p, h, _) in enumerate(rows)]
    data = score(keys)
    if not labelled:
        return data
    root = ET.fromstring(data)
    for note, row in zip(root.findall(".//note"), rows):
        technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
        ET.SubElement(technical, "fingering").text = str(row[4])
    return ET.tostring(root, encoding="utf-8")


def piece(rng, tonic, notes=48):
    """A random two-hand piece in one major key, labels left at 1 for a teacher.

    Each hand walks the scale by steps of up to a fourth, with an occasional
    sixth, and strikes a third or a triad about a fifth of the time.
    """
    rows = []
    for hand, centre in ((0, 72), (1, 48)):
        scale = [p for p in range(21, 109) if (p - tonic) % 12 in MAJOR]
        at = min(range(len(scale)), key=lambda i: abs(scale[i] - centre))
        t, count = 0, 0
        while count < notes:
            at += rng.choice((-3, -2, -1, -1, 1, 1, 2, 3)) if rng.random() < .9 else rng.choice((-5, 5))
            at = max(0, min(len(scale) - 3, at))
            if abs(scale[at] - centre) > 12:
                at += -2 if scale[at] > centre else 2
            step = rng.choice((125000, 250000, 250000, 500000))
            length = step - 20000 if rng.random() < .8 else step//2
            group = [scale[at]]
            if rng.random() < .2 and at + 2 < len(scale):
                group.append(scale[at + 2])
                if rng.random() < .5 and at + 4 < len(scale):
                    group.append(scale[at + 4])
            for p in group:
                rows.append((t, t + length, p, hand, 1))
            t += step
            count += len(group)
    rows.sort(key=lambda r: (r[0], r[3], r[2]))
    return rows


def solve(binary, rows, *options):
    """(fingered rows, relaxed) from the CLI, or (None, False) if it fails.

    relaxed is True when the CLI broke a hand limit to find a fingering, which it
    records in a comment at the top of its output.
    """
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/"in.xml", Path(tmp)/"out.xml"
        data = to_xml(rows, False)
        src.write_bytes(data)
        done = subprocess.run([binary, src, out, *options], capture_output=True)
        if done.returncode:
            return None, False
        relaxed = b"<!--bcno-apf-relaxation" in out.read_bytes()
        with out.open("rb") as stream:
            fingers = validated_fingers(data, stream, allow_relaxation=True)
    return [(a, b, p, h, int(f)) for (a, b, p, h, _), f in zip(rows, fingers)], relaxed


def feasible(binary, rows):
    """True when the given fingering passes check-context's hand limits."""
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp)/"ref.xml"
        ref.write_bytes(to_xml(rows, True))
        done = subprocess.run([binary, "check-context", ref], capture_output=True, text=True)
    return done.returncode == 0 and "CONTEXT_CHECK feasible" in done.stdout


TRANSFORMS = {
    **{f"shift {k:+d}": (lambda r, rng, k=k: shift(r, k)) for k in (-12, 12, *range(-6, 0), *range(1, 7))},
    **{f"tempo x{x}": (lambda r, rng, x=x: tempo(r, x)) for x in (.5, .8, 1.25, 2)},
    "jitter 10 ms": lambda r, rng: jitter(r, rng, 10000),
    "jitter 30 ms": lambda r, rng: jitter(r, rng, 30000),
}
TEACHERS = {"bem": ("--strict",), "classic": ("--classic",)}


def invariance(binary, pieces=100, seed=0):
    """How often each teacher's fingering changes when the score is transformed."""
    rng = random.Random(seed)
    totals = {(t, k): dict(pieces=0, notes=0, changed=0, pieces_changed=0, failed=0,
                           labels_feasible=0)
              for t in TEACHERS for k in TRANSFORMS}
    for _ in range(pieces):
        rows = piece(rng, rng.randrange(12))
        for teacher, options in TEACHERS.items():
            original, relaxed = solve(binary, rows, *options)
            if original is None or relaxed:
                continue
            for key, transform in TRANSFORMS.items():
                total = totals[teacher, key]
                try:
                    moved = transform(original, random.Random(rng.random()))
                except ValueError:
                    total["skipped"] = total.get("skipped", 0) + 1
                    continue
                again, relaxed = solve(binary, moved, *options)
                total["relaxed"] = total.get("relaxed", 0) + relaxed
                total["pieces"] += 1
                total["labels_feasible"] += feasible(binary, moved)
                if again is None:
                    total["failed"] += 1
                    continue
                changed = sum(a[4] != b[4] for a, b in zip(moved, again))
                total["notes"] += len(moved)
                total["changed"] += changed
                total["pieces_changed"] += changed > 0
    return [dict(teacher=t, transform=k, **v) for (t, k), v in totals.items()]


def history_model(binary, scores, path):
    with tempfile.TemporaryDirectory() as tmp:
        names = []
        for i, rows in enumerate(scores):
            names.append(Path(tmp)/f"{i}.xml")
            names[-1].write_bytes(to_xml(rows, True))
        listing = Path(tmp)/"list.txt"
        listing.write_text("".join(f"{n}\n" for n in names), encoding="utf-8")
        subprocess.run([binary, "train-history", path, "--score-list", listing],
                       check=True, capture_output=True)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def augmented(train, kind, binary):
    """Training scores of one condition; originals always come first."""
    extra = []
    for rows in train:
        for k in range(-6, 6):
            if kind == "octave" and k in (-1, 1):
                if any(not 21 <= r[2] + 12*k <= 108 for r in rows):
                    continue
                moved = shift(rows, 12*k)
            elif kind.startswith("transpose") and k:
                if any(not 21 <= r[2] + k <= 108 for r in rows):
                    continue
                if kind == "transpose-colour":
                    extra += colour_runs(rows, k)
                    continue
                moved = shift(rows, k)
                if kind == "transpose-relabel":
                    moved, _ = solve(binary, moved, "--classic")
                    if moved is None:
                        continue
            else:
                continue
            extra.append(moved)
    return train + extra


CONDITIONS = ("none", "octave", "transpose", "transpose-colour", "transpose-relabel")


def history_study(binary, seeds=3, train_count=60, test_count=60):
    """Train the finger statistics on C major only, score on the other keys.

    The teacher is the classic model, so BEM-1 is not scored against itself.
    "transpose" adds the eleven other keys with the original fingers,
    "transpose-colour" only the passages of those keys in which no thumb or
    fifth finger moves onto a black key, and "transpose-relabel" the same keys fingered again by the
    teacher, which a real corpus cannot provide.
    """
    runs = []
    for seed in range(seeds):
        rng = random.Random(1000 + seed)
        label = lambda rows: solve(binary, rows, "--classic")[0]
        train = [r for r in (label(piece(rng, 0)) for _ in range(train_count)) if r]
        test = [r for r in (label(piece(rng, rng.randrange(1, 12))) for _ in range(test_count)) if r]
        scores, relaxations = {}, {}
        with tempfile.TemporaryDirectory() as tmp:
            models = {}
            for kind in CONDITIONS:
                scores_of = augmented(train, kind, binary)
                path = Path(tmp)/f"{kind}.model"
                models[kind] = dict(sha256=history_model(binary, scores_of, path),
                                    scores=len(scores_of), path=path)
            for kind in ("bem", *CONDITIONS):
                options = () if kind == "bem" else ("--history-model", models[kind]["path"])
                correct, loose = [], []
                for rows in test:
                    found, relaxed = solve(binary, rows, *options)
                    correct.append(0 if found is None else
                                   sum(a[4] == b[4] for a, b in zip(rows, found)))
                    loose.append(found is None or relaxed)
                scores[kind] = correct
                relaxations[kind] = loose
        labels = [len(r) for r in test]
        # Pieces that every system fingered within the hand limits.
        kept = [i for i in range(len(test)) if not any(v[i] for v in relaxations.values())]
        within = {k: [v[i] for i in kept] for k, v in scores.items()}
        kept_labels = [labels[i] for i in kept]
        result = dict(seed=seed, train_pieces=len(train), test_pieces=len(test),
                      test_notes=sum(labels), models={k: {"sha256": v["sha256"], "scores": v["scores"]}
                                                      for k, v in models.items()},
                      agreement={k: sum(v)/sum(labels) for k, v in scores.items()},
                      versus_none={k: dict(zip(("low", "high"), bootstrap(scores[k], scores["none"], labels)))
                                   for k in CONDITIONS[1:]},
                      relaxed_or_failed={k: sum(v) for k, v in relaxations.items()},
                      within_limits=dict(
                          pieces=len(kept), notes=sum(kept_labels),
                          agreement={k: sum(v)/sum(kept_labels) for k, v in within.items()},
                          versus_none={k: dict(zip(("low", "high"), bootstrap(within[k], within["none"], kept_labels)))
                                       for k in CONDITIONS[1:]}))
        runs.append(result)
    return runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("invariance", "history"))
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pieces", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args(argv)
    binary = args.binary.resolve()
    if args.command == "invariance":
        result = invariance(binary, args.pieces)
    else:
        result = history_study(binary, args.seeds)
    report = dict(protocol=PROTOCOL, command=args.command, python=sys.version.split()[0],
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), results=result)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=1)
        stream.write("\n")


if __name__ == "__main__":
    main()
