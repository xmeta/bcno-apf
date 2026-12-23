"""Cross-validate the finger-history model on PianoVAM training recordings.

Folds split compositions, so no piece is in both training and scoring, even in
another recording. Performers do overlap. Labels are PianoVAM's automatic ones;
human-labelled recordings are never read.
"strict" keeps the hard limits; "relaxed" is the CLI default, which penalizes
broken limits when a hand has no other solution. Needs a platform with fork.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
from multiprocessing import get_context
from pathlib import Path

import external
from external import (attempt, bcno, bootstrap, check_audit, chirality_hmm, digest, load,
                      to_notes, verify_clone)
from pianovam import align, labelled_segments, segment_xml

FOLDS = 5
MIN_NOTES = 25
WINDOWS = 12


def composition(row):
    """Name of a piece that survives the spelling variants in PianoVAM's metadata."""
    composer, piece = (re.sub(r"^n/a \[(.*)\]$", r"\1", " ".join(row[k].casefold().split()))
                       for k in ("composer", "piece"))
    composer = re.sub(r"\s*\(.*\)", "", composer).split()[-1]
    catalogue = re.search(r"\bk\. ?(\d+)", piece)
    return f"{composer}: {'k.' + catalogue[1] if catalogue else piece}"


def compositions(root, audit, keys):
    data = (root/"metadata.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != audit["sha256"]["metadata.json"]:
        raise ValueError("metadata differs from audit")
    rows = {r["record_time"]: r for r in json.loads(data).values()}
    return {k: composition(rows[k]) for k in keys}


def split(groups, folds=FOLDS, seed=3):
    """Fold recordings, given each one's composition, with similar fold sizes."""
    members = {}
    for key in sorted(groups):
        members.setdefault(groups[key], []).append(key)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    result = [[] for _ in range(folds)]
    for name in sorted(order, key=lambda n: -len(members[n])):
        min(result, key=len).extend(members[name])
    return result


def window_id(segment):
    """Digest of every note and label, so equal ids mean equal windows."""
    rows = [[*map(str, key), label] for key, label in segment]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def train(binary, segments, directory):
    for i, segment in enumerate(segments):
        (directory/f"{i}.xml").write_bytes(segment_xml(segment))
    (directory/"list").write_text("".join(f"{i}.xml\n" for i in range(len(segments))))
    subprocess.run([binary, "train-history", directory/"model",
                    "--score-list", directory/"list"], check=True, capture_output=True)
    return directory/"model"


def run_fold(task):
    index, held, data, binary, chirality = task
    fitting = [s for k in sorted(data) if k not in held for s in data[k]]
    rng = random.Random(index)
    sample = []
    for key in held:
        long = [s for s in data[key] if len(s) >= MIN_NOTES]
        sample += [(key, s) for s in rng.sample(long, min(WINDOWS, len(long)))]
    with tempfile.TemporaryDirectory() as tmp:
        model = train(binary, fitting, Path(tmp))
        systems = {}
        for mode, options in (("strict", ["--strict"]), ("relaxed", [])):
            systems[f"BEM-1 {mode}"] = bcno(binary, *options)
            systems[f"BEM-1 + history {mode}"] = bcno(binary, "--history-model", model, *options)
        if chirality:
            systems["HMM order 2"] = chirality_hmm(chirality, 2, fitting)
        rows = []
        for name, predict in systems.items():
            for key, segment in sample:
                window = window_id(segment)
                fingers, failure, _, _ = attempt(predict, to_notes(segment))
                rows.append((name, key, window, len(segment), failure is not None, sum(
                    p == label for p, (_, label) in zip(fingers or [], segment)),
                    tuple(external._broken) or None))
        return rows, dict(recordings=sorted(held), model_sha256=digest(model),
                          training_windows=len(fitting), scored_windows=len(sample))


def summarize(rows, groups, system="BEM-1 + history relaxed"):
    """Rows: system, recording, window, labels, failed, correct, broken limits.

    A window is the digest of its notes and labels. Broken limits are
    (releases, stretched pairs, excess semitones), or None if not reported.
    Intervals resample compositions, given for each recording in groups.
    """
    recordings = sorted({r[1] for r in rows})
    per, windows, broken = {}, {}, {}
    for name, key, window, labels, failed, correct, limits in rows:
        cell = per.setdefault(name, {k: [0] * 4 for k in recordings})[key]
        for i, value in enumerate((labels, correct, failed, 0 if failed else labels)):
            cell[i] += value
        windows.setdefault(name, []).append((key, window, labels))
        broken.setdefault(name, []).append((failed, limits))
    if any(sorted(w) != sorted(windows[system]) for w in windows.values()):
        raise ValueError("systems were scored on different windows")
    pieces = sorted({groups[k] for k in recordings})

    def by_piece(name, i):
        return [sum(per[name][k][i] for k in recordings if groups[k] == g) for g in pieces]
    labels, mine = by_piece(system, 0), by_piece(system, 1)
    result = {}
    for name, cells in per.items():
        other = by_piece(name, 1)
        total = [sum(cells[k][i] for k in recordings) for i in range(4)]
        # Failed windows report nothing; without any output the counts are unknown.
        limits = [b for failed, b in broken[name] if not failed]
        known = [sum(b[i] for b in limits) for i in range(3)] if limits and None not in limits else [None] * 3
        result[name] = dict(accuracy=total[1] / total[0], labels=total[0],
                            covered=total[3],
                            covered_accuracy=total[1] / total[3] if total[3] else None,
                            failed_windows=total[2], released=known[0],
                            stretched_pairs=known[1], excess_semitones=known[2],
                            gain_ci95=bootstrap(mine, other, labels),
                            compositions_behind=sum(a > b for a, b in zip(mine, other)),
                            compositions=len(pieces), recordings=len(recordings))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--chirality", type=Path)
    args = p.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    if args.chirality:
        verify_clone("chirality", args.chirality.resolve())
    data = {key: list(labelled_segments(align(notes, auto)))
            for key, notes, auto, _ in load(args.root, audit, "train")}
    groups = compositions(args.root, audit, data)
    binary = args.binary.resolve()
    before = digest(binary)
    tasks = [(i, held, data, binary, args.chirality and args.chirality.resolve())
             for i, held in enumerate(split(groups))]
    with get_context("fork").Pool(FOLDS) as pool:
        parts = pool.map(run_fold, tasks, chunksize=1)
    rows = [row for part, _ in parts for row in part]
    if digest(binary) != before:
        raise ValueError("binary changed during the run")
    result = dict(protocol="pianovam-history-cv-v5", binary_sha256=before,
                  audit_sha256=digest(args.audit),
                  folds=[fold for _, fold in parts], systems=summarize(rows, groups))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["systems"], indent=2))


if __name__ == "__main__":
    main()
