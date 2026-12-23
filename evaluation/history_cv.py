"""Cross-validate the finger-history model on PianoVAM training recordings.

Folds split recordings, so no recording is in both training and scoring. Labels
are PianoVAM's automatic ones; human-labelled recordings are never read.
"""
import argparse
import json
import random
import subprocess
import tempfile
from multiprocessing import get_context
from pathlib import Path

from external import (attempt, bcno, bootstrap, check_audit, chirality_hmm, digest, load,
                      to_notes, verify_clone)
from pianovam import align, labelled_segments, segment_xml

FOLDS = 5
MIN_NOTES = 25
WINDOWS = 12


def split(recordings, folds=FOLDS, seed=3):
    order = sorted(recordings)
    random.Random(seed).shuffle(order)
    return [order[i::folds] for i in range(folds)]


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
        systems = {"BEM-1": bcno(binary),
                   "BEM-1 + history": bcno(binary, "--history-model", model)}
        if chirality:
            systems["HMM order 2"] = chirality_hmm(chirality, 2, fitting)
        rows = []
        for name, predict in systems.items():
            for key, segment in sample:
                fingers, failure, _, _ = attempt(predict, to_notes(segment))
                rows.append((name, key, len(segment), failure is not None, sum(
                    p == label for p, (_, label) in zip(fingers or [], segment))))
    return rows


def summarize(rows, system="BEM-1 + history"):
    recordings = sorted({r[1] for r in rows})
    per = {}
    for name, key, labels, failed, correct in rows:
        cell = per.setdefault(name, {k: [0, 0, 0] for k in recordings})[key]
        cell[0] += labels
        cell[1] += correct
        cell[2] += failed
    labels = [per[system][k][0] for k in recordings]
    mine = [per[system][k][1] for k in recordings]
    result = {}
    for name, cells in per.items():
        other = [cells[k][1] for k in recordings]
        result[name] = dict(accuracy=sum(other) / sum(labels), labels=sum(labels),
                            failed_windows=sum(cells[k][2] for k in recordings),
                            gain_ci95=bootstrap(mine, other, labels),
                            recordings_behind=sum(a > b for a, b in zip(mine, other)),
                            recordings=len(recordings))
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
    binary = args.binary.resolve()
    before = digest(binary)
    tasks = [(i, held, data, binary, args.chirality and args.chirality.resolve())
             for i, held in enumerate(split(data))]
    with get_context("fork").Pool(FOLDS) as pool:
        rows = [row for part in pool.map(run_fold, tasks, chunksize=1) for row in part]
    if digest(binary) != before:
        raise ValueError("binary changed during the run")
    result = dict(protocol="pianovam-history-cv-v1", binary_sha256=before,
                  audit_sha256=digest(args.audit), systems=summarize(rows))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["systems"], indent=2))


if __name__ == "__main__":
    main()
