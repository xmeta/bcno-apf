"""Cross-validate the learned models on PianoVAM training recordings.

Folds split works, as named in a hand-checked private manifest, so none is in both
training and scoring. Performers do overlap, unless --hold-pianists makes one fold of
each normalized pianist name and also leaves the fold's works out of training.
Only case and whitespace variants are grouped; aliases and actual identities
are not resolved, and identical normalized names are conservatively grouped.
Labels are PianoVAM's automatic ones; human-labelled recordings are never read.
"strict" keeps the hard limits; "relaxed" is the CLI default, which penalizes
broken limits when a hand has no other solution. Needs a platform with fork.
"""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import tempfile
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import external
from external import (attempt, bcno, bootstrap, check_audit, chirality_hmm, digest, load,
                      to_notes, unique, verify_clone)
from pianovam import align, labelled_segments, segment_xml

FOLDS = 5
MIN_NOTES = 25
WINDOWS = 12
WORK_PROTOCOL = "pianovam-history-cv-v8"
PIANIST_PROTOCOL = "pianovam-history-cv-v9"


def load_works(root, audit, manifest, keys):
    """Work name of each recording, from a manifest that was checked by hand.

    The manifest maps a recording to its composer and piece exactly as spelled in
    the metadata, plus the work. Any difference or gap is an error: titles are
    never matched automatically, because variant spellings would split a work.
    """
    data = (root/"metadata.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != audit["sha256"]["metadata.json"]:
        raise ValueError("metadata differs from audit")
    rows = list(json.loads(data, object_pairs_hook=unique).values())
    metadata = {r["record_time"]: r for r in rows}
    if len(metadata) != len(rows):
        raise ValueError("repeated recording in metadata")
    listed = json.loads(manifest.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if type(listed) is not dict or set(listed) != set(keys):
        raise ValueError("work manifest does not list exactly the recordings used")
    for key, row in listed.items():
        if (type(row) is not dict or set(row) != {"composer", "piece", "work"}
                or any(type(v) is not str for v in row.values()) or not row["work"]
                or row["work"] != " ".join(row["work"].casefold().split())
                or any(row[k] != metadata[key][k] for k in ("composer", "piece"))):
            raise ValueError("invalid work manifest entry: " + key)
    return {key: row["work"] for key, row in listed.items()}


def split(works, folds=FOLDS, seed=3):
    """Fold recordings, given each one's work, with similar fold sizes."""
    members = {}
    for key in sorted(works):
        members.setdefault(works[key], []).append(key)
    if len(members) < folds:
        raise ValueError("fewer works than folds")
    order = sorted(members)
    random.Random(seed).shuffle(order)
    result = [[] for _ in range(folds)]
    for name in sorted(order, key=lambda n: -len(members[n])):
        min(result, key=len).extend(members[name])
    check_folds(result, works)
    return result


def pianist_key(name):
    """Conservative spelling equivalence, not proof of a performer's identity."""
    if type(name) is not str:
        raise ValueError("each recording needs one named pianist")
    key = " ".join(name.casefold().split())
    if key in ("", "none", "nan", "n/a", "-", "noinfo", "unknown"):
        raise ValueError("each recording needs one named pianist")
    return key


def by_pianist(root, audit, keys):
    """Group equal normalized names; run_fold additionally holds out their works."""
    data = (root/"metadata.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != audit["sha256"]["metadata.json"]:
        raise ValueError("metadata differs from audit")
    rows = [r for r in json.loads(data, object_pairs_hook=unique).values()
            if r["record_time"] in keys]
    if (len(rows) != len(keys) or any("P2_name" not in r
                                    or r["P2_name"] not in (None, "") for r in rows)):
        raise ValueError("each recording needs one entry and exactly one pianist")
    pianist = {r["record_time"]: pianist_key(r.get("P1_name")) for r in rows}
    if set(pianist) != set(keys):
        raise ValueError("each recording needs one entry and exactly one pianist")
    names = sorted(set(pianist.values()))
    if len(names) < 2:
        raise ValueError("pianist holdout needs at least two normalized names")
    return [sorted(k for k in keys if pianist[k] == p) for p in names]


def check_folds(folds, works):
    """Every recording is in one fold and no work is in two."""
    if sorted(k for f in folds for k in f) != sorted(works):
        raise ValueError("folds do not partition the recordings")
    if sum(len({works[k] for k in f}) for f in folds) != len(set(works.values())):
        raise ValueError("a work is in two folds")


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
    index, held, data, works, binary, chirality, window, seed = task
    banned = {works[k] for k in held}
    fitted = [k for k in sorted(data) if works[k] not in banned]
    fitting = [s for k in fitted for s in data[k]]
    rng = random.Random(index)
    sample = []
    for key in held:
        long = [s for s in data[key] if len(s) >= MIN_NOTES]
        sample += [(key, s) for s in rng.sample(long, min(WINDOWS, len(long)))]
    with tempfile.TemporaryDirectory() as tmp:
        model = train(binary, fitting, Path(tmp))
        models = {"history": model}
        if window:
            from window_model import dump, train as train_window  # needs torch
            models["window"] = Path(tmp)/"window"
            models["window"].write_text(dump(train_window(fitting, seed)))
        systems = {}
        for mode, options in (("strict", ["--strict"]), ("relaxed", [])):
            systems[f"BEM-1 {mode}"] = bcno(binary, *options)
            for label, file in models.items():
                systems[f"BEM-1 + {label} {mode}"] = bcno(
                    binary, "--history-model", file, *options)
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
        return rows, dict(recordings={k: works[k] for k in sorted(held)}, model_sha256={k: digest(v) for k, v in models.items()},
                          excluded_from_training=sorted(set(data) - set(held) - set(fitted)),
                          training_windows=len(fitting), scored_windows=len(sample))


def summarize(rows, works, system="BEM-1 + history relaxed"):
    """Rows: system, recording, window, labels, failed, correct, broken limits.

    A window is the digest of its notes and labels. Broken limits are
    (releases, stretched pairs, excess semitones), or None if not reported.
    Intervals resample works, given for each recording.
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
    pieces = sorted({works[k] for k in recordings})

    def by_piece(name, i):
        return [sum(per[name][k][i] for k in recordings if works[k] == g) for g in pieces]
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
                            works_behind=sum(a > b for a, b in zip(mine, other)),
                            works=len(pieces), recordings=len(recordings))
    return result


def fold_protocol(hold_pianists):
    if hold_pianists:
        return dict(protocol=PIANIST_PROTOCOL, folds_by="pianist",
                    performer_identity_rule="casefold-whitespace-v1")
    return dict(protocol=WORK_PROTOCOL, folds_by="work")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("works", type=Path, help="private work manifest")
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--chirality", type=Path)
    p.add_argument("--window", action="store_true", help="also train the network (needs torch)")
    p.add_argument("--hold-pianists", action="store_true")
    p.add_argument("--seed", type=int, default=0, help="seed of the network's training")
    args = p.parse_args()
    audited = digest(args.audit)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    if args.chirality:
        verify_clone("chirality", args.chirality.resolve())
    data = {key: list(labelled_segments(align(notes, auto)))
            for key, notes, auto, _ in load(args.root, audit, "train")}
    manifest = digest(args.works)
    works = load_works(args.root, audit, args.works, data)
    binary = args.binary.resolve()
    before = digest(binary)
    folds = by_pianist(args.root, audit, set(data)) if args.hold_pianists else split(works)
    tasks = [(i, held, data, works, binary, args.chirality and args.chirality.resolve(),
              args.window, args.seed)
             for i, held in enumerate(folds)]
    with get_context("fork").Pool(FOLDS) as pool:
        parts = pool.map(run_fold, tasks, chunksize=1)
    rows = [row for part, _ in parts for row in part]
    if (digest(binary), digest(args.works), digest(args.audit)) != (before, manifest, audited):
        raise ValueError("binary, work manifest or audit changed during the run")
    result = dict(**fold_protocol(args.hold_pianists), binary_sha256=before,
                  audit_sha256=audited, seed=args.seed,
                  environment=dict(python=platform.python_version(), machine=platform.machine(),
                                   **{k: version(k) for k in ("numpy", "torch") if args.window}),
                  works_sha256=manifest,
                  folds=[fold for _, fold in parts], systems=summarize(
                      rows, works, f"BEM-1 + {'window' if args.window else 'history'} relaxed"))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["systems"], indent=2))


if __name__ == "__main__":
    main()
