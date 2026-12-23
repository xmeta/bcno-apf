"""Final comparison on PianoVAM recordings kept out of training and tuning.

The rules are in final_test.md. Run it once.

--rehearse scores training recordings instead, to test this code. Its numbers mean
nothing, because the models have seen those recordings.
"""
import argparse
import json
from pathlib import Path

from external import (CHECKPOINTS, COMMITS, bcno, bootstrap, check_audit, chirality_hmm, digest,
                      load, neural, run, to_notes, unique, verify_clone)
from pianovam import align, labelled_segments, read

SYSTEM = "BEM-1 + network"
RIVALS = ("BEM-1", "BEM-1 + statistics", "HMM order 2", "ArLSTM", "ArGNN")
# SHA-256 of every private input. The run refuses to start if any differs.
FROZEN = dict(
    binary="f5c7fda5324fcab89378efe3dd212cd2b957976b9db859ddce656c0fd0195af6",
    network="d467b629a0b7051228b38cfda155a87cbf2d982c0fdbf96f043175b77df876e9",
    statistics="52699c04744b7575a896a898a9c38de3b87dd9502d0560007d8b09dc962f9a55",
    recordings="0f68d45fc3cfaeeadcc92fcfe9ad4beec6fff03cfb98ff2e9bf0626f5e35d690",
    audit="066ce65c187dd13add954a2fd078691751df8c3b163d9fd4eff970eba9238a40")


def check_recordings(listed, audit, metadata):
    """Refuse a test list that touches training or human-labelled recordings.

    listed maps each recording to its composer, piece, work and pianist.
    """
    training = {k for k, v in audit["splits"].items() if v["role"] == "train"}
    human = {k for k in audit["splits"] if f"Fingering_GT/{k}.tsv" in audit["sha256"]}
    rows = listed["test"]
    if not rows or set(rows) & (training | human):
        raise ValueError("test list is empty or has used recordings")
    if set(listed["used"]) != training | human:
        raise ValueError("used recordings are not listed completely")
    for part in ("test", "used"):
        for key, row in listed[part].items():
            if (set(row) != {"composer", "piece", "work", "pianist"}
                    or any(type(v) is not str or not v for v in row.values())
                    or any(row[k] != metadata[key][k] for k in ("composer", "piece"))
                    or row["pianist"] != metadata[key]["P1_name"]):
                raise ValueError("invalid entry: " + key)
    if {r["work"] for r in rows.values()} & {r["work"] for r in listed["used"].values()}:
        raise ValueError("a test work was used before")
    fitted = {listed["used"][k]["pianist"] for k in training}
    if {r["pianist"] for r in rows.values()} & fitted:
        raise ValueError("a test pianist was used in training")


def read_segments(root, audit, key):
    """Labelled windows and label count of a recording, after checking its hashes."""
    files = {}
    notes = read(root/"TSV"/(key + ".tsv"), False, files, root)
    auto = read(root/"Fingering"/(key + ".tsv"), True, files, root)
    if any(audit["sha256"][k] != v for k, v in files.items()):
        raise ValueError("input differs from audit: " + key)
    aligned = align(notes, auto)
    return list(labelled_segments(aligned)), sum(v is not None for _, v in aligned)


def summarize(cells, listed):
    """cells: system -> recording -> [labels, correct, failed windows, windows]."""
    keys = sorted(cells[SYSTEM])
    works = sorted({listed[k]["work"] for k in keys})
    if any(sorted(c) != keys or any(c[k][0] != cells[SYSTEM][k][0] for k in keys)
           for c in cells.values()):
        raise ValueError("systems were scored on different notes")

    def by_work(name, i):
        return [sum(cells[name][k][i] for k in keys if listed[k]["work"] == w) for w in works]
    labels, mine = by_work(SYSTEM, 0), by_work(SYSTEM, 1)
    table = {}
    for name in cells:
        other = by_work(name, 1)
        table[name] = dict(
            agreement=sum(other)/sum(labels), failed_windows=sum(by_work(name, 2)),
            by_pianist={p: sum(cells[name][k][1] for k in keys if listed[k]["pianist"] == p)
                        / sum(cells[name][k][0] for k in keys if listed[k]["pianist"] == p)
                        for p in sorted({listed[k]["pianist"] for k in keys})})
        if name != SYSTEM:
            table[name].update(gain=(sum(mine) - sum(other))/sum(labels),
                               gain_ci95=bootstrap(mine, other, labels),
                               works_ahead=sum(a > b for a, b in zip(mine, other)))
    rivals = [table[r]["gain_ci95"][0] for r in RIVALS if r in table]
    return dict(labels=sum(labels), works=len(works), systems=table,
                ahead_of_all=len(rivals) == len(RIVALS) and min(rivals) > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "audit", "recordings", "binary", "network", "statistics", "chirality",
                 "argnn", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--rehearse", action="store_true")
    args = p.parse_args()
    inputs = {k: getattr(args, k).resolve() for k in FROZEN}
    hashes = {k: digest(v) for k, v in inputs.items()}
    if not args.rehearse and hashes != FROZEN:
        p.error("the binary, a model, the recording list or the audit is not the frozen one")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    data = args.root/"metadata.json"
    if digest(data) != audit["sha256"]["metadata.json"]:
        raise ValueError("metadata differs from audit")
    metadata = {r["record_time"]: r for r in json.loads(data.read_bytes()).values()}
    listed = json.loads(args.recordings.read_text(encoding="utf-8"), object_pairs_hook=unique)
    check_recordings(listed, audit, metadata)
    for clone in ("chirality", "argnn"):
        verify_clone(clone, getattr(args, clone).resolve())
    training = [s for _, notes, auto, _ in load(args.root, audit, "train")
                for s in labelled_segments(align(notes, auto))]
    binary = inputs["binary"]
    systems = {
        SYSTEM: bcno(binary, "--history-model", inputs["network"]),
        "BEM-1": bcno(binary),
        "BEM-1 + statistics": bcno(binary, "--history-model", inputs["statistics"]),
        "HMM order 2": chirality_hmm(args.chirality.resolve(), 2, training),
        **{kind: neural(args.argnn.resolve(), kind, 10) for kind in ("ArLSTM", "ArGNN")}}
    # The rehearsal never opens a test recording.
    chosen = ({k: v for k, v in listed["used"].items() if audit["splits"][k]["role"] == "train"}
              if args.rehearse else listed["test"])
    windows, coverage = [], {}
    for key in sorted(chosen):
        segments, total = read_segments(args.root, audit, key)
        if args.rehearse:
            segments = segments[:5]
        windows += [(key, s) for s in segments]
        coverage[key] = [total, sum(map(len, segments))]
    outcomes = iter(run(systems, [(n, to_notes(s)) for n in systems for _, s in windows],
                        args.jobs))
    cells = {}
    for name in systems:
        for key, segment in windows:
            fingers, failure, _, _ = next(outcomes)
            cell = cells.setdefault(name, {}).setdefault(key, [0, 0, 0, 0])
            hits = sum(f == label for f, (_, label) in zip(fingers or [], segment))
            for i, v in enumerate((len(segment), hits, failure is not None, 1)):
                cell[i] += v
    if {k: digest(v) for k, v in inputs.items()} != hashes:
        raise ValueError("an input changed during the run")
    result = dict(protocol="pianovam-final-v1", rehearsal=args.rehearse, sha256=hashes,
                  external_commits={k: COMMITS[k] for k in ("chirality", "argnn")},
                  checkpoint_sha256=CHECKPOINTS, coverage=coverage, cells=cells,
                  **summarize(cells, chosen))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ("rehearsal", "labels", "works", "systems",
                                             "ahead_of_all")}, indent=2))


if __name__ == "__main__":
    main()
