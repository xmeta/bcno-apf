"""Final comparison on PianoVAM recordings kept out of training and tuning.

The rules are in final_test.md. Run it once.

--rehearse scores training recordings instead, to test this code. Its numbers mean
nothing, because the models have seen those recordings.
"""
import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from external import (CHECKPOINTS, COMMITS, bcno, bootstrap, check_audit, chirality_hmm, digest,
                      load, neural, run, to_notes, unique, verify_clone, verify_file)
from history_cv import load_works
from pianovam import align, labelled_segments, read

SYSTEM = "BEM-1 + network"
RIVALS = ("BEM-1", "BEM-1 + statistics", "HMM order 2", "ArLSTM", "ArGNN")
# SHA-256 of every private input. The run refuses to start if any differs.
FROZEN = dict(
    binary="f5c7fda5324fcab89378efe3dd212cd2b957976b9db859ddce656c0fd0195af6",
    network="d467b629a0b7051228b38cfda155a87cbf2d982c0fdbf96f043175b77df876e9",
    statistics="52699c04744b7575a896a898a9c38de3b87dd9502d0560007d8b09dc962f9a55",
    recordings="0dc5cb40e701bbd3a1205bfec32f3f915e0b0e81f88f04551510fd00e657beb8",
    works="848f69e1ab710c69e28d06a249ab7c3858ccbfb3cc80bc4f76dc19650db19fc2",
    audit="066ce65c187dd13add954a2fd078691751df8c3b163d9fd4eff970eba9238a40")

ENVIRONMENT = dict(python="3.13.18", machine="x86_64", numpy="2.5.5", torch="2.16.0")
SIZE = dict(recordings=17, works=17, pianists=4, labels=29281)


def check_recordings(listed, audit, metadata, works):
    """Refuse a test list that touches a recording, work or pianist used before.

    listed maps each recording to its composer, piece, work and pianist, in three
    parts: "test"; "used", the training and human-labelled recordings; and "tried",
    those added to training in an experiment and then dropped. works gives the
    training recordings' works from the manifest behind the cross-validation.
    """
    training = {k for k, v in audit["splits"].items() if v["role"] == "train"}
    human = {k for k in audit["splits"] if f"Fingering_GT/{k}.tsv" in audit["sha256"]}
    if set(listed) != {"test", "used", "tried"}:
        raise ValueError("list needs test, used and tried recordings")
    test, before = listed["test"], {**listed["used"], **listed["tried"]}
    if set(listed["used"]) != training | human or set(listed["tried"]) & set(listed["used"]):
        raise ValueError("recordings used before are not listed exactly")
    if not test or set(test) & set(before) or not set(test) <= set(audit["splits"]):
        raise ValueError("test recordings are missing, used before or not in the audit")
    for key, row in {**before, **test}.items():
        known = metadata[key]
        if (set(row) != {"composer", "piece", "work", "pianist"}
                or any(type(v) is not str or not v for v in row.values())
                or row["work"] != " ".join(row["work"].casefold().split())
                or any(row[k] != known[k] for k in ("composer", "piece"))
                or row["pianist"] != known["P1_name"]):
            raise ValueError("invalid entry: " + key)
    if any(metadata[k]["P2_name"] or metadata[k]["performance_method"] != "Solo" for k in test):
        raise ValueError("a test recording is not solo")
    if works != {k: listed["used"][k]["work"] for k in training}:
        raise ValueError("works differ from the cross-validation manifest")
    if {r["work"] for r in test.values()} & {r["work"] for r in before.values()}:
        raise ValueError("a test work was used before")
    fitted = {before[k]["pianist"] for k in training | set(listed["tried"])}
    if {r["pianist"] for r in test.values()} & fitted:
        raise ValueError("a test pianist was used in training")


def check_size(test, audit):
    """The test set must have the size stated in final_test.md."""
    size = dict(recordings=len(test), works=len({r["work"] for r in test.values()}),
                pianists=len({r["pianist"] for r in test.values()}),
                labels=sum(audit["splits"][k]["labelled"] for k in test))
    if size != SIZE:
        raise ValueError(f"unexpected test set: {size}")


class RunLog:
    """Private record next to the recording list that allows one scored run.

    It is created before any test note is read. A run that stopped before scoring
    may be repeated with a reason; once the scores are recorded, no run may start.
    """
    def __init__(self, recordings, repeat=None, **about):
        self.path = recordings.with_name(recordings.name + ".runs.jsonl")
        if repeat is None:
            self.path.open("x").close()
        else:
            rows = [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines()]
            if any(r["event"] == "scored" for r in rows):
                raise ValueError("the final test was already scored")
        self.add("start", repeat=repeat, **about)

    def add(self, event, **row):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(event=event, time=now, **row)) + "\n")
            f.flush()
            os.fsync(f.fileno())


def source():
    """Commit of this code, which must have no local change."""
    def git(*args):
        return subprocess.run(["git", "-C", str(Path(__file__).parent), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    if git("status", "--porcelain", "--", "."):
        raise ValueError("the evaluation code has uncommitted changes")
    return git("rev-parse", "HEAD")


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
    if set(cells) != {SYSTEM, *RIVALS} or any(set(c) != set(listed) for c in cells.values()):
        raise ValueError("a system or recording is missing")
    # Without a labelled window there is nothing to score; coverage shows it.
    keys = sorted(k for k in listed if cells[SYSTEM][k][3])
    works = sorted({listed[k]["work"] for k in keys})
    if any(sorted(k for k in c if c[k][3]) != keys or any(c[k][0] != cells[SYSTEM][k][0] for k in keys)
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
    rivals = [table[r]["gain_ci95"][0] for r in RIVALS]
    return dict(labels=sum(labels), works=len(works), systems=table,
                ahead_of_all=min(rivals) > 0)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("root", "audit", "recordings", "works", "binary", "network", "statistics", "chirality",
                 "argnn", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--repeat", metavar="REASON", help="rerun after a run that never scored")
    args = p.parse_args()
    inputs = {k: getattr(args, k).resolve() for k in FROZEN}
    hashes = {k: digest(v) for k, v in inputs.items()}
    environment = dict(python=platform.python_version(), machine=platform.machine(),
                       numpy=version("numpy"), torch=version("torch").split("+")[0])
    if environment != ENVIRONMENT:
        p.error(f"needs {ENVIRONMENT}, not {environment}")
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("output exists or its directory does not")
    if hashes != FROZEN:
        p.error("the binary, a model, a list or the audit is not the frozen one")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    data = args.root/"metadata.json"
    if digest(data) != audit["sha256"]["metadata.json"]:
        raise ValueError("metadata differs from audit")
    training = {k for k, v in audit["splits"].items() if v["role"] == "train"}
    # load_works also refuses a recording that the metadata lists twice.
    works = load_works(args.root, audit, args.works, training)
    metadata = {r["record_time"]: r for r in json.loads(data.read_bytes()).values()}
    listed = json.loads(args.recordings.read_text(encoding="utf-8"), object_pairs_hook=unique)
    check_recordings(listed, audit, metadata, works)
    check_size(listed["test"], audit)

    def check_clones():
        for clone in ("chirality", "argnn"):
            verify_clone(clone, getattr(args, clone).resolve())
        for file, expected in CHECKPOINTS.items():
            verify_file(args.argnn/"models"/file, expected)
    check_clones()
    commit = source()
    fitting = [s for _, notes, auto, _ in load(args.root, audit, "train")
                for s in labelled_segments(align(notes, auto))]
    binary = inputs["binary"]
    systems = {
        SYSTEM: bcno(binary, "--history-model", inputs["network"]),
        "BEM-1": bcno(binary),
        "BEM-1 + statistics": bcno(binary, "--history-model", inputs["statistics"]),
        "HMM order 2": chirality_hmm(args.chirality.resolve(), 2, fitting),
        **{kind: neural(args.argnn.resolve(), kind, 10) for kind in ("ArLSTM", "ArGNN")}}
    # The rehearsal never opens a test recording.
    chosen = {k: listed["used"][k] for k in training} if args.rehearse else listed["test"]
    log = None if args.rehearse else RunLog(args.recordings.resolve(), args.repeat,
                                            commit=commit, sha256=hashes)
    windows, coverage = [], {}
    for key in sorted(chosen):
        segments, total = read_segments(args.root, audit, key)
        if total != audit["splits"][key]["labelled"]:
            raise ValueError("label count differs from audit: " + key)
        if args.rehearse:
            segments = segments[:5]
        windows += [(key, s) for s in segments]
        coverage[key] = [total, sum(map(len, segments))]
    outcomes = iter(run(systems, [(n, to_notes(s)) for n in systems for _, s in windows],
                        args.jobs))
    cells = {name: {key: [0, 0, 0, 0] for key in chosen} for name in systems}
    for name in systems:
        for key, segment in windows:
            fingers, failure, _, _ = next(outcomes)
            cell = cells[name][key]
            hits = sum(f == label for f, (_, label) in zip(fingers or [], segment))
            for i, v in enumerate((len(segment), hits, failure is not None, 1)):
                cell[i] += v
    if {k: digest(v) for k, v in inputs.items()} != hashes:
        raise ValueError("an input changed during the run")
    check_clones()
    if log:  # from here on the scores exist, so no other run may start
        log.add("scored", coverage=coverage, cells=cells)
    result = dict(protocol="pianovam-final-v1", rehearsal=args.rehearse, sha256=hashes,
                  source_commit=commit, environment=environment,
                  external_commits={k: COMMITS[k] for k in ("chirality", "argnn")},
                  checkpoint_sha256=CHECKPOINTS, coverage=coverage, cells=cells,
                  **summarize(cells, chosen))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: result[k] for k in ("rehearsal", "labels", "works", "systems",
                                             "ahead_of_all")}, indent=2))


if __name__ == "__main__":
    main()
