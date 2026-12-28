"""Fourth comparison: the systems of the third test on SKY-Piano performances.

The rules are in fourth_test.md. Two steps, so that the list is fixed before scoring:

    python evaluation/fourth_test.py list SKYPIANO list.json
    python evaluation/fourth_test.py score SKYPIANO BINARY works.networks recurrent.model window.model rivals.pickle CHIRALITY ARGNN PIANOVAM FOR_ELISE works.json out.json

`list` runs no system. It writes hashes and counts of the performances of WORKS; the
committed copy is fourth_test_corpus.json. `score` reads only that list and starts once.
"""
import argparse
import csv
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import third_test
from external import COMMITS, digest
from final_test import RunLog, source
from second_test import passages, prepare
from sky_piano import attacks
from third_test import count, load_systems, measure

CORPUS = Path(__file__).with_name("fourth_test_corpus.json")
# The one ledger of this protocol is LEDGER + ".runs.jsonl", in the project's shared folder.
LEDGER = Path("/mnt/project-files/evaluation/sky-test/fourth_test")
# Works of the graded and free tasks that are in no training recording of the systems, by title.
WORKS = {
    "bach_prelude_c_wtc1": "Bach, Prelude BWV 846",
    "beethoven_moonlight_1": "Beethoven, op. 27 no. 2, 1st movement",
    "chopin_nocturne_op9_no2": "Chopin, op. 9 no. 2",
    "chopin_waltz_op18_eb": "Chopin, op. 18",
    "chopin_waltz_op64_no2": "Chopin, op. 64 no. 2",
    "beethoven_sonata_op_13_2nd_movement": "Beethoven, op. 13, 2nd movement",
    "prokofiev_toccata_op_11": "Prokofiev, op. 11",
}
# Scored here first, to test this code: works the third test's systems had in training.
REHEARSAL = ("data/P03/graded/mozart_k545_1/r1", "data/P07/graded/mozart_k545_1/r1")
MEASURED = ("A", "B")  # tiers read from the motion; C is filled in by a model


def table(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def measured(row):
    """Hand and finger if they were read from the motion without doubt, else None."""
    if row["tier"] in MEASURED and not row["ambiguity"] and row["hand"] and row["finger"]:
        return row["hand"], int(row["finger"])
    return None


def read(folder):
    """Attacks (onset, offset, pitch, left, finger or 0) of one performance."""
    return attacks(folder, [(r, measured(r), r["hand"]) for r in table(folder/"fingering.csv.gz")])


def describe(root, path, work, name):
    """Folder of a performance, and what the committed list says about it: no player or path."""
    rows, files = read(root/path), {"fingering": "fingering.csv.gz"}
    if (root/path/"score_alignment.csv.gz").exists():
        files["alignment"] = "score_alignment.csv.gz"
    return root/path, dict(name=name, work=work, attacks=len(rows),
                           labels=sum(r[4] > 0 for r in rows),
                           sha256={k: digest(root/path/v) for k, v in files.items()})


def listing(root):
    """Every performance of WORKS that has finger labels."""
    with (root/"metadata/performances.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["piece_id"] in WORKS and "fingering" in r["modalities"].split()]
    if {r["piece_id"] for r in rows} != set(WORKS):
        raise ValueError("a listed work has no performance with labels")
    result = []
    for work in WORKS:
        paths = sorted(r["path"] for r in rows if r["piece_id"] == work)
        result += [describe(root, path, work, f"{work} {i}") for i, path in enumerate(paths, 1)]
    return result


def pianists(performances):
    """How often two pianists use the same hand and finger on the same score note.

    Per work: pairs of notes compared, and how many of them agree.
    """
    result, fingers = {}, {}
    for folder, p in performances:
        if "alignment" not in p["sha256"]:
            continue
        label = {r["note_idx"]: measured(r) for r in table(folder/"fingering.csv.gz")}
        fingers.setdefault(p["work"], []).append({
            r["score_id"]: label[r["note_idx"]]
            for r in table(folder/"score_alignment.csv.gz")
            if r["status"] == "match" and label[r["note_idx"]]})
    for work, played in fingers.items():
        pairs = [a[k] == b[k] for a, b in combinations(played, 2) for k in a.keys() & b.keys()]
        if pairs:
            result[work] = dict(performances=len(played), pairs=len(pairs), same=sum(pairs))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    step = p.add_subparsers(dest="step", required=True)
    one = step.add_parser("list")
    for name in ("skypiano", "output"):
        one.add_argument(name, type=Path)
    two = step.add_parser("score")
    for name in ("skypiano", "binary", "networks", "recurrent", "window", "rivals", "chirality",
                 "argnn", "pianovam", "for_elise", "works", "output"):
        two.add_argument(name, type=Path)
    two.add_argument("--rehearse", action="store_true",
                     help="score two performances of a work in training, to test this code")
    two.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("output exists or its directory does not")
    if args.step == "list":
        rows = [entry for _, entry in listing(args.skypiano)]
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
        for r in rows:
            print(r["name"], r["attacks"], r["labels"])
        return

    commit = None if args.rehearse else source()  # so the list is the committed one
    listed = CORPUS.read_bytes()
    fixed = third_test.CORPUS.read_bytes()
    models = json.loads(fixed)["models"]  # fixed on 2026-12-24, before the data was available
    if measure(args) != models:
        raise ValueError("a model or training file is not the one of the third test")

    def performances():
        if args.rehearse:
            return [describe(args.skypiano, path, path, path) for path in REHEARSAL]
        return listing(args.skypiano)

    found = performances()

    def unchanged():
        return (measure(args) == models and third_test.CORPUS.read_bytes() == fixed
                and CORPUS.read_bytes() == listed and performances() == found)

    if not args.rehearse and [p for _, p in found] != json.loads(listed)["performances"]:
        raise ValueError("the performances are not the listed ones")
    systems, _ = load_systems(args, models)
    cases = [(p["name"], *prepare(part)) for folder, p in found for part in passages(read(folder))]
    totals = {p["name"]: p["labels"] for _, p in found}
    group = {p["name"]: p["work"] for _, p in found}
    if not unchanged():
        raise ValueError("an input changed before the run")

    def result(correct):
        summary = third_test.summarize(correct, totals, group)
        del summary["ahead_of_others"]  # too few works for a verdict; see fourth_test.md
        for w in summary["weighting"].values():
            del w["ahead_of_others"]
        return summary

    if args.rehearse:
        correct = count(systems, cases, totals, args.jobs)
        summary, same = result(correct), pianists(
            [(folder, dict(p, work="rehearsal")) for folder, p in found])
    else:
        # From here on the test is spent. RunLog without a repeat refuses an existing ledger.
        with RunLog(LEDGER, commit=commit, sha256=models,
                    corpus=hashlib.sha256(listed).hexdigest()) as log:
            correct = count(systems, cases, totals, args.jobs)
            log.add("counted", table=correct)
            if not unchanged():
                raise ValueError("an input changed during the run, so its scores are invalid")
            summary = result(correct)
            same = pianists(found)
            log.add("scored", result=summary, pianists=same)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(protocol="sky-piano-v1", rehearsal=args.rehearse, commit=commit,
                       sha256=models, corpus=hashlib.sha256(listed).hexdigest(),
                       external_commits={k: COMMITS[k] for k in ("chirality", "argnn")},
                       totals=totals, table=correct, summary=summary, pianists=same), f, indent=1)
    for weighting, w in summary["weighting"].items():
        print(weighting, summary["labels"], "labels,", summary["groups"], "works")
        for name, row in w["systems"].items():
            low, high = row.get("gain_ci95", (0, 0))
            print(f"  {name:40} {row['agreement']:.3f} {row.get('gain', 0):+.3f} "
                  f"({low:+.3f}, {high:+.3f}) failed={row['failed']}")
    print("same finger by two pianists:", same)


if __name__ == "__main__":
    main()
