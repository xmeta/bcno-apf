"""Third comparison: agreement with the fingering printed in public scores (PDMX).

The rules are in third_test.md. Two steps, so that the corpus is fixed before scoring:

    python evaluation/third_test.py select SCORES PIANOVAM FOR_ELISE works.json scores.json
    python evaluation/third_test.py score SCORES BINARY works.networks recurrent.model window.model rivals.pickle CHIRALITY ARGNN PIANOVAM FOR_ELISE works.json out.json

SCORES holds NNNN.mxl and index.json. `select` runs no system and prints no fingering. It
leaves scores out for the reasons in third_test.md; its output is the `scores` part of
third_test_corpus.json. `score` reads only that committed list. It starts once: whatever
happens after the start is in the ledger, a second start is refused.
"""
import argparse
import hashlib
import json
import pickle
from collections import Counter
from itertools import groupby
from pathlib import Path

import retrain_ar
import training_record
from external import (COMMITS, bcno, bootstrap, chirality_hmm, chirality_rules, digest,
                      group_onsets, run, valid_finger, verify_clone)
from final_test import RunLog, source
from recurrent_model import load as load_training
from scores import Unreadable, read, unpack
from second_test import as_segments, passages, prepare

SPENT = True  # scored at commit f6ffaeb; see third_test.md
SYSTEM = "BEM-1 + mixed networks"  # under test
OURS = ("BEM-1 + recurrent", "BEM-1 + window network, same data")  # compared, not rivals

LABELS = 20  # fewest labels of a score
SHINGLE = 12  # intervals of the melody compared at a time
SHARED = .05  # largest share of a melody that may occur in one training recording
CORPUS = Path(__file__).with_name("third_test_corpus.json")
# The one ledger of this protocol is LEDGER + ".runs.jsonl", in the project's shared folder.
LEDGER = Path("/mnt/project-files/evaluation/third-test/third_test")
# Decided by hand from titles and composers, before any system was run.
TITLES = {30: "The Blue Danube", 87: "Ah, vous dirai-je, maman"}  # works in training
GROUPS = {
    "Bach, little preludes": (14, 23, 102, 117),
    "Bartok, For Children": (48, 63, 77, 82, 115, 137, 157),
    "Beyer": (123, 135, 146, 158),
    "BH, chord exercises": (106, 125),
    "Christmas carols": (98, 130, 147, 149, 151, 160),
    "Czerny, op. 821": (116, 131, 166, 171),
    "French children's pieces": (95, 109, 183),
    "Lemoine, op. 37": (42, 47, 51, 52, 64, 83, 90, 104),
    "Schumann, op. 68": (72, 84, 99, 118, 142),
    "Tchaikovsky, op. 39": (37, 85),
}


def melody(rows):
    """Every run of SHINGLE intervals between the top right-hand notes, onset by onset.

    Intervals, not pitches, so that a transposed copy is found too.
    """
    notes = group_onsets([(float(on), float(off), int(p), int(left))
                          for on, off, p, left, _ in rows if not left])
    top = [max(n[2] for n in g) for _, g in groupby(sorted(notes), key=lambda n: n[0])]
    steps = [b - a for a, b in zip(top, top[1:])]
    return {tuple(steps[i:i + SHINGLE]) for i in range(len(steps) - SHINGLE + 1)}


def shared(one, other):
    """Larger share of either melody that is found in the other."""
    return max(len(one & other)/len(one), len(one & other)/len(other)) if one and other else 0


def open_score(scores, entry):
    data = (scores/f"{entry['number']:04d}.mxl").read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"score {entry['number']} is not the listed file")
    return read(unpack(data))


def select(scores, index, training):
    """One row per score: its counts, or why it is left out."""
    known = [melody(rows) for rows in training]
    rows, kept = [], {}
    for entry in index:
        row = dict(number=entry["number"], path=entry["original_path"], sha256=entry["sha256"],
                   title=entry["title"], composer=entry["composer"])
        rows.append(row)
        try:
            notes = open_score(scores, entry)
        except Unreadable as error:
            row["refused"] = str(error)
            continue
        row.update(notes=len(notes), labels=sum(r[4] > 0 for r in notes))
        if row["labels"] < LABELS:
            row["refused"] = "too few labels"
            continue
        tune = melody(notes)
        most = max((shared(tune, k) for k in known), default=0)
        row["shared"] = round(most, 5)
        if most > SHARED:
            row["refused"] = "shares its melody with a training recording"
            continue
        if row["number"] in TITLES:
            row["refused"] = "work in training by title: " + TITLES[row["number"]]
            continue
        kept[row["number"]] = tune, row
    # Of copies of one work, only the one with the most labels stays.
    order = sorted(kept.values(), key=lambda v: (-v[1]["labels"], v[1]["number"]))
    for i, (tune, row) in enumerate(order):
        for other, first in order[:i]:
            if "refused" not in first and shared(tune, other) > SHARED:
                row["refused"] = f"shares its melody with score {first['number']}"
                break
    group = {n: name for name, numbers in GROUPS.items() for n in numbers}
    for row in rows:
        if "refused" not in row:
            row["group"] = group.get(row["number"], f"score {row['number']}")
    return rows


def pianovam_digest(root, works):
    """One hash over the PianoVAM files that training and the HMM read."""
    files = {f"{part}/{key}.tsv": digest(root/part/f"{key}.tsv")
             for key, entry in works.items() if entry["train"] and not key.startswith("fe")
             for part in ("TSV", "Fingering")}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def cases_of(scores, corpus):
    """Passages of the kept scores, and labels per score."""
    cases, totals = [], {}
    for entry in corpus:
        if "refused" in entry:
            continue
        rows = open_score(scores, entry)
        found = sum(r[4] > 0 for r in rows)
        if (len(rows), found) != (entry["notes"], entry["labels"]) or not entry["group"]:
            raise ValueError(f"score {entry['number']} does not match the corpus list")
        totals[entry["number"]] = found
        cases += [(entry["number"], *prepare(part)) for part in passages(rows)]
    return cases, totals


def count(systems, cases, totals, jobs):
    """Correct labels per score for each system; a failed passage has none correct."""
    outcomes = iter(run(systems, [(s, n) for s in systems for _, n, _ in cases], jobs))
    table = {}
    for name in systems:
        correct, failed = Counter(), Counter()
        for key, notes, targets in cases:
            fingers, failure, *_ = next(outcomes)
            if (failure is not None or len(fingers) != len(notes)
                    or not all(valid_finger(f, n[3]) for f, n in zip(fingers, notes))):
                failed[failure or "InvalidPrediction"] += 1
            else:
                correct[key] += sum(t is not None and f == t for f, t in zip(fingers, targets))
        table[name] = dict(correct={k: correct[k] for k in totals}, failed=dict(failed))
    return table


def summarize(table, totals, group):
    """Agreement and paired intervals over groups, weighting labels or groups equally."""
    names = sorted({group[k] for k in totals})
    labels = [sum(n for k, n in totals.items() if group[k] == g) for g in names]
    correct = {s: [sum(c for k, c in cell["correct"].items() if group[k] == g) for g in names]
               for s, cell in table.items()}
    result = dict(labels=sum(labels), scores=len(totals), groups=len(names), weighting={})
    for weighting in ("labels", "groups"):
        weight = labels if weighting == "labels" else [1]*len(names)
        value = {s: [c/n*w for c, n, w in zip(row, labels, weight)] for s, row in correct.items()}
        rows = {}
        for s, row in value.items():
            rows[s] = dict(agreement=sum(row)/sum(weight), failed=table[s]["failed"])
            if s != SYSTEM:
                rows[s].update(gain=(sum(value[SYSTEM]) - sum(row))/sum(weight),
                               gain_ci95=bootstrap(value[SYSTEM], row, weight),
                               groups_ahead=sum(a > b for a, b in zip(value[SYSTEM], row)))
        result["weighting"][weighting] = dict(
            systems=rows,
            ahead_of_others=min(r["gain_ci95"][0] for s, r in rows.items()
                                if s != SYSTEM and s not in OURS) > 0)
    result["ahead_of_others"] = all(w["ahead_of_others"] for w in result["weighting"].values())
    return result


def measure(args):
    """Hashes of everything that decides a score, apart from the pinned clones."""
    files = {k: getattr(args, k) for k in ("binary", "networks", "recurrent", "window", "rivals", "works")}
    files["labels"] = args.for_elise/"labels.json"
    files["networks_record"] = training_record.file(args.networks)
    result = {k: digest(v) for k, v in files.items()}
    result["pianovam"] = pianovam_digest(
        args.pianovam, json.loads(args.works.read_text(encoding="utf-8")))
    return result


def load_systems(args, hashes):
    """The ten systems, from files whose hashes were checked, and the training recordings."""
    works = json.loads(args.works.read_text(encoding="utf-8"))
    data = load_training(args.pianovam, args.for_elise, works)
    notes = training_record.notes({k: rows for k, (rows, _) in data.items()})
    for part in training_record.load(args.networks)["parts"]:
        if part["works_file"] != hashes["works"] or part["notes"] != notes:
            raise ValueError("the networks under test learned from other recordings")
    clones = {k: getattr(args, k).resolve() for k in ("chirality", "argnn")}
    for name, clone in clones.items():
        verify_clone(name, clone)
    tuned = pickle.loads(args.rivals.read_bytes())  # hash checked above
    segments = [s for rows, _ in data.values() for s in as_segments(rows)]
    binary, networks, recurrent, window = (
        getattr(args, k).resolve() for k in ("binary", "networks", "recurrent", "window"))
    return {
        SYSTEM: bcno(binary, "--history-model", networks),
        "BEM-1 + recurrent": bcno(binary, "--history-model", recurrent),
        "BEM-1": bcno(binary),
        "BEM-1 + window network, same data": bcno(binary, "--history-model", window),
        "HMM order 2, same data": chirality_hmm(clones["chirality"], 2, segments),
        "Parncutt rules, uniform": chirality_rules(clones["chirality"]),
        **{f"{kind}, published": retrain_ar.predictor(clones["argnn"], kind)
           for kind in ("ArLSTM", "ArGNN")},
        **{f"{kind}, fine-tuned on same data": retrain_ar.predictor(clones["argnn"], kind, tuned[kind])
           for kind in ("ArLSTM", "ArGNN")}}, data


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    step = p.add_subparsers(dest="step", required=True)
    one = step.add_parser("select")
    for name in ("scores", "pianovam", "for_elise", "works", "output"):
        one.add_argument(name, type=Path)
    two = step.add_parser("score")
    for name in ("scores", "binary", "networks", "recurrent", "window", "rivals", "chirality",
                 "argnn", "pianovam", "for_elise", "works", "output"):
        two.add_argument(name, type=Path)
    two.add_argument("--rehearse", action="store_true",
                     help="score training recordings instead, to test this code")
    two.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if SPENT and args.step == "score" and not args.rehearse:
        p.error("the test on printed fingering was scored on 2026-12-24 and is spent; "
                "only select and score --rehearse may run")
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("output exists or its directory does not")
    if args.step == "select":
        works = json.loads(args.works.read_text(encoding="utf-8"))
        data = load_training(args.pianovam, args.for_elise, works)
        index = json.loads((args.scores/"index.json").read_text(encoding="utf-8"))
        rows = select(args.scores, index, [rows for rows, _ in data.values()])
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(rows, f, indent=1, ensure_ascii=False)
        print(Counter(r.get("refused", "kept").split(" score ")[0] for r in rows))
        return

    commit = None if args.rehearse else source()  # so the corpus list is the committed one
    listed = CORPUS.read_bytes()
    corpus = json.loads(listed)
    hashes = measure(args)
    if not args.rehearse and hashes != corpus["models"]:
        raise ValueError("a model or training file is not the one fixed with the corpus")
    systems, data = load_systems(args, hashes)
    if args.rehearse:
        keys = sorted(data)[:3] + sorted(data)[-3:]
        cases = [(k, *prepare(next(passages(data[k][0])))) for k in keys]
        totals = {k: sum(t is not None for t in ts) for k, _, ts in cases}
        table = count(systems, cases, totals, args.jobs)
        result = summarize(table, totals, {k: k for k in keys})
    else:
        cases, totals = cases_of(args.scores, corpus["scores"])
        group = {e["number"]: e["group"] for e in corpus["scores"] if "refused" not in e}
        if measure(args) != hashes or CORPUS.read_bytes() != listed:
            raise ValueError("an input changed before the run")
        # From here on the test is spent. RunLog without a repeat refuses an existing ledger.
        with RunLog(LEDGER, commit=commit, sha256=hashes,
                    corpus=hashlib.sha256(listed).hexdigest()) as log:
            table = count(systems, cases, totals, args.jobs)
            log.add("counted", table=table)
            if measure(args) != hashes or CORPUS.read_bytes() != listed:
                raise ValueError("an input changed during the run, so its scores are invalid")
            result = summarize(table, totals, group)
            log.add("scored", result=result)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(protocol="printed-fingering-v1", rehearsal=args.rehearse, commit=commit,
                       sha256=hashes, corpus=hashlib.sha256(listed).hexdigest(),
                       external_commits={k: COMMITS[k] for k in ("chirality", "argnn")},
                       totals=totals, table=table, summary=result), f, indent=1)
    for weighting, w in result["weighting"].items():
        print(weighting, result["labels"], "ahead of others:", w["ahead_of_others"])
        for name, row in w["systems"].items():
            low, high = row.get("gain_ci95", (0, 0))
            print(f"  {name:40} {row['agreement']:.3f} {row.get('gain', 0):+.3f} "
                  f"({low:+.3f}, {high:+.3f}) failed={row['failed']}")


if __name__ == "__main__":
    main()
