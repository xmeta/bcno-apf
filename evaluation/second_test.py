"""Second final comparison: human labels and four pianists never used before.

The rules are in second_test.md. --rehearse scores training material instead, to test
this code; its numbers mean nothing.

The test was scored once, on 2026-12-23, and its material is spent. The final scoring
is therefore refused: a repeat could no longer be told apart from a second try. The code
that scored it is kept below, as it ran, for the record.
"""
import argparse
import json
import pickle
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from itertools import groupby
from pathlib import Path

import retrain_ar
from external import (COMMITS, bcno, bootstrap, chirality_hmm, chirality_rules, digest,
                      group_onsets, load, run, to_notes, valid_finger, verify_clone)
from final_test import RunLog, source
from pianovam import audit, labelled_segments, verify_upstream
from pianovam_human import windows
from recurrent_model import load as load_training

SYSTEM = "BEM-1 + recurrent"
SPENT = True  # scored at commit e70c23d; see second_test.md
HELD = (6, 12, 13, 14)  # FurElise pianists, drawn by random.Random(0).sample(range(15), 4)
SCALES = "fe046"  # scales also occur in training
PASSAGE = 300  # notes


def as_segments(rows):
    """Complete-label windows, the only form the HMM and window network train on."""
    aligned = [((Decimal(str(round(on, 6))), Decimal(str(round(off, 6))),
                 Decimal(str(round(off, 6))), int(p), 64), int(-f if left else f) or None)
               for on, off, p, left, f in rows]
    return [s for s in labelled_segments(aligned) if len(s) > 1]


def passages(rows):
    """Cut rows at onsets into passages of about PASSAGE notes: (notes, signed labels)."""
    part = []
    for _, group in groupby(rows, key=lambda r: r[0]):
        if len(part) >= PASSAGE:
            yield part
            part = []
        part += group
    yield part


def prepare(rows):
    """External note rows and labels, where None marks a note without a label."""
    return ([(round(float(on), 6), round(float(off), 6), int(p), int(left))
             for on, off, p, left, _ in rows],
            [int(-f if left else f) or None for *_, left, f in rows])


def human_cases(root, report):
    cases, totals = [], {}
    for key, notes, auto, human in load(root, report, "human"):
        totals[key] = sum(v is not None for _, v in human)
        cases += [(key, to_notes(s), t) for s, t in windows(notes, auto, human)]
    return cases, totals


def derived_cases(for_elise):
    """Passages of the held-out pianists, and labels per piece."""
    labels = json.loads((for_elise/"labels.json").read_text(encoding="utf-8"))
    pianist = {f"{r['piece_id']:03d}": r["subject_id"]
               for r in json.loads((for_elise/"metadata.json").read_text(encoding="utf-8"))}
    cases = [("fe" + k, *prepare(part)) for k in sorted(labels)
             if pianist[k] in HELD and "fe" + k != SCALES for part in passages(labels[k])]
    totals = Counter()
    for key, _, targets in cases:
        totals[key] += sum(t is not None for t in targets)
    return cases, dict(totals), {"fe" + k: v for k, v in pianist.items()}


def check_separation(works, human, held, cases_held):
    """No tested recording, piece or work, and no held-out pianist, was trained on."""
    trained = {k: v["work"] for k, v in works.items() if v["train"]}
    if set(trained) & (set(human) | set(cases_held)):
        raise ValueError("a test recording was used in training")
    if any(held.get(k) in HELD for k in trained):
        raise ValueError("a held-out pianist was used in training")
    tested = {works[k]["work"] for k in (*human, *cases_held)}
    if tested & set(trained.values()):
        raise ValueError("a tested work was used in training")


def score(systems, cases, totals, jobs):
    """Correct labels per recording for each system, with failures counted as wrong."""
    result = {}
    for treatment, change in (("raw", list), ("grouped_30ms", group_onsets)):
        notes = [change(n) for _, n, _ in cases]
        outcomes = iter(run(systems, [(s, n) for s in systems for n in notes], jobs))
        table = {}
        for name in systems:
            correct, failed = Counter(), Counter()
            for (key, _, targets), sent in zip(cases, notes):
                fingers, failure, *_ = next(outcomes)
                if (failure is not None or len(fingers) != len(sent)
                        or not all(valid_finger(f, n[3]) for f, n in zip(fingers, sent))):
                    failed[failure or "InvalidPrediction"] += 1
                else:
                    correct[key] += sum(t is not None and f == t
                                        for f, t in zip(fingers, targets))
            table[name] = dict(correct={k: correct[k] for k in sorted(totals)},
                               failed=dict(failed))
        result[treatment] = table
    return result


def summarize(tables, totals, pianist=None):
    """Agreement, paired intervals over recordings, and agreement for each pianist."""
    keys = sorted(totals)
    labels = [totals[k] for k in keys]
    result = {}
    for treatment, table in tables.items():
        mine = [table[SYSTEM]["correct"][k] for k in keys]
        rows = {}
        for name, cell in table.items():
            other = [cell["correct"][k] for k in keys]
            rows[name] = dict(agreement=sum(other)/sum(labels), failed=cell["failed"])
            if name != SYSTEM:
                rows[name].update(gain=(sum(mine) - sum(other))/sum(labels),
                                  gain_ci95=bootstrap(mine, other, labels),
                                  recordings_ahead=sum(a > b for a, b in zip(mine, other)))
            if pianist:
                rows[name]["by_pianist"] = {
                    p: sum(cell["correct"][k] for k in keys if pianist[k] == p)
                    / sum(totals[k] for k in keys if pianist[k] == p)
                    for p in sorted({pianist[k] for k in keys})}
        rivals = [r["gain_ci95"][0] for n, r in rows.items() if n != SYSTEM]
        result[treatment] = dict(systems=rows, labels=sum(labels), recordings=len(keys),
                                 ahead_of_all=min(rivals) > 0)
    return result


def fit_rivals(argnn, recordings, epochs):
    """Fine-tuned weights of both published networks, for the right and left hand."""
    tasks = [(argnn, kind, hand, recordings, epochs)
             for kind in ("ArLSTM", "ArGNN") for hand in (0, 1)]
    with ProcessPoolExecutor(4) as pool:
        a, b, c, d = pool.map(retrain_ar.fit, tasks)
    return {"ArLSTM": [a, b], "ArGNN": [c, d]}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "for_elise", "works", "binary", "recurrent", "window", "rivals",
                 "chirality", "argnn", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--fit", action="store_true",
                   help="write the window network and fine-tuned rivals, and stop")
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--repeat", metavar="REASON", help="rerun after a run that never scored")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if SPENT and not (args.fit or args.rehearse):
        p.error("the second final test was scored on 2026-12-23 and is spent; "
                "only --fit and --rehearse may run")
    works = json.loads(args.works.read_text(encoding="utf-8"))
    data = load_training(args.pianovam, args.for_elise, works)
    clones = {k: getattr(args, k).resolve() for k in ("chirality", "argnn")}
    for name, clone in clones.items():
        verify_clone(name, clone)
    recordings = [rows for rows, _ in data.values()]
    segments = [s for rows in recordings for s in as_segments(rows)]
    if args.fit:
        from window_model import dump, train
        if args.window.exists() or args.rivals.exists():
            p.error("model exists")
        args.window.write_text(dump(train(segments)))
        with args.rivals.open("xb") as f:
            pickle.dump(fit_rivals(clones["argnn"], recordings, retrain_ar.EPOCHS), f)
        return
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("output exists or its directory does not")
    inputs = {k: getattr(args, k).resolve() for k in (
        "works", "binary", "recurrent", "window", "rivals")}
    inputs["labels"] = (args.for_elise/"labels.json").resolve()
    hashes = {k: digest(v) for k, v in inputs.items()}
    report = audit(args.pianovam)
    verify_upstream(args.pianovam, report)
    # Written by --fit from this machine's own training run.
    tuned = pickle.loads(args.rivals.read_bytes())
    binary = inputs["binary"]
    systems = {
        SYSTEM: bcno(binary, "--history-model", inputs["recurrent"]),
        "BEM-1": bcno(binary),
        "BEM-1 + window network, same data": bcno(binary, "--history-model", inputs["window"]),
        "HMM order 2, same data": chirality_hmm(clones["chirality"], 2, segments),
        "Parncutt rules, uniform": chirality_rules(clones["chirality"]),
        **{f"{kind}, published": retrain_ar.predictor(clones["argnn"], kind)
           for kind in ("ArLSTM", "ArGNN")},
        **{f"{kind}, fine-tuned on same data": retrain_ar.predictor(clones["argnn"], kind, tuned[kind])
           for kind in ("ArLSTM", "ArGNN")}}
    commit = None if args.rehearse else source()
    human = [k for k in report["splits"] if report["splits"][k]["human"]]
    if args.rehearse:
        chosen = [k for k in sorted(data) if not k.startswith("fe")][:4], \
                 [k for k in sorted(data) if k.startswith("fe")][:4]
        tests = {}
        for name, keys in zip(("human", "pianists"), chosen):
            cases = [(k, *prepare(data[k][0][:PASSAGE])) for k in keys]
            tests[name] = cases, {k: sum(t is not None for t in ts) for k, _, ts in cases}, None
        results = {n: dict(tables=(t := score(systems, c, total, args.jobs)),
                           summary=summarize(t, total)) for n, (c, total, _) in tests.items()}
    else:
        with RunLog(inputs["works"], args.repeat, commit=commit, sha256=hashes) as log:
            cases, totals = human_cases(args.pianovam, report)
            held_cases, held_totals, pianist = derived_cases(args.for_elise)
            check_separation(works, human, pianist, held_totals)
            results = {}
            for name, c, total, who in (("human", cases, totals, None),
                                        ("pianists", held_cases, held_totals, pianist)):
                tables = score(systems, c, total, args.jobs)
                results[name] = dict(tables=tables, totals=total, summary=summarize(tables, total, who))
            log.add("scored", results=results)
            if {k: digest(v) for k, v in inputs.items()} != hashes:
                raise ValueError("an input changed during the run, so its scores are invalid")
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(protocol="second-final-v1", rehearsal=args.rehearse, commit=commit,
                       sha256=hashes, external_commits={k: COMMITS[k] for k in clones},
                       results=results), f, indent=2)
    for name, r in results.items():
        for treatment, s in r["summary"].items():
            print(name, treatment, s["labels"], "ahead of all:", s["ahead_of_all"])
            for system, row in s["systems"].items():
                low, high = row.get("gain_ci95", (0, 0))
                print(f"  {system:40} {row['agreement']:.3f} {row.get('gain', 0):+.3f} "
                      f"({low:+.3f}, {high:+.3f}) failed={row['failed']}")


if __name__ == "__main__":
    main()
