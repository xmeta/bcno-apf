"""BEM-1 with several thumb-pass weights, scored on the printed fingering of the PDMX scores.

    python evaluation/thumb_weight.py SCORES BINARY OUT.json [--thumb 3 1] [--jobs 4]

SCORES is either the extracted PDMX release (the `path` of each score in
third_test_corpus.json, such as mxl/15/6/Qm....mxl) or a folder of NNNN.mxl as third_test.py
reads it. Only the scores that the corpus list keeps are read, each checked against its
SHA-256, its note count and its label count.

Every weight is the default weight vector of src/bem.rs with only the thumb-pass entry (the
fourth) changed, given to the binary with --weights. The hand is the staff, as in the third
test: the upper staff right. Scores are cut into the passages of the third test and a failed
passage has no label correct. The first weight is the baseline; for each other weight the
report has the gain over it and a 95% interval from 10000 paired resamples of the groups of
third_test_corpus.json (seed 42), weighting labels or groups equally, how many labels got
another finger, and apart from those how many were predicted by only one of the two (a passage
that failed with one weight). The output also holds each weight vector given to the binary and
the commit of this code.

The third test is spent, so these are figures for development, not a held-out result. The
scores stay outside the repository.
"""
import argparse
import hashlib
import json
import multiprocessing
import re
import subprocess
import tempfile
from collections import Counter
from itertools import groupby
from pathlib import Path

from external import bcno, bootstrap, run, valid_finger
from scores import read, unpack

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT/"third_test_corpus.json"
PASSAGE = 300  # notes, as second_test.PASSAGE
THUMB = 3  # index of the thumb-pass weight in bem::Features


def default_weights(source=ROOT.parent/"src"/"bem.rs"):
    found = re.search(r"pub const DEFAULT: Features = \[([^\]]+)\];", source.read_text(encoding="utf-8"))
    if not found:
        raise ValueError("default weights not found in src/bem.rs")
    return [int(v) for v in found.group(1).split(",")]


def weights_text(base, thumb):
    values = list(base)
    values[THUMB] = thumb
    return "BEM-1-semitone-v2 " + " ".join(map(str, values)) + "\n"


def passages(rows):
    """As second_test.passages: cut at onsets into passages of about PASSAGE notes."""
    part = []
    for _, group in groupby(rows, key=lambda r: r[0]):
        if len(part) >= PASSAGE:
            yield part
            part = []
        part += group
    yield part


def prepare(rows):
    """As second_test.prepare: note rows and signed labels, None without a label."""
    return ([(round(float(on), 6), round(float(off), 6), int(p), int(left))
             for on, off, p, left, _ in rows],
            [int(-f if left else f) or None for *_, left, f in rows])


def locate(scores, entry):
    for path in (scores/entry["path"], scores/f"{entry['number']:04d}.mxl"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"score {entry['number']}: neither {entry['path']} nor "
                            f"{entry['number']:04d}.mxl under {scores}")


def cases_of(scores, corpus):
    """Passages (score, notes, targets) of the kept scores, labels and group per score."""
    cases, totals, group = [], {}, {}
    for entry in corpus:
        if "refused" in entry:
            continue
        data = locate(scores, entry).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"score {entry['number']} is not the listed file")
        rows = read(unpack(data))
        found = sum(r[4] > 0 for r in rows)
        if (len(rows), found) != (entry["notes"], entry["labels"]) or not entry.get("group"):
            raise ValueError(f"score {entry['number']} does not match the corpus list")
        totals[entry["number"]], group[entry["number"]] = found, entry["group"]
        cases += [(entry["number"], *prepare(part)) for part in passages(rows)]
    if not totals:
        raise ValueError("the corpus list keeps no score")
    return cases, totals, group


def count(systems, cases, totals, jobs):
    """Correct labels per score, failures, and the predicted labels of each system."""
    outcomes = iter(run(systems, [(s, n) for s in systems for _, n, _ in cases], jobs))
    table, labels = {}, {}
    for name in systems:
        correct, failed, picked = Counter(), Counter(), []
        for key, notes, targets in cases:
            fingers, failure, *_ = next(outcomes)
            ok = (failure is None and len(fingers) == len(notes)
                  and all(valid_finger(f, n[3]) for f, n in zip(fingers, notes)))
            if ok:
                correct[key] += sum(t is not None and f == t for f, t in zip(fingers, targets))
                picked += [f for f, t in zip(fingers, targets) if t is not None]
            else:
                failed[failure or "InvalidPrediction"] += 1
                picked += [None for t in targets if t is not None]
        table[name] = dict(correct={k: correct[k] for k in totals}, failed=dict(failed))
        labels[name] = picked
    return table, labels


def summarize(table, labels, totals, group, base):
    names = sorted(set(group.values()))
    size = [sum(n for k, n in totals.items() if group[k] == g) for g in names]
    per = {s: [sum(c for k, c in cell["correct"].items() if group[k] == g) for g in names]
           for s, cell in table.items()}
    result = dict(labels=sum(size), scores=len(totals), groups=len(names), baseline=base, weighting={})
    for weighting in ("labels", "groups"):
        weight = size if weighting == "labels" else [1]*len(names)
        value = {s: [c/n*w for c, n, w in zip(row, size, weight)] for s, row in per.items()}
        rows = {}
        for s, row in value.items():
            rows[s] = dict(agreement=sum(row)/sum(weight), failed=table[s]["failed"])
            if s != base:
                rows[s].update(gain=(sum(row) - sum(value[base]))/sum(weight),
                               gain_ci95=bootstrap(row, value[base], weight),
                               groups_ahead=sum(a > b for a, b in zip(row, value[base])),
                               groups_behind=sum(a < b for a, b in zip(row, value[base])))
        result["weighting"][weighting] = rows
    result["changed_labels"] = {s: changed(labels[s], labels[base]) for s in labels if s != base}
    return result


def changed(labels, base):
    """Labels given another finger by both, and labels that only one of the two predicted."""
    pairs = list(zip(labels, base))
    return dict(finger=sum(a is not None and b is not None and a != b for a, b in pairs),
                failed_in_one=sum((a is None) != (b is None) for a, b in pairs))


def source_commit():
    """The commit of the evaluation code, with whether the work tree differs from it, or None."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=ROOT.parent,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return dict(commit=head, modified=bool(dirty))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--thumb", type=int, nargs="+", default=[3, 1])
    p.add_argument("--jobs", type=int, default=4, help="1 where there is no fork, as on Windows")
    args = p.parse_args()
    if "fork" not in multiprocessing.get_all_start_methods():
        args.jobs = 1  # external.run forks its workers; Windows has no fork
    if len(set(args.thumb)) != len(args.thumb) or not all(0 <= w <= 1000 for w in args.thumb):
        p.error("--thumb takes distinct weights from 0 to 1000")
    if args.output.exists() or not args.output.parent.is_dir():
        p.error("output exists or its directory does not")
    listed = CORPUS.read_bytes()
    cases, totals, group = cases_of(args.scores, json.loads(listed)["scores"])
    base = default_weights()
    binary = args.binary.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        systems, vectors = {}, {}
        for w in args.thumb:
            path = Path(tmp)/f"thumb{w}.txt"
            path.write_text(weights_text(base, w), encoding="utf-8")
            systems[f"thumb {w}"] = bcno(binary, "--weights", path)
            vectors[f"thumb {w}"] = [int(v) for v in weights_text(base, w).split()[1:]]
        table, labels = count(systems, cases, totals, args.jobs)
    result = summarize(table, labels, totals, group, f"thumb {args.thumb[0]}")
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(protocol="thumb-weight-printed-v1", default_weights=base, weights=vectors,
                       source=source_commit(),
                       script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       corpus=hashlib.sha256(listed).hexdigest(),
                       binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                       totals=totals, table=table, summary=result), f, indent=1)
    print(f"{result['labels']} labels, {result['scores']} scores, {result['groups']} groups")
    for weighting, rows in result["weighting"].items():
        print(weighting)
        for name, row in rows.items():
            low, high = row.get("gain_ci95", (0, 0))
            print(f"  {name:10} {row['agreement']:.4f} {row.get('gain', 0):+.4f} "
                  f"({low:+.4f}, {high:+.4f}) failed={row['failed']}")
    print("changed labels:", result["changed_labels"])


if __name__ == "__main__":
    main()
