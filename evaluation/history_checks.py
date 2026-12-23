"""Two PianoVAM checks behind history.md: refitting the BEM-1 weights, and labels.

refit   Nested search on training recordings. For each outer fold, coordinate
        search over the nine BEM-1 weights is scored on inner folds, then the
        chosen and default weights are scored once on the outer fold.
labels  Agreement of automatic with human labels. No system is scored.
"""
import argparse
import json
import random
import re
import subprocess
import tempfile
from multiprocessing import get_context
from pathlib import Path

from external import bootstrap, check_audit, digest, load, name, to_notes
from history_cv import FOLDS, MIN_NOTES, WINDOWS, split, train
from pianovam import align, labelled_segments
from predict import score

DEFAULT = (2, 2, 16, 3, 5, 12, 6, 2, 10)
INNER_FOLDS, INNER_WINDOWS, ROUNDS, MIN_GAIN = 3, 5, 2, .001


def moves(weights):
    """Halve or double all weights; drop, halve or double each one."""
    for factor in (.5, 2):
        yield tuple(max(1, round(w * factor)) if w else 0 for w in weights)
    for i in range(len(weights)):
        for factor in (0, .5, 2):
            yield tuple(round(w * factor) if i == j else w for j, w in enumerate(weights))


def search(evaluate, rng, weights=DEFAULT):
    """Greedy coordinate search; returns weights, first score and best score."""
    first = best = evaluate(weights)
    for _ in range(ROUNDS):
        order = list(range(len(list(moves(weights)))))
        rng.shuffle(order)
        for i in order:
            candidate = list(moves(weights))[i]
            if candidate == weights or not any(candidate) or max(candidate) > 1000:
                continue
            value = evaluate(candidate)
            if value > best + MIN_GAIN:
                weights, best = candidate, value
    return weights, first, best


def refit_fold(task):
    index, held, data, binary = task
    rng = random.Random(100 + index)
    rest = [k for k in sorted(data) if k not in held]
    rng.shuffle(rest)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def windows(keys, count, label, seed):
            fitting = [s for k in rest if k not in keys for s in data[k]]
            (root/label).mkdir()
            model = train(binary, fitting, root/label)
            picker, out = random.Random(seed), []
            for key in keys:
                long = [s for s in data[key] if len(s) >= MIN_NOTES]
                for segment in picker.sample(long, min(count, len(long))):
                    path = root/f"{label}-{len(out)}.xml"
                    path.write_bytes(score([
                        (str(i), round(on, 6), round(off, 6), name(m), str(h))
                        for i, (on, off, m, h) in enumerate(to_notes(segment))]))
                    out.append((path, model, key, [abs(v) for _, v in segment]))
            return out

        def correct(cases, weights):
            """Recording to [labels, correct]."""
            (root/"weights").write_text("BEM-1-semitone-v2 " + " ".join(map(str, weights)) + "\n")
            per = {}
            for path, model, key, labels in cases:
                out = root/"out.xml"
                subprocess.run([binary, path, out, "--weights", root/"weights",
                                "--history-model", model], check=True, capture_output=True)
                found = [int(v) for v in re.findall(r"<fingering>(\d)<", out.read_text())]
                out.unlink()
                if len(found) != len(labels):
                    raise ValueError("invalid prediction")
                cell = per.setdefault(key, [0, 0])
                cell[0] += len(labels)
                cell[1] += sum(a == b for a, b in zip(found, labels))
            return per

        def accuracy(cases, weights):
            per = correct(cases, weights).values()
            return sum(c for _, c in per) / sum(n for n, _ in per)

        inner = [case for j in range(INNER_FOLDS) for case in
                 windows(rest[j::INNER_FOLDS], INNER_WINDOWS, f"inner{j}", 7 + j)]
        weights, first, best = search(lambda w: accuracy(inner, w), rng)
        outer = windows(held, WINDOWS, "outer", index)
        return dict(recordings=sorted(held), weights=weights, inner_default=first,
                    inner_refit=best, default=correct(outer, DEFAULT),
                    refit=correct(outer, weights))


def refit(root, audit, binary):
    data = {key: list(labelled_segments(align(notes, auto)))
            for key, notes, auto, _ in load(root, audit, "train")}
    tasks = [(i, held, data, binary) for i, held in enumerate(split(data))]
    with get_context("fork").Pool(FOLDS) as pool:
        folds = pool.map(refit_fold, tasks, chunksize=1)
    old = {k: v for f in folds for k, v in f["default"].items()}
    new = {k: v for f in folds for k, v in f["refit"].items()}
    keys = sorted(old)
    labels, a, b = ([t[k][i] for k in keys] for t, i in ((old, 0), (old, 1), (new, 1)))
    return dict(labels=sum(labels), default=sum(a) / sum(labels), refit=sum(b) / sum(labels),
                gain_ci95=bootstrap(b, a, labels), ahead=sum(y > x for x, y in zip(a, b)),
                behind=sum(y < x for x, y in zip(a, b)), folds=folds)


def compare_labels(rows):
    """Counts for (human, automatic or None) pairs of signed fingers."""
    rows = [(h, a) for h, a in rows if h is not None]
    both = [(h, a) for h, a in rows if a is not None]
    return dict(human=len(rows), both=len(both), equal=sum(h == a for h, a in both),
                same_hand=sum((h > 0) == (a > 0) for h, a in both))


def labels(root, audit):
    return {key: compare_labels((v, dict(auto).get(k)) for k, v in human)
            for key, _, auto, human in load(root, audit, "human")}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=("refit", "labels"))
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, help="required for refit")
    args = p.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    result = dict(protocol=f"pianovam-history-{args.check}-v1", audit_sha256=digest(args.audit))
    if args.check == "refit":
        if not args.binary:
            p.error("refit needs --binary")
        binary = args.binary.resolve()
        result.update(binary_sha256=digest(binary), **refit(args.root, audit, binary))
        if digest(binary) != result["binary_sha256"]:
            raise ValueError("binary changed during the run")
    else:
        rows = labels(args.root, audit)
        result.update(recordings=rows, total={k: sum(r[k] for r in rows.values())
                                              for k in ("human", "both", "equal", "same_hand")})
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ("folds", "recordings")}, indent=2))


if __name__ == "__main__":
    main()
