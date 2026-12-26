"""PianoVAM checks behind history.md: BEM-1 weights, labels and the work manifest.

refit   Nested search on training recordings. For each outer fold, coordinate
        search over the nine BEM-1 weights is scored on inner folds, then the
        chosen and default weights are scored once on the outer fold.
labels  Agreement of automatic with human labels. No system is scored.
works   Pitch sequences shared by each pair of training recordings, to compare
        with the work manifest.
"""
import argparse
import itertools
import json
import random
import tempfile
from multiprocessing import get_context
from pathlib import Path

from external import attempt, bcno, bootstrap, check_audit, digest, load, to_notes
from history_cv import FOLDS, MIN_NOTES, WINDOWS, load_works, split, train, window_id
from pianovam import align, labelled_segments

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
    index, held, data, works, binary = task
    rng = random.Random(100 + index)
    rest = [k for k in sorted(data) if k not in held]
    inner_folds = split({k: works[k] for k in rest}, INNER_FOLDS, seed=100 + index)
    with tempfile.TemporaryDirectory() as tmp:
        root, record = Path(tmp), {}

        def windows(keys, count, label, seed):
            fitting = [s for k in rest if k not in keys for s in data[k]]
            (root/label).mkdir()
            model = train(binary, fitting, root/label)
            picker, out = random.Random(seed), []
            predict = bcno(binary, "--weights", root/"weights", "--history-model", model)
            for key in keys:
                long = [s for s in data[key] if len(s) >= MIN_NOTES]
                for segment in picker.sample(long, min(count, len(long))):
                    out.append((predict, key, segment))
            record[label] = dict(model_sha256=digest(model),
                                 windows=[window_id(s) for _, _, s in out])
            return out

        def correct(cases, weights):
            """Recording to [labels, correct]."""
            (root/"weights").write_text("BEM-1-semitone-v2 " + " ".join(map(str, weights)) + "\n")
            per = {}
            for predict, key, segment in cases:
                found, failure, _, _ = attempt(predict, to_notes(segment))
                if failure:
                    raise ValueError(f"prediction failed: {failure}")
                cell = per.setdefault(key, [0, 0])
                cell[0] += len(segment)
                cell[1] += sum(p == label for p, (_, label) in zip(found, segment))
            return per

        def accuracy(cases, weights):
            per = correct(cases, weights).values()
            return sum(c for _, c in per) / sum(n for n, _ in per)

        inner = [case for j, keys in enumerate(inner_folds) for case in
                 windows(keys, INNER_WINDOWS, f"inner{j}", 7 + j)]
        weights, first, best = search(lambda w: accuracy(inner, w), rng)
        outer = windows(held, WINDOWS, "outer", index)
        return dict(recordings={k: works[k] for k in sorted(held)},
                    inner_folds=inner_folds, weights=weights, inner_default=first,
                    inner_refit=best, default=correct(outer, DEFAULT),
                    refit=correct(outer, weights), inputs=record)


def refit(root, audit, manifest, binary):
    data = {key: list(labelled_segments(align(notes, auto)))
            for key, notes, auto, _ in load(root, audit, "train")}
    works = load_works(root, audit, manifest, data)
    tasks = [(i, held, data, works, binary) for i, held in enumerate(split(works))]
    with get_context("fork").Pool(FOLDS) as pool:
        folds = pool.map(refit_fold, tasks, chunksize=1)
    old = {k: v for f in folds for k, v in f["default"].items()}
    new = {k: v for f in folds for k, v in f["refit"].items()}
    pieces = sorted({works[k] for k in old})
    labels, a, b = ([sum(t[k][i] for k in t if works[k] == g) for g in pieces] for t, i in ((old, 0), (old, 1), (new, 1)))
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


def shared_sequences(pitches, works, length=8, distinct=5):
    """Overlap of pitch sequences for every pair of recordings, largest first.

    Each row: share of the smaller set, its size, same work or not, recordings.
    Sequences with few distinct pitches, such as trills, are ignored.
    """
    sets = {}
    for key, row in pitches.items():
        grams = (tuple(row[i:i + length]) for i in range(len(row) - length + 1))
        sets[key] = {g for g in grams if len(set(g)) >= distinct}
    rows = []
    for a, b in itertools.combinations(sorted(sets), 2):
        size = min(len(sets[a]), len(sets[b]))
        rows.append((len(sets[a] & sets[b]) / max(1, size), size, works[a] == works[b], a, b))
    return sorted(rows, reverse=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=("refit", "labels", "works"))
    p.add_argument("root", type=Path)
    p.add_argument("audit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, help="required for refit")
    p.add_argument("--works", type=Path, help="private work manifest, required except for labels")
    args = p.parse_args()
    before = digest(args.audit)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    check_audit(args.root, audit)
    result = dict(protocol=f"pianovam-history-{args.check}-v4", audit_sha256=before)
    if args.check == "refit":
        if not args.binary or not args.works:
            p.error("refit needs --binary and --works")
        binary = args.binary.resolve()
        result.update(binary_sha256=digest(binary), works_sha256=digest(args.works))
        result.update(refit(args.root, audit, args.works, binary))
        if (digest(binary), digest(args.works)) != (result["binary_sha256"], result["works_sha256"]):
            raise ValueError("binary or work manifest changed during the run")
    elif args.check == "works":
        if not args.works:
            p.error("works needs --works")
        pitches = {key: [k[3] for k, _ in sorted(notes, key=lambda n: n[0])]
                   for key, notes, _, _ in load(args.root, audit, "train")}
        manifest = digest(args.works)
        works = load_works(args.root, audit, args.works, pitches)
        rows = shared_sequences(pitches, works)
        if digest(args.works) != manifest:
            raise ValueError("work manifest changed during the run")
        result.update(works_sha256=manifest, pairs=rows, summary={
            label: dict(pairs=len(part), sharing_none=sum(r[0] == 0 for r in part),
                        no_sequences=sum(r[1] == 0 for r in part),
                        largest_share=max(r[0] for r in part))
            for label, part in (("same work", [r for r in rows if r[2]]),
                                ("different works", [r for r in rows if not r[2]]))})
    else:
        rows = labels(args.root, audit)
        result.update(recordings=rows, total={k: sum(r[k] for r in rows.values())
                                              for k in ("human", "both", "equal", "same_hand")})
    if digest(args.audit) != before:
        raise ValueError("audit changed during the run")
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ("folds", "recordings", "pairs")}, indent=2))


if __name__ == "__main__":
    main()
