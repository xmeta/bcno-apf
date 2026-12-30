"""Recall@k and MRR of the fingers each system ranks for a note (issue 393), on the notes of published.py.

    python evaluation/topk.py PIANOVAM labels.json works.json CV CACHE CANDIDATES ARGNN NAME... --save out.json

Arguments are those of published.py, and as there every system is given the labelled hands.

Ours rank the five fingers by the exact marginals of the CRF. The published networks have no
marginals, so two rankings are read from each, both labelled:

    beam   shares of the fingers among the sequences of the beam, weighted by their probability
           (the width of published.py). A finger in no sequence is not ranked: it is a miss at every
           k and adds nothing to the MRR. This approximates their marginals.
    step   their five probabilities at each note, given the fingers of the best sequence before it.
           Every finger is ranked, but this is not a marginal.

"top1" is the point prediction of each system, the one that published.py scores. It is not the same
kind of prediction on both sides: ours is the likeliest finger of each note by its own marginals (not
the likeliest sequence), a published network's is its finger in the best sequence of the beam. So
recall@1 is top1 for ours and may differ from it for theirs. Ties go to the lower finger.

The search upstream does not give out its scores. The sequences are scored again here and only their
order is checked against the order in which the search returned them. Unknown fingers are not counted.
Ranking hand and finger together (ten classes) is not done here: neither side has those probabilities.

For rankings of all five fingers (not "beam") the probabilities are also judged: "nll" is the mean of
minus the log probability of the finger (at least FLOOR), "brier" the multiclass Brier score (the
squared errors of the five probabilities summed, then averaged over notes: 0 to 2), "ece" the calibration error of the most probable finger over BINS equal bins, pooled
over all notes. Lower is better for all three. Ours are marginals and theirs "step" conditionals.
No set here has several accepted fingerings for a note, so only one is counted right.
All are development data; see published.py for how the labels differ.
"""
import argparse
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import external
import overall
import published

BEAM = 10
SEED = 42
METRICS = ("top1", "recall@1", "recall@2", "recall@3", "mrr", "nll", "brier")
BINS = 10
FLOOR = 1e-12


def checked(probability, size):
    """Probabilities of the five fingers of every note, or fail."""
    p = np.asarray(probability, float)
    if p.shape != (size, 5) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-3):
        raise ValueError("a system did not give the probabilities of five fingers to every note")
    return p


def count(rows, probability, partial=False, best=None):
    """[notes with a known finger, the sum over them of each of METRICS, then for each of BINS
    of the largest probability: notes, the sum of that probability, notes where its finger is right].

    With `partial` a finger of probability 0 is not ranked, and nll, brier and the bins stay 0. `best` are the fingers of the system's
    own prediction, by default the most probable ones."""
    p = checked(probability, len(rows))
    best = p.argmax(1) + 1 if best is None else np.abs(np.asarray(best))
    known = np.array([r[4] > 0 for r in rows], bool)
    truth = np.array([r[4] for r in rows], int)[known] - 1
    p, best = p[known], best[known]
    mine = p[np.arange(len(p)), truth][:, None]
    rank = 1 + (p > mine).sum(1) + ((p == mine) & (np.arange(5) < truth[:, None])).sum(1)
    listed = (mine[:, 0] > 0) if partial else np.ones(len(p), bool)
    nll = brier = 0.
    bins = np.zeros((3, BINS))
    if not partial:
        nll = -np.log(np.maximum(mine[:, 0], FLOOR)).sum()
        brier = ((p - np.eye(5)[truth])**2).sum()
        top = p.max(1)
        at = np.minimum((top*BINS).astype(int), BINS - 1)
        for row, value in enumerate((np.ones(len(p)), top, p.argmax(1) == truth)):
            bins[row] = np.bincount(at, value, BINS)
    return np.array([len(p), (best == truth + 1).sum(), *((listed & (rank <= k)).sum() for k in (1, 2, 3)),
                     (listed/rank).sum(), nll, brier, *bins.ravel()], float)


def calibration_error(total):
    """ECE of counts of count() summed over any works."""
    _, confidence, right = total[1 + len(METRICS):].reshape(3, BINS)
    return np.abs(right - confidence).sum()/total[0] if total[0] else float("nan")


def beam_probabilities(candidates, scores):
    """(notes, 5): the share of each finger among distinct sequences with these log probabilities."""
    distinct = dict(zip(map(tuple, candidates), scores))
    paths = np.array(list(distinct))
    weight = np.array(list(distinct.values()), float)
    weight = np.exp(weight - weight.max())
    weight /= weight.sum()
    return np.stack([weight @ (paths == f) for f in range(5)], 1)


def decode(model, x, graph, beam=BEAM):
    """The beam of the upstream decoder for one sequence, and both rankings read from it."""
    import torch
    length = torch.IntTensor([x.shape[1]])
    zero = torch.zeros_like(x)
    with torch.no_grad():
        candidates = model.decode_with_beam(x, zero, zero, length, graph, beam_k=beam)
        state = model.encoder(x=model.embedding(notes=x, onsets=zero, durations=zero, x_lengths=length),
                              x_lengths=length, edge_list=graph)
        paths = torch.tensor(candidates)
        first = torch.zeros(len(paths), 1, model.decoder.class_embedding.embedding_dim)
        previous = torch.cat((first, model.decoder.class_embedding(paths[:, :-1])), 1)
        # The decoder run along each sequence, as the search ran it note by note.
        out, _ = model.decoder.ar_lstm(torch.cat((state.expand(len(paths), -1, -1), previous), 2))
        logs = torch.log_softmax(model.decoder.FC(out), 2)
        scores = logs.gather(2, paths[:, :, None])[:, :, 0].double().sum(1).numpy()
    # The search returns them best first. A score that differs by less than their gaps goes unseen.
    if (np.diff(scores) > .01).any():
        raise ValueError("the sequences are not scored in the order of the upstream search")
    return dict(best=np.array(candidates[0]) + 1, beam=beam_probabilities(candidates, scores),
                step=logs[0].exp().numpy())


def rankings(models, rows, grouped, graphed):
    """decode() over a whole recording, each hand by itself, in the order of published.py."""
    import retrain_ar
    import torch
    notes = [(float(on), float(off), int(p), int(left)) for on, off, p, left, _ in rows]
    if grouped:
        notes = external.group_onsets(notes)
    found = dict(best=np.zeros(len(rows), int), beam=np.zeros((len(rows), 5)), step=np.zeros((len(rows), 5)))
    for hand in (0, 1):
        order = sorted((i for i, n in enumerate(notes) if n[3] == hand), key=lambda i: (notes[i][0], notes[i][2]))
        for at in range(0, len(order), retrain_ar.LONGEST):
            part = order[at:at + retrain_ar.LONGEST]
            x = torch.tensor([112 - notes[i][2] if hand else notes[i][2] for i in part]).float()[None, :, None]/127
            graph = retrain_ar.relations([notes[i][0] for i in part], len(part))[None] if graphed else None
            for key, value in decode(models[hand], x, graph).items():
                found[key][part] = value
    return found


def play_published(task):
    import retrain_ar
    import torch
    torch.set_num_threads(1)
    root, system, items = task
    kind = system.split()[0]
    models = [retrain_ar.network(root, kind, hand).eval() for hand in (0, 1)]
    for model in models:
        model.decoder.device = "cpu"  # upstream picks CUDA if it sees one, though the rest stays here
    result = []
    for data, group, rows in items:
        found = rankings(models, rows, system.endswith("30ms"), kind == "ArGNN")
        result.append((data, group, {f"{system} beam": count(rows, found["beam"], True, found["best"]),
                                     f"{system} step": count(rows, found["step"], False, found["best"])}))
    return result


def play(task):
    import joint_model
    import torch
    torch.set_num_threads(1)
    name, network, items, as_played = task
    model = joint_model.restore(network)
    return [(kind, group, {name: weight*count(rows, joint_model.predict(model, rows, overall.told(kind, as_played))[2])})
            for kind, group, rows, weight in items]


def same_denominators(tables, at=(0,)):
    """Fail unless every system has the same counts `at` for each of the same works.

    These are numbers of notes (or passages): the notes themselves are not compared."""
    found = [{k: {g: [float(v[i]) for i in at] for g, v in groups.items()} for k, groups in t.items()} for t in tables.values()]
    for one, name in zip(found[1:], list(tables)[1:]):
        if one.keys() != found[0].keys() or any(
                one[k].keys() != found[0][k].keys()
                or not np.allclose([one[k][g] for g in one[k]], [found[0][k][g] for g in one[k]]) for k in one):
            raise ValueError(f"{name} was not counted on the notes of {next(iter(tables))}")


def made_by(options):
    """The code, inputs and settings behind a saved file."""
    here = Path(__file__).resolve().parent
    git = subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True)
    changed = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", "."],
                             capture_output=True, text=True)
    return dict(
        commit=git.stdout.strip() or None, changed=bool(changed.stdout.strip()) if git.returncode == 0 else None,
        code={f.name: external.digest(f) for f in sorted(here.glob("*.py"))},
        labels=external.digest(options.labels), works=external.digest(options.works),
        unrecorded=options.unrecorded, as_played=options.as_played,
        bootstrap=dict(draws=overall.DRAWS, seed=SEED, unit="work or group", interval="2.5 to 97.5 percentile"))


def as_counts(table, at):
    """A table of count() with one metric, as overall.summarize reads them."""
    return {kind: {g: np.array([v[0], v[0], v[0], v[at]]) for g, v in groups.items()} for kind, groups in table.items()}


def report(tables, ours):
    """Lines of every metric: the rate of every system, then the leads of ours over each of the others."""
    others = [n for n in tables if n not in ours]
    for at, metric in enumerate(METRICS, 1):
        said = set()
        judged = metric not in ("nll", "brier")  # a beam ranking has no probabilities to judge
        for base in (n for n in others if judged or not n.endswith(" beam")):
            names = [base, *ours]
            found = overall.summarize({n: as_counts(tables[n], at) for n in names}, np.random.default_rng(SEED))
            for what, kind, name, rate, low, high in found:
                if what != "hand and finger":
                    continue
                value = f"{rate:.4f}"
                if (kind, name) not in said:
                    said.add((kind, name))
                    yield f"{metric:9} {kind:17} {value}  {name}"
                if name != base:
                    better = "" if judged else f" (lower is better: below 0, {name} is better)"
                    yield f"{metric:9} {kind:17} lead {low:+.4f} to {high:+.4f}  {name} over {base}{better}"
    for name, table in tables.items():
        if not name.endswith(" beam"):
            for kind, groups in table.items():
                error = calibration_error(sum(groups.values()))
                yield f"{'ece':9} {kind:17} {error:.4f}  {name} (lower is better)"


def main():
    import joint_model
    import motion_model
    import score_hands
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "labels", "works", "cv", "cache", "candidates", "argnn"):
        p.add_argument(name, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--save", type=Path, required=True, help="the counts of every work and what made them")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--as-played", action="store_true", help="as for overall.py")
    p.add_argument("--unrecorded", action="store_true", help="accept runs that did not record their networks")
    options = p.parse_args()
    if len(set(options.names)) != len(options.names):
        p.error("a run is named twice; its counts would be added up")
    options.argnn = options.argnn.resolve()
    external.verify_clone("argnn", options.argnn)
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = joint_model.load(options.pianovam, options.labels, works)
    held = joint_model.folds(works)
    cache = motion_model.digest(motion_model.manifest(options.cache))
    candidates = score_hands.digest_files(options.candidates)
    _, mosa = joint_model.mosa(options.cache, options, works)
    mosa = [joint_model.apart(mosa, i) for i in range(len(held))]
    for name in options.names:
        with np.load(options.cv/f"{name}.npz") as saved:
            overall.check(name, saved, data, works, held, options.cv, cache, candidates, mosa, options.unrecorded)
    others = [o for o in overall.recordings(options, works, data, held) if o[0] != "MOSA"]
    tables = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(1 + len(METRICS) + 3*BINS))))
    with ProcessPoolExecutor(options.jobs) as pool:
        def add(found, what):
            for part in found:
                for kind, group, counts in part:
                    for system, value in counts.items():
                        tables[system][kind][group] += value
            print(f"played: {what}", file=sys.stderr, flush=True)
        for name in options.names:
            mine = defaultdict(list)
            for kind, group, rows, fold in others:
                for i, weight in overall.played_by(fold, len(held)):
                    mine[i].append((kind, group, rows, weight))
            add(pool.map(play, [(name, options.cv/f"{name}.{i}.pt", mine[i][j::8], options.as_played)
                                for i in range(len(held)) for j in range(8)]), name)
        items = [(kind, group, rows) for kind, group, rows, _ in others]
        for system in published.PUBLISHED:
            add(pool.map(play_published, [(options.argnn, system, items[i::32]) for i in range(32)]), system)
    same_denominators(tables)
    options.save.write_text(json.dumps(dict(
        made_by=made_by(options), metrics=["notes", *METRICS], then="notes, confidence and right of each of the bins", bins=BINS, beam=BEAM, mode=overall.mode(options.as_played), cache=cache,
        candidates=candidates, clone=external.COMMITS["argnn"], weights=external.CHECKPOINTS,
        networks={f"{n}.{i}": external.digest(options.cv/f"{n}.{i}.pt")
                  for n in options.names for i in range(len(held))},
        counts={s: {k: {g: v.tolist() for g, v in groups.items()} for k, groups in t.items()}
                for s, t in tables.items()}), indent=1), encoding="utf-8")
    for kind, groups in tables[options.names[0]].items():
        print(f"{kind}: {len(groups)} works or groups, {sum(v[0] for v in groups.values()):.0f} notes with a finger")
    print(overall.mode(options.as_played))
    for line in report(tables, options.names):
        print(line)


if __name__ == "__main__":
    main()
