"""The K likeliest fingerings of short passages, ranked again by what a hand can hold (issue 393).

    python evaluation/rerank.py PIANOVAM labels.json works.json CV CACHE CANDIDATES NAME... --save out.json

Arguments and notes are those of overall.py, and every network is given the labelled hands.

Each hand's notes are cut into passages of CHUNK notes (a hand of a single note has no scores and is
left out, as are moves from one passage to the next). For each passage the K likeliest finger
sequences under the CRF scores of the passage are listed (exactly, but without the transitions across
its ends). Of the first K, the one that breaks the fewest reaches of playable.py is taken (learned from
the FurElise training recordings of the fold), and among those the largest

    log probability - WEIGHT * distance the hand travels, in white keys

The limit is never traded for probability. Every K and WEIGHT is reported; none is chosen from the
results. A hand's place is the key of a note less one white key for each finger above the thumb,
averaged over an attack; it has moved when that place shifts by more than one white key. This is a
count on the keyboard, not an arm: muscle activity and work are not measured, and no joint is checked.

Beside these, two ways that start from the present prediction: "marginal" is the likeliest finger of
each note by its own marginals (as overall.py scores it), "marginal, reachable" is playable.decode
on the same marginals over the whole hand, which leaves them only where a reach would break. Leads
are over "marginal". Their passages are counted as the others, on the fingers they give.

Per setting: agreement with the known fingers, the share of passages with a sequence that breaks no
reach among the K (and of those taken that break one), the agreement of the closest of the K and the
share of passages found exactly among them (both need the labels, so they are ceilings, not results),
and moves and distance per 100 notes, beside those of the labels on passages whose fingers are all
known. All are development data.
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import external
import overall
import playable
import topk

CHUNK = 16
KS = (1, 2, 5, 10)
WEIGHTS = (0., .1, .3, 1.)
PRESENT, REPAIRED = (0, 0.), (0, 1.)  # no list: see above
WHITE = 23.5  # mm from one white key to the next: 22.5 and a gap of 1
PLACE = np.array([0, .5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 5.5, 6])  # of the pitch classes, in white keys
FIELDS = ("known", "right", "passages", "feasible", "taken broken", "closest", "labelled passages", "exact",
          "notes", "moves", "distance", "labelled notes", "own moves", "own distance", "label moves",
          "label distance")


def best(first, pair, triple, k):
    """The k highest scoring sequences of a second-order CRF, as (paths, scores), best first."""
    size = len(first)
    if size == 1:
        order = np.argsort(-first[0], kind="stable")[:k]
        return order[:, None], first[0][order]
    score = np.full((5, 5, k), -np.inf)
    score[..., 0] = first[0][:, None] + pair[1]
    back = []
    for t in range(2, size):
        grown = score[:, :, None, :] + triple[t][..., None]  # a, b, c, rank
        grown = grown.transpose(1, 2, 0, 3).reshape(5, 5, 5*k)
        order = np.argsort(-grown, axis=-1, kind="stable")[..., :k]
        score = np.take_along_axis(grown, order, -1) + pair[t][..., None]
        back.append(order)
    flat = score.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:k]
    order = order[np.isfinite(flat[order])]
    b, c, rank = np.unravel_index(order, score.shape)
    paths = [c, b]
    for table in reversed(back):
        a, rank = np.divmod(table[b, c, rank], k)
        b, c = a, b
        paths.append(b)
    return np.stack(paths[::-1], 1), flat[order]


def travel(on, key, finger):
    """Moves of the hand and the distance it travels in white keys, over notes in playing order."""
    at = key//12*7 + PLACE[key % 12] - finger
    _, attack = np.unique(on, return_inverse=True)
    place = np.bincount(attack, at)/np.bincount(attack)
    step = np.abs(np.diff(place))
    return int((step > 1 + 1e-9).sum()), float(step.sum())


def breaks(on, off, key, finger, allowed):
    return sum(not playable.fits(allowed, finger[j], finger[i], key[i] - key[j])
               for i, held in playable.together(on, off) for j in held)


def counted(on, off, key, truth, finger, moved, bad, hits, feasible, closest, exact):
    """The FIELDS of one passage for the fingers taken."""
    known = truth >= 0
    whole = bool(known.all())
    theirs = travel(on, key, truth) if whole else (0, 0.)
    own = moved if whole else (0, 0.)
    return np.array([known.sum(), hits, 1, feasible, bad > 0, closest, whole, whole and exact, len(truth), *moved,
                     len(truth) if whole else 0, *own, *theirs], float)


def one(on, off, key, truth, finger, allowed):
    """The counts of fingers that were not chosen from a list: they are their own only candidate."""
    bad = breaks(on, off, key, finger, allowed)
    hits = ((finger == truth) & (truth >= 0)).sum()
    return counted(on, off, key, truth, finger, travel(on, key, finger), bad, hits, bad == 0, hits,
                   hits == len(truth))


def passage(on, off, key, truth, scores, allowed):
    """{(k, weight): counts of FIELDS} of one passage; truth is 0 to 4, negative where unknown."""
    paths, logp = best(*scores, max(KS))
    logp = logp - np.logaddexp.reduce(logp)  # any one constant: only differences matter
    bad = np.array([breaks(on, off, key, p, allowed) for p in paths])
    moved = np.array([travel(on, key, p) for p in paths])
    known = truth >= 0
    hits = ((paths == truth) & known).sum(1)
    result = {}
    for k in KS:
        n = min(k, len(paths))
        for weight in WEIGHTS:
            chosen = min(range(n), key=lambda i: (bad[i], weight*moved[i, 1] - logp[i], i))
            result[k, weight] = counted(on, off, key, truth, paths[chosen], moved[chosen], bad[chosen], hits[chosen],
                                        (bad[:n] == 0).any(), hits[:n].max(), hits[:n].max() == len(truth))
    return result


def crf_scores(model, rows, score):
    """For each hand of the labelled hands: its notes in playing order and their CRF scores."""
    import joint_model
    import torch
    item = joint_model.prepare(rows, 0, False)
    size, states, device = len(rows), [], next(model.parameters()).device
    stride = joint_model.WINDOW - 2*joint_model.MARGIN
    with torch.no_grad():
        for a in range(0, size, stride):
            low, high = max(0, a - joint_model.MARGIN), min(size, a + stride + joint_model.MARGIN)
            batch = joint_model.collate([tuple(v[low:high] for v in item)])
            state = model.encode(*(v.to(device) for v in batch))[0]
            states.append(state[a - low:min(size, a + stride) - low])
        state = model.told(torch.cat(states)[None], score)[0]
        for side, mine, x, index in joint_model.streams(item[2:], item[6]):
            found = model.fingers(state[mine][None], torch.from_numpy(x)[None], torch.from_numpy(index)[None],
                                  torch.tensor([side == 1]), torch.ones(1, len(mine), dtype=bool))
            yield side, item[2][mine], [s[0].cpu().double().numpy() for s in found]


def recording(model, rows, score, allowed):
    """Counts of every setting over the passages of one recording."""
    import joint_model
    total = defaultdict(lambda: np.zeros(len(FIELDS)))
    hand = np.array([r[3] for r in rows], int)
    given = joint_model.predict(model, rows, score)[2]
    present = {PRESENT: given.argmax(1), REPAIRED: playable.decode(rows, hand, given, allowed)}
    for side, notes, scores in crf_scores(model, rows, score):
        for at in range(0, len(notes), CHUNK):
            mine = notes[at:at + CHUNK]
            on, off = (np.array([rows[i][c] for i in mine], float) for c in (0, 1))
            key = np.array([124 - rows[i][2] if side else rows[i][2] for i in mine], int)
            truth = np.array([rows[i][4] for i in mine], int) - 1
            part = [s[at:at + CHUNK] for s in scores]
            for setting, counts in passage(on, off, key, truth, part, allowed).items():
                total[setting] += counts
            for setting, finger in present.items():
                total[setting] += one(on, off, key, truth, finger[mine], allowed)
    return dict(total)


def play(task):
    import joint_model
    import torch
    torch.set_num_threads(1)
    network, items, allowed, as_played = task
    model = joint_model.restore(network)
    result = []
    for kind, group, rows, weight in items:
        found = recording(model, rows, overall.told(kind, as_played), allowed)
        result.append((kind, group, {s: weight*v for s, v in found.items()}))
    return result


def label(setting):
    names = {PRESENT: "marginal", REPAIRED: "marginal, reachable"}
    return names.get(setting) or f"K={setting[0]} weight={setting[1]:g}"


def report(tables):
    """tables[name][setting][data set][group] = counts of FIELDS. Lines of every setting."""
    at = {f: i for i, f in enumerate(FIELDS)}

    def ratio(v, top, bottom, scale=1.):
        return scale*v[at[top]]/v[at[bottom]] if v[at[bottom]] else float("nan")
    for name, settings in tables.items():
        base = PRESENT
        for setting, kinds in settings.items():
            # The agreement with its lead over the likeliest sequence, resampling works.
            pair = {which: {k: {g: np.array([v[0], v[0], v[0], v[1]]) for g, v in groups.items()}
                            for k, groups in settings[which].items()} for which in dict.fromkeys((base, setting))}
            for what, kind, which, rate, low, high in overall.summarize(pair, np.random.default_rng(42)):
                if what != "hand and finger" or which != setting:
                    continue
                lead = f"  lead {low*100:+.2f} to {high*100:+.2f}"
                if kind not in kinds:  # the mean
                    yield f"{name} {label(setting):18} {kind:17} agreement {rate:.2%}{lead}"
                    continue
                v = sum(kinds[kind].values())
                yield (f"{name} {label(setting):18} {kind:17} agreement {rate:.2%}{lead}, "
                       f"feasible {ratio(v, 'feasible', 'passages', 100):.2f}%, "
                       f"taken broken {ratio(v, 'taken broken', 'passages', 100):.2f}%, "
                       f"closest {ratio(v, 'closest', 'known', 100):.2f}%, "
                       f"exact {ratio(v, 'exact', 'labelled passages', 100):.2f}%, "
                       f"moves {ratio(v, 'moves', 'notes', 100):.1f}, "
                       f"keys {ratio(v, 'distance', 'notes', 100):.1f}; labelled passages: "
                       f"moves {ratio(v, 'own moves', 'labelled notes', 100):.1f} "
                       f"(labels {ratio(v, 'label moves', 'labelled notes', 100):.1f}), "
                       f"keys {ratio(v, 'own distance', 'labelled notes', 100):.1f} "
                       f"(labels {ratio(v, 'label distance', 'labelled notes', 100):.1f})")


def main():
    import joint_model
    import motion_model
    import score_hands
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "labels", "works", "cv", "cache", "candidates"):
        p.add_argument(name, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--save", type=Path, required=True, help="the counts of every work and what made them")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--as-played", action="store_true", help="as for overall.py")
    p.add_argument("--unrecorded", action="store_true", help="accept runs that did not record their networks")
    options = p.parse_args()
    if len(set(options.names)) != len(options.names):
        p.error("a run is named twice; its counts would be added up")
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
    allowed = [playable.reaches([rows for k, rows in data.items() if k not in keys and k[:2] == "fe"])
               for keys in held]
    tables = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        for name in options.names:
            table = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(len(FIELDS)))))
            mine = defaultdict(list)
            for kind, group, rows, fold in others:
                for i, weight in overall.played_by(fold, len(held)):
                    mine[i].append((kind, group, rows, weight))
            tasks = [(options.cv/f"{name}.{i}.pt", mine[i][j::8], allowed[i], options.as_played)
                     for i in range(len(held)) for j in range(8)]
            for found in pool.map(play, tasks):
                for kind, group, settings in found:
                    for setting, counts in settings.items():
                        table[setting][kind][group] += counts
            tables[name] = {s: table[s] for s in sorted(table)}
    topk.same_denominators({f"{n} {label(s)}": kinds for n, settings in tables.items() for s, kinds in settings.items()})
    options.save.write_text(json.dumps(dict(
        made_by=topk.made_by(options), fields=FIELDS, passage=CHUNK, mode=overall.mode(options.as_played), cache=cache, candidates=candidates,
        networks={f"{n}.{i}": external.digest(options.cv/f"{n}.{i}.pt")
                  for n in options.names for i in range(len(held))},
        counts={n: {label(s): {k: {g: v.tolist() for g, v in groups.items()} for k, groups in kinds.items()}
                    for s, kinds in settings.items()} for n, settings in tables.items()}), indent=1),
        encoding="utf-8")
    print(overall.mode(options.as_played))
    for line in report(tables):
        print(line)


if __name__ == "__main__":
    main()
