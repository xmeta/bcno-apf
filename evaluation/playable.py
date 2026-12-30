"""Fingerings that a hand can hold: learned reaches, and the best fingering inside them.

    python evaluation/playable.py PIANOVAM labels.json works.json OUT NAME

Reads the fingerings NAME.npz of joint_model.py run. Two keys held at once by one hand need
different fingers (or neighbouring keys), in an order and at a distance that pianists' fingers were
seen to hold. `reaches` learns the distances for every pair of fingers from the FurElise labels of
the training folds: those follow measured motion, while the PianoVAM labels hold pairs that no hand
spans, such as fingers 1 and 2 two octaves apart. `decode` finds the fingering with the largest sum of log-probabilities that breaks none
of them, or as few as it can if the notes given to the hand leave no other way. The report shows how
often the plain choice breaks a reach, and what the rule does to the agreement with the labels.
`share` first moves notes to the other hand where one hand could not span what it holds.

The reaches come from automatic labels of some pianists. A pair outside them was hardly ever seen;
that does not prove it impossible.
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HELD = .05  # seconds two keys must overlap to count as held together
WIDEST = 24
RARE = 5e-3  # share of the pairs of two fingers cut off at each end
FEW = 30     # with fewer examples of a pair of fingers, their reach is not learned
BREAK = 12.  # cost of a broken reach in log-probability


def hands(rows, left):
    """Per hand: note numbers in playing order, and keys with the thumb side low, as (mine, on, off, key)."""
    on, off, pitch = (np.array([r[i] for r in rows], float) for i in range(3))
    for side in (0, 1):
        mine = np.flatnonzero(np.asarray(left, int) == side)
        key = (124 - pitch if side else pitch)[mine].astype(int)
        order = np.lexsort((key, on[mine]))
        mine, key = mine[order], key[order]
        yield mine, on[mine], off[mine], key


def together(on, off):
    """For every note the earlier notes that are still held when it starts."""
    held = []
    for i, start in enumerate(on):
        held = [j for j in held if min(off[j], off[i]) - start > HELD or on[j] == start]
        yield i, list(held)
        held.append(i)


def reaches(recordings, rare=RARE):
    """allowed[a, b, distance + WIDEST]: whether finger b may hold the key that far above finger a's."""
    seen = np.zeros((5, 5, 2*WIDEST + 1))
    for rows in recordings:
        finger = np.array([r[4] for r in rows]) - 1
        for mine, on, off, key in hands(rows, [r[3] for r in rows]):
            f = finger[mine]
            for i, held in together(on, off):
                for j in held:
                    d = key[i] - key[j]
                    if f[i] >= 0 and f[j] >= 0 and abs(d) <= WIDEST:
                        seen[f[j], f[i], d + WIDEST] += 1
                        seen[f[i], f[j], WIDEST - d] += 1
    allowed = np.zeros(seen.shape, bool)
    for a in range(5):
        for b in range(5):
            count = seen[a, b]
            if a != b and count.sum() >= FEW:
                share = np.cumsum(count)/count.sum()
                inside = np.flatnonzero((share > rare) & (share - count/count.sum() < 1 - rare))
                allowed[a, b, inside[0]:inside[-1] + 1] = True
        # One finger can press two neighbouring keys, and a repeated note may overlap itself.
        allowed[a, a, WIDEST - 2:WIDEST + 3] = True
    return allowed


def fits(allowed, a, b, distance):
    return abs(distance) <= WIDEST and allowed[a, b, distance + WIDEST]


def broken(rows, left, finger, allowed):
    """Pairs of held notes, and those outside the reaches. finger is 0 to 4, negative if unknown."""
    pairs = bad = 0
    for mine, on, off, key in hands(rows, left):
        f = np.asarray(finger)[mine]
        for i, held in together(on, off):
            for j in held:
                if f[i] >= 0 and f[j] >= 0:
                    pairs += 1
                    bad += not fits(allowed, f[j], f[i], key[i] - key[j])
    return pairs, bad


def share(rows, odds, allowed, beam=500, fixed=None):
    """1 for each note of the left hand: the likeliest split in which each hand can span what it holds.

    odds are log-odds of the left hand. A hand may hold five notes, none further apart than its
    widest pair of fingers. fixed gives each note its hand, 0 or 1, or -1 where it is to be found;
    the search never moves a note whose hand is given.
    """
    wide = np.flatnonzero(allowed.any((0, 1)))[-1] - WIDEST
    order = np.lexsort(([r[2] for r in rows], [r[0] for r in rows]))
    on, off, key = (np.array([rows[i][k] for i in order], float) for k in range(3))
    cost = np.logaddexp(0, np.stack([1., -1.])[:, None]*np.asarray(odds, float)[order])  # right, left
    forced = np.full(len(rows), -1) if fixed is None else np.asarray(fixed, int)[order]
    states, back, before = {(): 0.}, [], []
    for i, held in together(on, off):
        keep = [before.index(j) for j in held]
        merged = {}
        for state, value in states.items():
            short = tuple(state[k] for k in keep)
            if value < merged.get(short, (np.inf,))[0]:
                merged[short] = value, state
        table, found = {}, {}
        for state, (value, old) in merged.items():
            for h in (0, 1) if forced[i] < 0 else (forced[i],):
                mine = [abs(key[i] - key[j]) for g, j in zip(state, held) if g == h]
                wrong = sum(d > wide for d in mine) + (len(mine) >= 5)
                found[state + (h,)] = value + cost[h, i] + BREAK*wrong
                table[state + (h,)] = old
        if len(found) > beam:
            found = dict(sorted(found.items(), key=lambda v: v[1])[:beam])
        back.append(table)
        states, before = found, held + [i]
    result = np.zeros(len(rows), int)
    state = min(states, key=states.get)
    for i in range(len(rows) - 1, -1, -1):
        result[order[i]] = state[-1]
        state = back[i][state]
    return result


def decode(rows, left, chance, allowed, beam=500):
    """Fingers 0 to 4 with the best sum of log chance (notes, 5) and the fewest broken reaches."""
    result = np.zeros(len(rows), int)
    score = np.log(np.maximum(chance, 1e-6))
    for mine, on, off, key in hands(rows, left):
        states, back, before = {(): 0.}, [], []
        for i, held in together(on, off):
            # A state is the fingers of the held notes, so the search is exact unless the beam cuts it.
            keep = [before.index(j) for j in held]
            merged = {}
            for state, value in states.items():
                short = tuple(state[k] for k in keep)
                if value > merged.get(short, (-np.inf,))[0]:
                    merged[short] = value, state
            table, found = {}, {}
            for state, (value, old) in merged.items():
                for f in range(5):
                    wrong = sum(not fits(allowed, g, f, key[i] - key[j]) for g, j in zip(state, held))
                    found[state + (f,)] = value + score[mine[i], f] - BREAK*wrong
                    table[state + (f,)] = old
            if len(found) > beam:
                found = dict(sorted(found.items(), key=lambda v: -v[1])[:beam])
            back.append(table)
            states, before = found, held + [i]
        if len(mine):
            state = max(states, key=states.get)
            for i in range(len(mine) - 1, -1, -1):
                result[mine[i]] = state[-1]
                state = back[i][state]
    return result


def fold(task):
    """Counts of one fold: the plain choice, reachable fingers, and reachable hands and fingers."""
    import torch
    import joint_model
    torch.set_num_threads(1)
    data, held, scored, found, network = task
    model = joint_model.restore(network)
    allowed = reaches([rows for k, rows in data.items() if k not in held and k[:2] == "fe"])
    total = defaultdict(int)
    for k in scored:
        rows, (truth, odds, own, given) = data[k], found[k]
        known = truth != 0
        total["labels"] += int(known.sum())
        plain, right = odds > 0, np.array([r[3] for r in rows]) == 1
        split = share(rows, odds, allowed) == 1
        again = joint_model.predict(model, [(*r[:3], int(h), r[4]) for r, h in zip(rows, split)])[2]
        for way, left, finger in (
                ("plain", plain, own.argmax(1)),
                ("reachable fingers", plain, decode(rows, plain, own, allowed)),
                ("reachable hands and fingers", split, decode(rows, split, again, allowed)),
                ("hands given, plain", right, given.argmax(1)),
                ("hands given, reachable fingers", right, decode(rows, right, given, allowed)),
                ("labels", truth < 0, abs(truth) - 1)):
            same = left == (truth < 0)
            pairs, bad = broken(rows, left, finger, allowed)
            for name, v in (("hand", (same & known).sum()), ("both", (same & known & (finger + 1 == abs(truth))).sum()),
                            ("pairs", pairs), ("bad", bad)):
                total[way, name] += int(v)
    return dict(total)


def main():
    import joint_model
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "labels", "works", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("name")
    p.add_argument("--jobs", type=int, default=4)
    options = p.parse_args()
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = joint_model.load(options.pianovam, options.labels, works)
    tasks = []
    with np.load(options.out/f"{options.name}.npz") as saved:
        scored = set(json.loads(str(saved["identity"]))["scored"])
        for i, held in enumerate(joint_model.folds(works)):
            here = sorted(scored & set(held))
            found = {k: [saved[f"{k}/{part}"] for part in ("truth", "left", "own", "given")] for k in here}
            tasks.append((data, held, here, found, options.out/f"{options.name}.{i}.pt"))
    total = defaultdict(int)
    with ProcessPoolExecutor(options.jobs) as pool:
        for part in pool.map(fold, tasks):
            for k, v in part.items():
                total[k] += v
    print(f"{total['labels']} labels")
    for way in dict.fromkeys(k[0] for k in total if k != "labels"):
        hand, both, pairs, bad = (total[way, k] for k in ("hand", "both", "pairs", "bad"))
        print(f"  {way:31} hand {hand/total['labels']:.2%}, hand and finger {both/total['labels']:.2%}, "
              f"outside {bad} of {pairs} held pairs ({bad/max(1, pairs):.2%})")


if __name__ == "__main__":
    main()
