"""Held pairs that no choice of fingers keeps within reach, with the hands given (issue 393).

    python evaluation/leftovers.py PIANOVAM labels.json works.json CACHE CANDIDATES

Arguments and notes are those of overall.py; no network is read. With the labelled hands,
playable.decode is given no preference among the fingers, so it returns a fingering with as few
broken held pairs as its beam of 500 finds: an upper bound on what cannot be avoided under these
hands, release times and reach tables. The same pairs of the labelled fingering are counted beside it.

What is left is described by shares that overlap: the hand holds more than five keys then; the two
keys are further apart than any two fingers reach; the finger of one of the two is unknown (in
PianoVAM its hand is then guessed by recurrent_model.infer_hands); the two are struck together
(onsets within TOGETHER), or else overlap for less than BRIEF seconds.

PianoVAM and FurElise hands and fingers are automatic labels. All are development data.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import overall
import playable

TOGETHER, BRIEF = .03, .2
WHAT = ("held pairs", "outside reach by the labels", "outside reach at best", "more than five held",
        "wider than any two fingers", "an unknown finger", "struck together", "brief overlap")


def left_over(rows, allowed):
    """Weighted counts of WHAT of one recording."""
    hand = np.array([r[3] for r in rows], int)
    label = np.array([r[4] for r in rows], int) - 1
    free = playable.decode(rows, hand, np.full((len(rows), 5), .2), allowed)
    widest = max(abs(d - playable.WIDEST) for d in np.flatnonzero(allowed.any((0, 1))))
    result = dict.fromkeys(WHAT, 0)
    for mine, on, off, key in playable.hands(rows, hand):
        for i, held in playable.together(on, off):
            for j in held:
                a, b, distance = mine[j], mine[i], key[i] - key[j]
                result["held pairs"] += 1
                if label[a] >= 0 and label[b] >= 0:
                    result["outside reach by the labels"] += not playable.fits(allowed, label[a], label[b], distance)
                if playable.fits(allowed, free[a], free[b], distance):
                    continue
                result["outside reach at best"] += 1
                result["more than five held"] += len(held) + 1 > 5
                result["wider than any two fingers"] += abs(distance) > widest
                result["an unknown finger"] += label[a] < 0 or label[b] < 0
                struck = abs(on[i] - on[j]) <= TOGETHER
                result["struck together"] += struck
                result["brief overlap"] += not struck and min(off[i], off[j]) - on[i] < BRIEF
    return np.array([result[w] for w in WHAT], float)


def lines(totals):
    """totals[data set] = counts of WHAT."""
    for kind, v in totals.items():
        n = dict(zip(WHAT, v))
        pairs, best = max(n["held pairs"], 1e-9), max(n["outside reach at best"], 1e-9)
        yield (f"{kind}: {n['held pairs']:.0f} held pairs; outside reach {n['outside reach by the labels']/pairs:.2%} "
               f"by the labels, {n['outside reach at best']/pairs:.2%} at best. Of the latter: "
               + ", ".join(f"{w} {n[w]/best:.1%}" for w in WHAT[3:]))


def main():
    import joint_model
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "labels", "works", "cache", "candidates"):
        p.add_argument(name, type=Path)
    options = p.parse_args()
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = joint_model.load(options.pianovam, options.labels, works)
    held = joint_model.folds(works)
    allowed = [playable.reaches([rows for k, rows in data.items() if k not in keys and k[:2] == "fe"])
               for keys in held]
    totals = defaultdict(lambda: np.zeros(len(WHAT)))
    for kind, _, rows, fold in overall.recordings(options, works, data, held):
        if kind != "MOSA":
            for i, weight in overall.played_by(fold, len(held)):
                totals[kind] += weight*left_over(rows, allowed[i])
    for line in lines(totals):
        print(line)


if __name__ == "__main__":
    main()
