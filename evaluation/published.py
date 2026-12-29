"""Fingers of our runs against the published ArLSTM and ArGNN, on the notes of overall.py.

    python evaluation/published.py PIANOVAM labels.json works.json CV CACHE CANDIDATES ARGNN NAME...

ARGNN is a clone of github.com/PRamoneda/Automatic-Piano-Fingering at the commit of external.py,
whose published weights (trained on PIG) are used unchanged. NAME are runs as for overall.py.

The published networks need the hand of each note, so every system is given the same hands: those of
the labels, of the staff in PDMX. Only fingers are compared, on the notes whose finger is known. MOSA
has none and is left out. The published networks read each recording as it is and once more with
onsets of a hand within 30 ms made one chord; ours read it as it is. --as-played is that of
overall.py: it changes only what networks with a source are told of PDMX.

Only PDMX has fingers printed by people, and no system learned the scores scored here; ours may have
read printed fingers of other PDMX scores in pretraining. The other labels are automatic, of the kind
our networks learned from, which favours ours there. All are development data.
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import external
import overall

PUBLISHED = tuple(f"{kind}{way}" for kind in ("ArLSTM", "ArGNN") for way in ("", " 30ms"))


def count(rows, fingers):
    """Counts as overall.summarize reads them: notes with a known finger, and those right."""
    fingers = np.asarray(fingers)
    # Checked for every note, so that a short or broken prediction cannot be spread over them.
    if (fingers.shape != (len(rows),) or not np.issubdtype(fingers.dtype, np.integer)
            or not ((np.abs(fingers) >= 1) & (np.abs(fingers) <= 5)).all()):
        raise ValueError("a system did not give one finger from 1 to 5 to every note")
    known = np.array([r[4] > 0 for r in rows])
    right = int((known & (np.abs(fingers) == [r[4] for r in rows])).sum())
    return np.array([known.sum(), known.sum(), known.sum(), right], float)


def published(predict, rows, grouped):
    """Signed fingers of a predictor of external.py for rows (onset, offset, midi, left, finger)."""
    notes = [(float(on), float(off), int(p), int(left)) for on, off, p, left, _ in rows]
    return predict(external.group_onsets(notes) if grouped else notes)


def play_published(task):
    import retrain_ar
    root, system, items = task
    predict = retrain_ar.predictor(root, system.split()[0])
    return [(kind, group, count(rows, published(predict, rows, system.endswith("30ms"))))
            for kind, group, rows in items]


def play(task):
    import joint_model
    import torch
    torch.set_num_threads(1)
    network, items, as_played = task
    model = joint_model.restore(network)
    result = []
    for kind, group, rows, weight in items:
        given = joint_model.predict(model, rows, overall.told(kind, as_played))[2]
        result.append((kind, group, weight*count(rows, given.argmax(1) + 1)))
    return result


def report(tables):
    """Lines of the accuracy of every system, with the lead of each over each published one."""
    for base in PUBLISHED:
        ordered = {base: tables[base], **tables}
        yield f"leads over {base}"
        for what, kind, name, rate, low, high in overall.summarize(ordered, np.random.default_rng(42)):
            if what == "hand and finger" and name != base:
                yield f"finger, hand given {kind:17} {rate:7.2%}  lead {low*100:+.2f} to {high*100:+.2f}  {name}"
        for what, kind, name, rate, _, _ in overall.summarize(ordered, np.random.default_rng(42)):
            if what == "hand and finger" and name == base:
                yield f"finger, hand given {kind:17} {rate:7.2%}  {name}"


def main():
    import joint_model
    import motion_model
    import score_hands
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "labels", "works", "cv", "cache", "candidates", "argnn"):
        p.add_argument(name, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--as-played", action="store_true", help="as for overall.py")
    p.add_argument("--unrecorded", action="store_true", help="accept runs that did not record their networks")
    options = p.parse_args()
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
    tables = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        for name in (*options.names, *PUBLISHED):
            table = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
            if name in PUBLISHED:
                items = [(kind, group, rows) for kind, group, rows, _ in others]
                found = pool.map(play_published, [(options.argnn, name, items[i::32]) for i in range(32)])
            else:
                mine = defaultdict(list)
                for kind, group, rows, fold in others:
                    for i, weight in overall.played_by(fold, len(held)):
                        mine[i].append((kind, group, rows, weight))
                found = pool.map(play, [(options.cv/f"{name}.{i}.pt", mine[i][j::8], options.as_played)
                                        for i in range(len(held)) for j in range(8)])
            for part in found:
                for kind, group, counts in part:
                    table[kind][group] += counts
            tables[name] = table
            print(f"played: {name}", file=sys.stderr, flush=True)
    for kind, groups in tables[options.names[0]].items():
        print(f"{kind}: {len(groups)} works or groups, {sum(v[0] for v in groups.values()):.0f} notes with a finger")
    print(overall.mode(options.as_played))
    for line in report(tables):
        print(line)


if __name__ == "__main__":
    main()
