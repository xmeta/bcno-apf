"""Two questions about the held pairs that no fingering keeps within reach (issue 393).

    python evaluation/reach_study.py hands PIANOVAM labels.json works.json OUT CACHE CANDIDATES NAME...
    python evaluation/reach_study.py tables PIANOVAM labels.json works.json CACHE CANDIDATES --printed scores.npz

hands: how well is the hand of a note without a finger guessed? In PianoVAM such notes get a hand
from recurrent_model.infer_hands. To measure that, fingers are hidden in FurElise, where they are
known, in the pattern in which PianoVAM lacks them, and the hand is guessed again in several ways:
by that vote; by the networks of the joint_model.py runs NAME (each recording by the fold that did
not learn its work); and either of them followed by playable.share, which moves hidden notes so that
each hand can span what it holds. Notes with a visible finger keep their hand. The same ways are then
applied to the notes that PianoVAM really lacks, where only the reachability can be seen. FurElise
labels are automatic, and a hidden note is not a note that PianoVAM's labeller failed on: those may
be harder.

tables: what do other tables of reaches (playable.reaches) say? Each is learned by fold from the
recordings that the fold may learn and counted on everything overall.py scores but MOSA. A table that
allows more lets fewer labelled pairs fall outside and also permits more fingerings, so the two have
to be read together. PDMX is never learned from: its printed fingers are the check by people.

"Outside at best" is what playable.decode finds with no preference among the fingers: an upper bound
on what cannot be avoided, as in leftovers.py. A table of distances in semitones that were seen held is
no proof of what a hand can or cannot reach.
"""
import argparse
import json
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import leftovers
import playable
from recurrent_model import infer_hands

VOTE = 2.   # log-odds of a voted hand, which reachability may overturn


def hide(finger, pattern, start):
    """A copy of finger with 0 where the pattern, read from `start` and around, says unknown."""
    at = (start + np.arange(len(finger))) % len(pattern)
    return np.where(pattern[at], 0, finger)


def ways(rows, signed, network, allowed):
    """{way: hand of each note, 1 left}; signed fingers are negative on the left, 0 where to guess."""
    order = np.argsort([r[0] for r in rows], kind="stable")
    on, pitch = (np.array([r[i] for r in rows], float) for i in (0, 2))
    vote = np.zeros(len(rows), int)
    vote[order] = infer_hands(on[order], pitch[order].astype(int), signed[order])
    net = np.where(signed, signed < 0, network > 0).astype(int)
    result = {}
    for name, hand, odds in (("vote", vote, (vote*2 - 1)*VOTE), ("network", net, network)):
        result[name] = hand
        fixed = np.where(signed, signed < 0, -1)
        result[name + ", reachable"] = playable.share(rows, odds, allowed, fixed=fixed)
    return result


def counts(rows, hand, finger, allowed):
    """leftovers.left_over with these hands and fingers (0 unknown)."""
    return leftovers.left_over([(*r[:3], int(h), int(f)) for r, h, f in zip(rows, hand, finger)], allowed)


def outside(v):
    """Rates outside reach at best: over pairs of two labelled notes, and over pairs with another."""
    n = dict(zip(leftovers.WHAT, v))
    other = n["held pairs"] - n["known pairs"]
    rest = n["outside reach at best"] - n["known outside reach at best"]
    return n["known outside reach at best"]/max(1, n["known pairs"]), rest/max(1, other), int(other)


def left_odds(name, saved, data, held):
    """{recording: the run's log-odds of the left hand}, one finite number for each note."""
    result = {}
    for k in (k for keys in held for k in keys):
        result[k] = saved[f"{k}/left"]
        if result[k].shape != (len(data[k]),) or not np.isfinite(result[k]).all():
            raise ValueError(f"{name} does not hold one finite hand score for each note of {k}")
    return result


def hand_study(data, works, held, networks):
    """Lines of the report. networks[key] is the left hand's log-odds of each note."""
    fe = sorted(k for keys in held for k in keys if k.startswith("fe"))
    vam = sorted(k for keys in held for k in keys if not k.startswith("fe"))
    pattern = np.concatenate([[r[4] == 0 for r in data[k]] for k in vam])
    fold = {k: i for i, keys in enumerate(held) for k in keys}
    allowed = [playable.reaches([rows for k, rows in data.items() if k not in keys and k.startswith("fe")])
               for keys in held]
    wrong, hidden = defaultdict(int), 0
    totals = defaultdict(lambda: np.zeros(len(leftovers.WHAT)))
    start = 0
    for k in fe + vam:
        rows, table = data[k], allowed[fold[k]]
        hand = np.array([r[3] for r in rows], int)
        finger = np.array([r[4] for r in rows], int)
        kind = "FurElise" if k.startswith("fe") else "PianoVAM"
        shown = finger
        if kind == "FurElise":
            shown = hide(finger, pattern, start)
            start += len(rows)
            gone = (shown == 0) & (finger > 0)
            hidden += int(gone.sum())
            totals[kind, "true hand"] += counts(rows, hand, shown, table)
        signed = np.where(hand, -shown, shown)
        for way, guess in ways(rows, signed, networks[k], table).items():
            if kind == "FurElise":
                wrong[way] += int((guess[gone] != hand[gone]).sum())
            totals[kind, way] += counts(rows, guess, shown, table)
    yield (f"PianoVAM lacks the finger of {pattern.mean():.2%} of its notes; hidden in FurElise: {hidden} notes. "
           "Rates outside reach are upper bounds of the best (beam of 500). "
           "Which notes make a pair depends on the hands, so the numbers of pairs differ between ways.")
    for (kind, way), v in totals.items():
        known, rest, pairs = outside(v)
        error = f"wrong hand {wrong[way]/max(1, hidden):.2%} of hidden notes, " if kind == "FurElise" and way in wrong else ""
        yield (f"{kind}, {way}: {error}outside at best {rest:.2%} of {pairs} pairs with a note without a finger, "
               f"{known:.2%} of the others")


def tables(rest, more):
    """{name: table} of one fold, from its recordings of the works file and those beside them."""
    fe = [rows for k, rows in rest.items() if k.startswith("fe")]
    vam = [rows for k, rows in rest.items() if not k.startswith("fe")]
    sky = [rows for k, rows in more.items() if k.startswith("sky")]
    printed = [rows for k, rows in more.items() if k.startswith("printed")]
    result = {"FurElise (present)": playable.reaches(fe),
              "FurElise, 0.1% cut": playable.reaches(fe, 1e-3),
              "FurElise+SKY pooled": playable.reaches(fe + sky),
              "FurElise+printed pooled": playable.reaches(fe + printed),
              "all pooled": playable.reaches(fe + vam + sky + printed)}
    separate = [playable.reaches(group) for group in (fe, sky, printed) if group]
    result["FurElise or SKY or printed"] = np.logical_or.reduce(separate)
    return result


def span(table, a, b):
    """The widest distance in semitones at which fingers a and b (1 to 5) may hold two keys."""
    either = table[a - 1, b - 1] | table[b - 1, a - 1][::-1]
    at = np.flatnonzero(either) - playable.WIDEST
    return int(abs(at).max()) if len(at) else 0


def count_recording(task):
    rows, table = task
    return leftovers.left_over(rows, table)


def table_lines(made, totals):
    """made[fold] = tables(); totals[name, data set] = counts of leftovers.WHAT."""
    yield ("Outside: share of held pairs with both fingers labelled; 'best' is the upper bound over all held pairs. "
           "Cells: allowed (finger, finger, distance) of two different fingers, mean of the folds; spans in "
           "semitones, the widest of the folds. Distances seen held are no proof of what a hand can reach.")
    for name in made[0]:
        cells = np.mean([t[name].sum() - sum(t[name][f, f].sum() for f in range(5)) for t in made])
        spans = ", ".join(f"{a}-{b} {max(span(t[name], a, b) for t in made)}" for a, b in ((1, 2), (1, 5), (2, 3), (4, 5)))
        yield f"{name}: {cells:.0f} cells; widest {spans}"
        for (table, kind), v in totals.items():
            if table == name:
                n = dict(zip(leftovers.WHAT, v))
                yield (f"  {kind}: labels outside {n['outside reach by the labels']/max(1, n['known pairs']):.2%} of "
                       f"{n['known pairs']:.0f}, best {n['outside reach at best']/max(1, n['held pairs']):.2%}")


def main():
    import joint_model
    import overall
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    h, t = sub.add_parser("hands"), sub.add_parser("tables")
    for c in (h, t):
        for name in ("pianovam", "labels", "works"):
            c.add_argument(name, type=Path)
    h.add_argument("out", type=Path)
    for c in (h, t):
        for name in ("cache", "candidates"):
            c.add_argument(name, type=Path)
    h.add_argument("names", nargs="+")
    h.add_argument("--unrecorded", action="store_true", help="accept runs that did not record their networks")
    t.add_argument("--printed", type=Path, required=True)
    t.add_argument("--jobs", type=int, default=4)
    options = p.parse_args()
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = joint_model.load(options.pianovam, options.labels, works)
    held = joint_model.folds(works)
    if options.what == "hands":
        import motion_model
        import score_hands
        cache = motion_model.digest(motion_model.manifest(options.cache))
        candidates = score_hands.digest_files(options.candidates)
        _, mosa = joint_model.mosa(options.cache, options, works)
        mosa = [joint_model.apart(mosa, i) for i in range(len(held))]
        networks = defaultdict(float)
        for name in options.names:
            with np.load(options.out/f"{name}.npz") as saved:
                overall.check(name, saved, data, works, held, options.out, cache, candidates, mosa, options.unrecorded)
                for k, v in left_odds(name, saved, data, held).items():
                    networks[k] = networks[k] + v/len(options.names)
        for line in hand_study(data, works, held, networks):
            print(line)
        return
    given = types.SimpleNamespace(**vars(options) | dict(sky=options.cache, mosa=False, repeat=1, fingers_only=False, start=None))
    more, about = joint_model.added(given, works)
    made = [tables({k: rows for k, rows in data.items() if k not in keys},
                   joint_model.beside(data, works, keys, i, more, about)) for i, keys in enumerate(held)]
    # overall.py reads no printed scores: they are only learned from.
    asked = types.SimpleNamespace(**{k: v for k, v in vars(options).items() if k != "printed"})
    tasks = [(kind, rows, weight, i) for kind, _, rows, fold in overall.recordings(asked, works, data, held)
             if kind != "MOSA" for i, weight in overall.played_by(fold, len(held))]
    totals = defaultdict(lambda: np.zeros(len(leftovers.WHAT)))
    with ProcessPoolExecutor(options.jobs) as pool:
        for name in made[0]:
            found = pool.map(count_recording, [(rows, made[i][name]) for _, rows, _, i in tasks], chunksize=4)
            for (kind, _, weight, _), v in zip(tasks, found):
                totals[name, kind] += weight*v
    for line in table_lines(made, totals):
        print(line)


if __name__ == "__main__":
    main()
