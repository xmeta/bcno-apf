"""Fingering networks compared on every data set, each set counting the same.

    python evaluation/overall.py PIANOVAM labels.json works.json CV CACHE CANDIDATES NAME...

NAME are runs of joint_model.py run in CV (NAME.npz and NAME.0.pt to NAME.3.pt); leads are against
the first. Every note is played to a network that has not learned its work, but for new players of SKY-Piano:

    PianoVAM, FurElise   the folds of the run; automatic labels
    SKY-Piano            the players and pieces of motion_model.role kept for scoring; automatic
                         labels. Of unseen players the same exercises were learned from others.
    PDMX                 the scores of third_test_corpus.json, fingering printed by people. That test is
                         spent: these are figures for development.
    MOSA                 the pieces left out of the fold (joint_model.apart); the staff gives the
                         hand, there are no fingers

SKY-Piano is also shown apart as new pieces and as new players; only the new pieces are unheard of.

A recording whose work is in no fold, as every PDMX score, is played by all four networks, each
counting a quarter, so that no figure depends on which one is picked.

A run is compared only if its file holds the notes, works and folds read now, the digests of its four
networks, this cache and, if pretrained, these candidates. Runs made before the digests were stored
need --unrecorded, which leaves the networks and the pretraining unproven. If a run that learned MOSA
did not record its MOSA folds, MOSA and so the fifth part of the hand mean are left out for every run. The predictions a run has
stored are not used: every network plays its recordings again.

The hand is the network's own; no reach is enforced. The last-test recordings of works.json are not
read. The means weigh each data set equally, whatever its size.
"""
import argparse
import hashlib
import json
import types
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SETS = ("PianoVAM", "FurElise", "SKY-Piano", "PDMX", "MOSA")
PARTS = dict(piece="SKY new pieces", player="SKY new players")  # not counted in the mean again
DRAWS = 2000


def played_by(fold, count):
    """(fold, weight) of the networks that play a recording: its own, or all of them in equal parts."""
    return [(fold, 1)] if fold is not None else [(i, 1/count) for i in range(count)]


def recordings(options, works, data, held):
    """(data set, group for resampling, rows, fold that holds its work or None) of everything scored."""
    import joint_model
    import motion_model
    import score_hands
    import third_test

    def near(one, others):
        return score_hands.Known(map(score_hands.tune, others)).share(score_hands.tune(one)) > third_test.SHARED
    holder = {works[k]["work"]: i for i, keys in enumerate(held) for k in keys}
    cv = [("FurElise" if k.startswith("fe") else "PianoVAM", works[k]["work"], data[k], i)
          for i, keys in enumerate(held) for k in keys]
    last = {v["work"] for v in works.values() if v.get("role") == "final"}
    takes, mosa = joint_model.mosa(options.cache, options, works)
    result = cv
    for path, about in motion_model.recordings(options.cache):
        work = joint_model.SHARED.get(about["piece"])
        if about["kind"] == "sky" and about["split"] in ("piece", "player") and work not in last:
            with np.load(path) as z:
                rows = [(on, off, int(p), int(left), int(f)) for on, off, p, left, f, _ in z["rows"].tolist()]
            # The players of a new piece are unheard of only if MOSA does not teach it.
            if about["split"] == "piece" and near(rows, takes.values()):
                print(f"left out, as MOSA teaches the work: {path.stem}")
                continue
            result += [(kind, about["piece"], rows, holder.get(work)) for kind in ("SKY-Piano", PARTS[about["split"]])]
    more, known = joint_model.added(types.SimpleNamespace(**vars(options) | dict(sky=options.cache, mosa=True)), works)
    for i in range(len(held)):
        # All that the fold learns, chosen as run_fold chooses it.
        learned = [rows for k, rows in data.items() if k not in held[i]]
        learned += joint_model.beside(data, works, held[i], i, more, known).values()
        for work in joint_model.apart(mosa, i):
            mine = [rows for k, rows in takes.items() if mosa[k]["work"] == work]
            # Another performance of the piece may be among the recordings of the other folds.
            if any(near(rows, learned) for rows in mine):
                print(f"left out, as fold {i} learns the work: {work}, {len(mine)} takes")
            else:
                result += [("MOSA", work, rows, i) for rows in mine]
    taught, _ = joint_model.sky(options.cache, works)
    taught = [rows for rows in (*taught.values(), *takes.values()) if len(score_hands.tune(rows))]
    for entry in json.loads(third_test.CORPUS.read_text(encoding="utf-8"))["scores"]:
        if "refused" not in entry:
            rows = third_test.open_score(options.candidates, entry)
            if near(rows, taught):
                print(f"left out, as SKY-Piano or MOSA teaches the work: score {entry['number']}")
            else:
                result.append(("PDMX", entry["group"], rows, None))
    return result


def check(name, saved, data, works, held, cv, cache, candidates, mosa, unrecorded=False):
    """Fail unless the run `name` was made from these notes, folds, networks and exclusions.

    False if it may have learned the MOSA works that it is scored on."""
    import encoder_study
    about = json.loads(str(saved["identity"]))
    now = json.loads(json.dumps(encoder_study.identity(data, works)))
    for key, value in now.items():
        if about[key] != value:
            raise ValueError(f"{name} was made with other {key}")
    if set(about["scored"]) != {k for keys in held for k in keys} or len(about["scored"]) != len(set(about["scored"])):
        raise ValueError(f"{name} does not score the recordings of all folds, each once")
    for k in about["scored"]:
        if not np.array_equal(saved[k + "/truth"], [(-1 if r[3] else 1)*r[4] for r in data[k]]):
            raise ValueError(f"{name} holds other labels for {k}")
    if about["settings"].get("sky") not in (None, cache):
        raise ValueError(f"{name} learned from another cache")
    start, clean = about["settings"].get("start"), True
    if about["settings"].get("mosa"):
        if "mosa" not in about:
            if not unrecorded:
                raise ValueError(f"{name} does not record its MOSA folds; see --unrecorded")
            print(f"UNPROVEN: {name} may have learned the MOSA works it is scored on: MOSA is left out for all runs")
            clean = False
        elif about["mosa"] != mosa:
            raise ValueError(f"{name} left other MOSA works out of its folds")
    if "models" not in about:
        if not unrecorded:
            raise ValueError(f"{name} does not record its networks; see --unrecorded")
        print(f"UNPROVEN: {name} records neither its networks nor what its pretraining kept apart")
        return clean
    found = {str(i): hashlib.sha256((cv/f"{name}.{i}.pt").read_bytes()).hexdigest() for i in range(len(held))}
    if about["models"] != found:
        raise ValueError(f"the networks of {name} are not those that made its predictions")
    # Without the cache, scores may hold what SKY-Piano and MOSA score here.
    if start:
        record = about.get("pretrained") or {}
        if record.get("model") != start or record.get("candidates") != candidates or record.get("sky") != cache:
            raise ValueError(f"{name} was pretrained with other scores kept apart")
    if about["settings"].get("printed"):
        record = about.get("printed") or {}
        if record.get("candidates") != candidates or record.get("sky") != cache:
            raise ValueError(f"{name} learned printed fingers with other scores kept apart")
    return clean


def tally(rows, left, own):
    """Notes with a known hand and those right; notes with a known finger and those with both right."""
    hand = np.array([r[3] for r in rows]) == 1
    finger = np.array([r[4] for r in rows])
    same = (np.asarray(left) > 0) == hand
    known = finger > 0
    return ((finger != 0).sum(), (same & (finger != 0)).sum(),
            known.sum(), (same & known & (np.asarray(own).argmax(1) + 1 == finger)).sum())


def told(kind, as_played):
    """Whether a network with a source is told that it reads a printed score, as the PDMX test is."""
    return kind == "PDMX" and not as_played


def mode(as_played):
    """Said before the figures, as the same runs give other PDMX figures the other way."""
    how = "read as played (--as-played)" if as_played else "told to be printed scores"
    return f"PDMX is {how} by networks with a source; others have no such input"


def play(task):
    import joint_model
    import torch
    torch.set_num_threads(1)
    network, items, as_played = task
    model = joint_model.restore(network)
    return [(kind, group, weight*np.array(tally(rows, *joint_model.predict(model, rows, told(kind, as_played))[:2])))
            for kind, group, rows, weight in items]


def summarize(tables, rng):
    """tables[name][data set][group] = counts. Returns rows (what, data set, name, rate, low, high)."""
    names, result = list(tables), []
    for what, at in (("hand", 0), ("hand and finger", 2)):
        rates, draws = defaultdict(list), defaultdict(list)
        for kind in (*SETS, *PARTS.values()):
            groups = sorted(tables[names[0]].get(kind, {}))
            if any(set(tables[n].get(kind, {})) != set(groups) for n in names):
                raise ValueError(f"{kind}: the runs were not scored on the same groups")
            table = np.array([[tables[n][kind][g][at:at + 2] for g in groups] for n in names], float)
            if not groups or not table[0, :, 0].sum():
                continue
            if (table[:, :, 0] != table[:1, :, 0]).any():
                raise ValueError(f"{kind}: the runs were not scored on the same notes")
            weights = rng.multinomial(len(groups), [1/len(groups)]*len(groups), DRAWS)
            for i, name in enumerate(names):
                rate = table[i, :, 1].sum()/table[i, :, 0].sum()
                with np.errstate(invalid="ignore"):
                    draw = weights@(table[i, :, 1] - table[0, :, 1])/(weights@table[i, :, 0])
                if kind in SETS:
                    rates[name].append(rate)
                    draws[name].append(draw)
                result.append((what, kind, name, rate, *np.nanpercentile(draw, [2.5, 97.5])))
        for name in names:
            # A set that is missing must show in the name of the mean.
            result.append((what, f"mean of {len(rates[name])}", name, np.mean(rates[name]),
                           *np.nanpercentile(np.mean(draws[name], 0), [2.5, 97.5])))
    return result


def main():
    import joint_model
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pianovam", "labels", "works", "cv", "cache", "candidates"):
        p.add_argument(name, type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--as-played", action="store_true",
                   help="tell no network that the PDMX scores are scores (see joint_model.py --source)")
    p.add_argument("--unrecorded", action="store_true", help="accept runs that did not record their networks")
    options = p.parse_args()
    works = json.loads(options.works.read_text(encoding="utf-8"))
    data = joint_model.load(options.pianovam, options.labels, works)
    held = joint_model.folds(works)
    import motion_model
    import score_hands
    cache = motion_model.digest(motion_model.manifest(options.cache))
    candidates = score_hands.digest_files(options.candidates)
    _, mosa = joint_model.mosa(options.cache, options, works)
    mosa = [joint_model.apart(mosa, i) for i in range(len(held))]
    clean = True
    for name in options.names:
        with np.load(options.cv/f"{name}.npz") as saved:
            clean &= check(name, saved, data, works, held, options.cv, cache, candidates, mosa, options.unrecorded)
    others = recordings(options, works, data, held)
    tables = {}
    with ProcessPoolExecutor(options.jobs) as pool:
        for name in options.names:
            table = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
            mine = defaultdict(list)
            for kind, group, rows, fold in others:
                for i, weight in played_by(fold, len(held)):
                    mine[i].append((kind, group, rows, weight))
            tasks = [(options.cv/f"{name}.{i}.pt", mine[i][j::8], options.as_played) for i in range(len(held)) for j in range(8)]
            for found in pool.map(play, tasks):
                for kind, group, counts in found:
                    table[kind][group] += counts
            tables[name] = table
    if not clean:
        for table in tables.values():
            table.pop("MOSA", None)
    for kind in (*SETS, *PARTS.values()):
        groups = tables[options.names[0]][kind]
        print(f"{kind}: {len(groups)} works or groups, {sum(v[0] for v in groups.values()):.0f} notes with a hand, "
              f"{sum(v[2] for v in groups.values()):.0f} with a finger")
    print(mode(options.as_played))
    for what, kind, name, rate, low, high in summarize(tables, np.random.default_rng(42)):
        print(f"{what:16} {kind:17} {rate:7.2%}  lead {low*100:+.2f} to {high*100:+.2f}  {name}")


if __name__ == "__main__":
    main()
