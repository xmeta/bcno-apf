"""Compare hand muscle activity with key motion in the PianoKPM recordings (20 pianists, left hand).

The recordings may be used for non-commercial research only and come without a licence file.
Neither they nor the results written here belong in this repository.
"""
import argparse
import io
import json
import math
import pickle
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cycles import fundamental, measure

MUSCLES = ("ADM", "APB", "1DI", "2DI", "3DI", "4DI")
LOWEST_KEY = 21      # MIDI number of the first of the 88 columns
PIANISTS, TAKES = range(1, 21), range(1, 51)
# Task, finger on each key (paper, figure 7), and one cycle of fingers.
PATTERNS = {
    "trill_3_5": (7, {52: 3, 48: 5}, (3, 5)),
    "trill_2_4": (7, {53: 2, 50: 4}, (2, 4)),
    "arpeggio": (4, {53: 1, 50: 2, 47: 3, 43: 4, 41: 5}, (1, 2, 3, 4, 5, 4, 3, 2)),
}
STYLES = {"dynamics": range(1, 21), "legato": range(21, 31), "staccato": range(31, 41), "fast": range(41, 51)}


class ArraysOnly(pickle.Unpickler):
    """Refuse everything but plain numpy arrays: a pickle can otherwise run any code."""

    def find_class(self, module, name):
        core = np._core.multiarray
        allowed = {"_reconstruct": core._reconstruct, "scalar": core.scalar, "ndarray": np.ndarray, "dtype": np.dtype}
        if module not in ("numpy", "numpy.core.multiarray", "numpy._core.multiarray") or name not in allowed:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return allowed[name]


def read(archive, name):
    values = np.asarray(ArraysOnly(io.BytesIO(archive.read(name))).load(), float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: not finite")
    return values


def take(job):
    """Cycle means of every pattern in one take."""
    folder, task, pianist, number = job
    name = f"t{task}_p{pianist}_{number}.pkl"
    with zipfile.ZipFile(folder / "emg_data.zip") as emg, zipfile.ZipFile(folder / "keystroke_data.zip") as keys:
        muscle, depth = read(emg, f"emg_data/{name}"), (read(keys, f"keystroke_data/{name}") + 1) / 2
    if muscle.shape != (len(depth), len(MUSCLES)) or depth.shape[1] != 88:
        raise ValueError(f"{name}: unexpected shape")
    rows = {}
    for label, (wanted, fingers, pattern) in PATTERNS.items():
        if wanted != task:
            continue
        found = measure(muscle, {finger: depth[:, key - LOWEST_KEY] for key, finger in fingers.items()}, pattern)
        if found:
            rows[label] = found
    return pianist, number, rows, np.percentile(muscle, [5, 95], axis=0)


def spread(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    q = np.percentile(values, [25, 50, 75]) if len(values) else [math.nan] * 3
    return {"median": round(float(q[1]), 3), "quartiles": [round(float(q[0]), 3), round(float(q[2]), 3)], "pianists": len(values)}


def rank_correlation(a, b):
    ranks = [np.argsort(np.argsort(x)).astype(float) for x in (a, b)]
    return float(np.corrcoef(*ranks)[0, 1])


def summarise(takes, ranges):
    """Group results. Every pianist counts once; amplitudes are shares of the muscle's own range."""
    report = {}
    for label, (_, _, pattern) in PATTERNS.items():
        rows = {(p, n): r[label] for (p, n), r in takes.items() if label in r}
        if not rows:
            continue
        styles = {}
        for style, numbers in STYLES.items():
            per = {p: [rows[p, n] for n in numbers if (p, n) in rows] for p in PIANISTS}
            per = {p: r for p, r in per.items() if len(r) >= 5}
            if not per:
                continue
            shares = np.mean([np.mean([x["stroke_shares"] for x in r], axis=0) for r in per.values()], axis=0)
            period = {p: np.mean([x["period"] for x in r]) for p, r in per.items()}
            waves = {p: fundamental(np.mean([x["activity"] for x in r], axis=0)) / ranges[p] for p, r in per.items()}
            muscles = {}
            for m, muscle in enumerate(MUSCLES):
                one = np.array([waves[p][m] for p in per])
                turn = np.mean(one / abs(one))
                muscles[muscle] = {
                    "swing": spread(2 * abs(one)),
                    "peak_share_of_cycle": round(float(np.angle(turn) / (2 * np.pi) % 1), 3),
                    "agreement": round(float(abs(turn)), 3),
                }
            styles[style] = {
                "takes": sum(map(len, per.values())),
                "period_ms": spread(list(period.values())),
                "speed_depths_per_s": spread([np.median([x["speed"] for x in r]) for r in per.values()]),
                "stroke_shares": [{"finger": f, "share": round(float(v), 3)} for f, v in zip(pattern, shares)],
                "muscles": muscles,
            }
        louder = {muscle: {"level": [], "swing": [], "swing_ratio": []} for muscle in MUSCLES}
        for p in PIANISTS:
            r = [rows[p, n] for n in STYLES["dynamics"] if (p, n) in rows and np.isfinite(rows[p, n]["speed"])]
            if len(r) < 12:
                continue
            speed = [x["speed"] for x in r]
            order = np.argsort(speed)
            third = len(r) // 3
            for m, muscle in enumerate(MUSCLES):
                swing = [abs(fundamental(x["activity"])[m]) for x in r]
                soft, loud = (abs(fundamental(np.mean([r[i]["activity"] for i in o], axis=0))[m]) for o in (order[:third], order[-third:]))
                louder[muscle]["level"].append(rank_correlation(speed, [x["activity"][:, m].mean() for x in r]))
                louder[muscle]["swing"].append(rank_correlation(speed, swing))
                louder[muscle]["swing_ratio"].append(loud / soft)
        report[label] = {"styles": styles, "with_key_speed": {
            muscle: {k: spread(v) for k, v in d.items()} for muscle, d in louder.items()}}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="holds emg_data.zip and keystroke_data.zip")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = sorted({task for task, _, _ in PATTERNS.values()})
    jobs = [(args.folder, t, p, n) for t in tasks for p in PIANISTS for n in TAKES]
    takes, limits = {}, {p: [] for p in PIANISTS}
    with Pool() as pool:
        for pianist, number, rows, ends in pool.imap_unordered(take, jobs, chunksize=20):
            takes.setdefault((pianist, number), {}).update(rows)
            limits[pianist].append(ends)
    # Range of a muscle over all takes used: its quietest to its busiest level, without outliers.
    ranges = {p: np.percentile(np.array(v)[:, 1], 95, axis=0) - np.percentile(np.array(v)[:, 0], 5, axis=0) for p, v in limits.items()}
    report = summarise(takes, ranges)
    report["muscle_range"] = {m: spread([ranges[p][i] / 2 for p in PIANISTS]) for i, m in enumerate(MUSCLES)}
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
