"""Play the kept plans of the repeated-note searches at tempos and speeds they were not searched for (#228).

    python transfer.py      # about 1.5 min on 4 cores; writes reference/transfer.json and prints a table

A plan's hold, lift-off and speed scale with the wanted interval and key speed. Nothing is searched here.
Both time steps are played, and only plans that play with both count.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

from repetition import Condition, build, rollout       # noqa: E402
from report import label                               # noqa: E402
from validate import REFERENCE                         # noqa: E402

SEARCHED = 0.25                                                        # m/s of the plans used
# Interval of the plan (s): intervals and speeds to play it at. None of these pairs was searched.
HELD_OUT = {0.1: ((0.125, 0.25), (0.1, 0.3)), 0.15: ((0.125, 0.25), (0.175, 0.25), (0.15, 0.2), (0.15, 0.3)),
            0.2: ((0.175, 0.25), (0.25, 0.25), (0.2, 0.2), (0.2, 0.3)), 0.3: ((0.25, 0.25), (0.4, 0.25), (0.3, 0.2), (0.3, 0.3)),
            0.5: ((0.4, 0.25), (0.5, 0.2), (0.5, 0.3))}


def replay(job):
    fingers, planned, seed, parameters, ioi, speed = job
    condition = Condition(tuple(fingers), ioi, speed)
    coarse, fine = (rollout(build(condition, **step), condition, parameters) for step in ({}, {"timestep": 0.0005}))
    return {"fingers": fingers, "planned_ioi": planned, "seed": seed, "ioi": ioi, "speed": speed,
            "plays": coarse["task"]["feasible"] and fine["task"]["feasible"],
            "activation": coarse["effort"].get("activation"), "missed": coarse["task"]["missed"],
            "onset_errors": coarse["task"]["onset_errors"], "speed_errors": coarse["task"]["speed_errors"]}


def main():
    grid = json.loads((REFERENCE / "repetition.json").read_text(encoding="utf-8"))["grid"]
    jobs = [(g["fingers"], g["ioi"], s["seed"], s["parameters"], *other) for g in grid if g["speed"] == SEARCHED
            for s in g["seeds"] if s["feasible"] for other in HELD_OUT.get(g["ioi"], ())]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        rows = list(pool.map(replay, jobs))
    (REFERENCE / "transfer.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8")
    patterns = list(dict.fromkeys(tuple(r["fingers"]) for r in sorted(rows, key=lambda r: (len(r["fingers"]), r["fingers"]))))
    print("| IOI (ms) | Speed (m/s) | " + " | ".join(map(label, patterns)) + " |\n| ---: | ---: |" + " ---: |" * len(patterns))
    for ioi, speed in sorted({(r["ioi"], r["speed"]) for r in rows}):
        cells = []
        for p in patterns:
            same = [r for r in rows if (r["ioi"], r["speed"], tuple(r["fingers"])) == (ioi, speed, p)]
            played = [r["activation"] for r in same if r["plays"]]
            cells.append(f"{len(played)} of {len(same)}" + (f" ({min(played) * 1000:.0f})" if played else "") if same else "")
        print(f"| {ioi * 1000:.0f} | {speed} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
