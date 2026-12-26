"""Run the searches of the repeated-note pilot (#228).

    python study.py grid OUT.jsonl        # patterns x intervals x speeds x seeds
    python study.py ablations OUT.jsonl   # one change at a time
    python study.py sizes OUT.jsonl       # smaller and larger hands

Finished searches in OUT.jsonl are skipped, so a run can be stopped and resumed. Results of other
code or another budget are refused.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time

from repetition import Condition, run_search
from runs import finished, revision

BUDGET = 192
REVISION = revision("model.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py", "repetition.py", "study.py",
                    budget=BUDGET)
PATTERNS = ((2,), (3,), (2, 3), (2, 3, 4), (2, 3, 4, 5))
INTERVALS = (0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)
ABLATIONS = {
    "default": {},
    "no enslaving": {"overrides": {"enslaving": 0.0}},
    "strong enslaving": {"overrides": {"enslaving": 0.3}},
    "no force-velocity": {"changes": ("no_force_velocity",)},
    "damped forearm": {"changes": ("damped_forearm",)},
    "damped wrist": {"changes": ("damped_wrist",)},
    "MyoSim finger inertia": {"changes": ("heavy_fingers",)},
    "a tenth of the joint armature": {"changes": ("tenth_armature",)},
    "half the joint armature": {"changes": ("half_armature",)},
    "twice the joint armature": {"changes": ("double_armature",)},
    "each finger as heavy as its length": {"changes": ("fingers_by_length",)},
    "hammer stays on key": {"overrides": {"key_mass_after_letoff": 0.208}},
    "MyoSim joint damping": {"overrides": {
        "finger_mcp_damping": 0.05, "finger_pip_damping": 0.05, "finger_dip_damping": 0.05}},
    "minimise work": {"effort": "positive_work"},
    "minimise squared activation": {"effort": "activation_squared"},
}


def grid():
    for seed, speed, intervals in ((0, 0.25, INTERVALS), (1, 0.25, INTERVALS), (0, 0.15, (0.1, 0.15, 0.2, 0.3))):
        for ioi in intervals:
            for fingers in PATTERNS:
                yield "grid", Condition(fingers, ioi, speed), BUDGET, seed


def ablations():
    for seed in (0, 1):
        for name, change in ABLATIONS.items():
            for fingers in ((3,), (2, 3)):
                yield name, Condition(fingers, 0.15, 0.25, **change), BUDGET, seed


def sizes():
    """Smaller and larger hands. Women's right-hand span is 0.89 of men's in Boyle et al. 2015 (473 pianists).

    The middle finger alone gets five seeds, to tell a difference between sizes from the error of the search.
    """
    for seed in range(5):
        for ioi in (0.1, 0.15, 0.2, 0.3):
            for size in (0.9, 1.0, 1.1):
                if size != 1 or seed > 1:       # the first two at size 1 are in the grid
                    yield "sizes", Condition((3,), ioi, 0.25, size=size), BUDGET, seed
                if size != 1 and seed < 2:
                    yield "sizes", Condition((2, 3), ioi, 0.25, size=size), BUDGET, seed


def key(name, condition, seed):
    return json.dumps([name, asdict(condition), seed], sort_keys=True)


def main(which, path):
    path = Path(path)
    done = {r["key"] for r in finished(path, REVISION)}
    jobs = [j for j in {"grid": grid, "ablations": ablations, "sizes": sizes}[which]() if key(j[0], j[1], j[3]) not in done]
    print(len(done), "done,", len(jobs), "to do", flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a", encoding="utf-8") as out:
        started = {pool.submit(run_search, (c, b, s)): (n, c, s, time.time()) for n, c, b, s in jobs}
        for future in as_completed(started):
            name, condition, seed, _ = started[future]
            result = future.result()
            out.write(json.dumps({"key": key(name, condition, seed), "name": name, "revision": REVISION, **result}) + "\n")
            out.flush()
            best = result["best"]
            print(name, condition.fingers, condition.ioi, condition.speed, "seed", seed,
                  "feasible" if best["task"]["feasible"] else "NOT feasible", result["feasible_rollouts"],
                  round(best["effort"].get("activation", float("nan")), 3), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
