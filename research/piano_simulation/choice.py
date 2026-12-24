"""Repeated notes where the search itself picks the finger of every note (#228).

    python choice.py OUT.jsonl      # all searches; finished ones are skipped

Each of four notes in a row, which then repeat, gets one score per finger, and the finger with the
highest score plays it. The scores are ordinary search numbers. So repeating one finger, changing
fingers and any mixture are open, and neither the cost nor the start prefers one of them.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

import cma                                                             # noqa: E402
import numpy as np                                                     # noqa: E402

from repetition import PER_FINGER, SHARED, Condition, build, decode, rollout, sturdy     # noqa: E402
from runs import finished, revision                                    # noqa: E402

FINGERS = (2, 3, 4, 5)
NOTES = 4
NAMES = list(SHARED) + [f"{p}_{f}" for f in FINGERS for p in PER_FINGER]
BUDGET, POPULATION = 960, 16        # five times the 192 plans that each named pattern got
INTERVALS, SEEDS = (0.1, 0.15, 0.2, 0.3), (0, 1, 2)
SPEED = 0.25
REVISION = revision("model.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py", "repetition.py",
                    "choice.py", budget=BUDGET)


def shortest(fingers):
    """The shortest pattern that repeats to the same notes: (2, 3, 2, 3) is (2, 3)."""
    for size in (1, 2):
        if fingers == fingers[:size] * (len(fingers) // size):
            return fingers[:size]
    return fingers


def read(x):
    """(finger pattern, parameters) of a search point."""
    scores = np.reshape(x[len(NAMES):], (NOTES, len(FINGERS)))
    return shortest(tuple(FINGERS[i] for i in scores.argmax(1))), decode(NAMES, x)


class Player:
    """Plays search points; keeps one simulator per set of fingers over the key."""

    def __init__(self, ioi, speed=SPEED):
        self.ioi, self.speed, self.sims = ioi, speed, {}

    def play(self, x):
        fingers, plan = read(x)
        condition, used = Condition(fingers, self.ioi, self.speed), frozenset(fingers)
        if used not in self.sims:
            self.sims[used] = build(condition)
        found = rollout(self.sims[used], condition, plan)
        found["fingers"] = list(fingers)
        return found


def search(ioi, seed, budget=BUDGET):
    began, player = time.time(), Player(ioi)
    size = len(NAMES) + NOTES * len(FINGERS)
    # The start is random in the scores, because equal scores would favour the first finger.
    start = np.zeros(size)
    start[len(NAMES):] = np.random.default_rng(seed).normal(size=size - len(NAMES))
    es = cma.CMAEvolutionStrategy(start, 0.6, {"seed": seed + 1, "popsize": POPULATION, "verbose": -9, "maxfevals": budget})
    plans, tried, history, best, used = [], {}, [], None, 0
    while used < budget:
        points = es.ask()
        results = [player.play(x) for x in points]
        used += len(points)
        es.tell(points, [r["cost"] for r in results])
        for x, r in zip(points, results):
            r["x"] = r["parameters"]
            name = "-".join(map(str, r["fingers"]))
            seen = tried.setdefault(name, {"plans": 0, "playable": 0, "cost": None})
            seen["plans"] += 1
            seen["cost"] = r["cost"] if seen["cost"] is None else min(seen["cost"], r["cost"])
            if r["task"]["feasible"]:
                seen["playable"] += 1
                plans.append(r)
            if best is None or r["cost"] < best["cost"]:
                best = r
        history.append([used, "-".join(map(str, best["fingers"])), best["cost"]])
    # The cheapest playable plans, each checked with half the time step.
    chosen = None
    for r in sorted(plans, key=lambda r: r["cost"])[:8]:
        chosen = sturdy(Condition(tuple(r["fingers"]), ioi, SPEED), [r])
        if chosen:
            break
    return {"ioi": ioi, "speed": SPEED, "seed": seed, "searched": used, "best": best, "sturdy": chosen,
            "tried": tried, "history": history, "wall_s": round(time.time() - began, 1)}


def main(path):
    path = Path(path)
    done = {(r["ioi"], r["seed"]) for r in finished(path, REVISION)}
    jobs = [(ioi, seed) for seed in SEEDS for ioi in INTERVALS if (ioi, seed) not in done]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a") as out:
        for future in as_completed([pool.submit(search, *job) for job in jobs]):
            r = future.result()
            out.write(json.dumps({"revision": REVISION, **r}) + "\n")
            out.flush()
            kept = r["sturdy"] and r["sturdy"]["coarse"]
            print(r["ioi"], "seed", r["seed"], kept and (kept["fingers"], round(kept["effort"]["activation"], 3)),
                  len(r["tried"]), "patterns", r["wall_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
