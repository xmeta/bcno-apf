"""Chords of the right hand with every choice of fingers (#228).

    python chord.py OUT.jsonl          # all cases; finished ones are skipped

Each chord is played by the whole body with each set of fingers that does not cross. Nothing tells the
model which fingers people use. Playing is made alike before the effort is compared: after each try the
wanted times and speed of every finger are corrected by what its key did, and a finger that sounded a
neighbour of its key goes down further from it. All cases get the same tries.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

import mujoco                                                           # noqa: E402
import numpy as np                                                      # noqa: E402

from body_piano import BodyPiano, Performer, Place, finger_shapes, own_muscles     # noqa: E402
from control import Stroke                                              # noqa: E402
from posture import clear_starts                                    # noqa: E402
from runs import finished, revision                                     # noqa: E402

CHORDS = {
    "C E G": (72, 76, 79), "E G C": (76, 79, 84), "G C E": (79, 84, 88), "D F# A": (74, 78, 81),
    "C E G Bb": (72, 76, 79, 82), "C C": (72, 84)}
STARTS = 6                                         # the usual hand, and hands with room beside the neighbour keys
SEEDS = (0, 1)                                     # the hands with room are drawn anew for each
ROUNDS = 6                                         # tries per start
ASIDE, FURTHEST = 0.003, 0.009                      # m, a step away from a neighbour key, and all steps together
ONSET, SPEED, END = 0.3, 0.25, 0.65                 # s, m/s, s
LIFT, UP, RELEASE = 0.4, 0.16, 0.48                 # s: a finger starts up, takes this long, and its key counts as let go
FASTEST = 0.5                                       # m/s, the most that a finger is asked for
LATE, UNEVEN = 0.005, 0.1                           # a chord counts within these: s, share of SPEED
LET_GO = 0.025                                      # s, how far from RELEASE any of its keys may be let go
# What the body may do meanwhile. rad: any joint beyond its range; m: a part of the body into another, a finger into a key.
OVER, OVERLAP, DEEP = 0.05, 0.001, 0.003
HALF = {"late": 0.02, "uneven": 0.2, "let_go": 0.05}    # the same try at half the time step counts within these
GAIN = 0.6                                          # share of an error that the next try corrects
REVISION = revision("body.py", "extensor.py", "body_piano.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py",
                    "model.py", "posture.py", "chord.py", budget=STARTS * ROUNDS)


class Meter:
    """Counts what the muscles of the right arm and hand do, and how far the whole body is strained."""

    def __init__(self, piano):
        self.piano, m = piano, piano.model
        joints = m.dof_jntid[piano.free[6:]]        # all that move by themselves; the pelvis has no range
        self.names, self.at = [m.joint(j).name for j in joints], m.jnt_qposadr[joints]
        self.low, self.high = m.jnt_range[joints].T
        self.own, self.step = own_muscles(m), piano.step
        self.key, self.finger = finger_shapes(piano)
        self.clear()

    def clear(self):
        self.effort = self.arm_effort = self.gave = self.took = self.overlap = self.deep = 0.0
        self.over = np.zeros(len(self.at))
        self.touched = set()                        # (finger, key)

    def __call__(self, excitation):
        events, d, dt = self.step(excitation), self.piano.data, self.piano.timestep
        power = (d.actuator_force * d.actuator_velocity)[self.own]
        self.effort += float((d.act ** 2).sum()) * dt
        self.arm_effort += float((d.act[self.own] ** 2).sum()) * dt
        self.gave += float(np.clip(power, 0, None).sum()) * dt
        self.took += float(np.clip(-power, 0, None).sum()) * dt
        self.look()
        return events

    def look(self):
        """Take in the state as it is. np.maximum keeps what is not a number, max() might drop it."""
        d = self.piano.data
        for (one, other), distance in zip(d.contact.geom[:d.ncon].tolist(), d.contact.dist[:d.ncon].tolist()):
            for key, finger in ((one, other), (other, one)):
                if key in self.key and finger in self.finger:
                    self.touched.add((self.finger[finger], self.key[key]))
                    self.deep = float(np.maximum(self.deep, -distance))
        q = d.qpos[self.at]
        self.over = np.maximum(self.over, np.maximum(self.low - q, q - self.high))
        self.overlap = float(np.maximum(self.overlap, self.piano.overlap(d)))

    def read(self):
        found = {"effort": self.effort, "arm_effort": self.arm_effort, "work_J": self.gave, "negative_work_J": self.took,
                 "over_rad": float(self.over.max()), "overlap_m": self.overlap, "penetration_m": self.deep}
        if not np.isfinite(list(found.values())).all():
            raise FloatingPointError("the body could not be measured")
        return {**found, "over_joint": self.names[int(self.over.argmax())]}


class Hand:
    """One chord with one set of fingers at one place on the keys, ready to be played."""

    def __init__(self, chord, fingers, aside=None, deeper=None, begin=None, **body):
        self.chord = tuple(chord)
        self.piano = BodyPiano(tuple(Place("r", f, n) for f, n in zip(fingers, chord)), **body)
        self.fingers = tuple(fingers)
        if aside is not None:
            self.piano.aside[:] = aside
        if deeper is not None:
            self.piano.deeper[:] = deeper
        self.ready = self.piano.ready(aim=True, begin=begin)
        self.meter = self.piano.step = Meter(self.piano)

    def play(self, onsets, speeds, lifts):
        """One try: what each key did, other keys that sounded, and what it cost."""
        strokes = {i: [Stroke(finger, float(t), float(v), hold=float(max(0.0, up - t)), up=UP)]
                   for i, (finger, t, v, up) in enumerate(zip(self.fingers, onsets, speeds, lifts))}
        player = Performer(self.piano, self.ready, strokes, END)
        self.meter.clear()
        self.piano.start(*self.ready)
        self.meter.look()                                   # the first state, and below the contacts of the last
        player.play()
        mujoco.mj_forward(self.piano.model, self.piano.data)
        self.meter.look()
        if not np.isfinite([[e.time, e.velocity] for e in self.piano.events]).all():
            raise FloatingPointError("a key could not be measured")
        struck = [(self.piano.keys[e.key], round(e.time, 5), round(e.velocity, 4))
                  for e in self.piano.events if e.kind == "onset"]
        notes = [next(((t, v) for key, t, v in struck if key == note), None) for note in self.chord]
        released = {self.piano.keys[e.key]: round(e.time, 5) for e in self.piano.events if e.kind == "release"}
        return {"onsets": [float(t) for t in onsets], "speeds": [float(v) for v in speeds], "lifts": [float(t) for t in lifts],
                "notes": notes, "releases": [released.get(note) for note in self.chord],
                "missed": notes.count(None), "extra": [s for s in struck if s[0] not in self.chord],
                "repeated": len(struck) - len({s[0] for s in struck}), "aside": self.piano.aside.tolist(),
                "touched": sorted(self.meter.touched), "unmet_Nm": player.unmet, **self.meter.read()}


def worst(sizes):
    """The largest, or nan if any is not a number: Python's max() drops those that come after a number."""
    return np.max(list(sizes), initial=0.0)


def flaws(found, late=LATE, uneven=UNEVEN, let_go=LET_GO):
    """What is wrong with the notes, and how far beyond its limit it is (1: at the limit; empty: all is well)."""
    heard, released = [n for n in found["notes"] if n], [t for t in found["releases"] if t is not None]
    size = {"missed notes": 10 * found["missed"], "extra notes": 5 * len(found["extra"]), "repeated": 5 * found["repeated"],
            "time": worst(abs(t - ONSET) / late for t, _ in heard),
            "speed": worst(abs(v / SPEED - 1) / uneven for _, v in heard),
            "release": 10 if len(released) < len(heard) else worst(abs(t - RELEASE) / let_go for t in released)}
    return {k: float(v) for k, v in size.items() if not v <= 1}


def strain(found):
    """The same for the body: joints beyond their range, a part inside another, a finger inside a key."""
    size = {"joint limit": found["over_rad"] / OVER, "body in itself": found["overlap_m"] / OVERLAP, "finger in key": found["penetration_m"] / DEEP}
    return {k: float(v) for k, v in size.items() if not v <= 1}


def well(found, **within):
    """All notes once, no other, struck and let go in time and at the wanted speed, by a body within its limits."""
    return not flaws(found, **within) and not strain(found)


def correct(found, chord, fingers):
    """Onsets, speeds, times to go up and places beside the middle of each key to ask for next."""
    onsets, speeds, lifts, aside = (list(found[k]) for k in ("onsets", "speeds", "lifts", "aside"))
    for i, note in enumerate(found["notes"]):
        if note is None:
            speeds[i] = min(FASTEST, 1.2 * speeds[i])
        else:
            onsets[i] = float(np.clip(onsets[i] - GAIN * (note[0] - ONSET), ONSET - 0.05, ONSET + 0.05))
            speeds[i] = float(np.clip(speeds[i] * (SPEED / max(note[1], 0.05)) ** GAIN, 0.1, FASTEST))
            late = 0.05 if found["releases"][i] is None else found["releases"][i] - RELEASE
            lifts[i] = float(np.clip(lifts[i] - GAIN * late, ONSET + 0.02, END - UP - 0.02))
    for wrong in {s[0] for s in found["extra"]}:
        for i, finger in enumerate(fingers):
            if (finger, wrong) in found["touched"]:
                step = ASIDE if wrong < chord[i] else -ASIDE
                aside[i] = float(np.clip(aside[i] + step, -FURTHEST, FURTHEST))
    return onsets, speeds, lifts, aside


def tune(name, fingers, seed=0):
    """Try a chord with these fingers. Keeps the try with the least arm effort among all that are played well at both time steps.

    All tries that count are played again with half the time step, in the order of their effort, until one is played well
    within the same limits as before (`strict`). The first that is played well within the wider limits of HALF is `kept`.
    All that were played again stay in `replays`, also those that broke off.
    """
    began, chord, tries = time.time(), CHORDS[name], []
    piano = BodyPiano(tuple(Place("r", f, n) for f, n in zip(fingers, chord)))
    starts = [{"begin": None, "aside": [0.0] * len(chord), "deeper": [0.0] * len(chord), "room": None}]
    starts += clear_starts(piano, STARTS - 1, seed=seed)
    for number, start in enumerate(starts):
        begin, deeper, hand = start["begin"], start["deeper"], None
        about = {"start": number, "deeper": deeper, "room_m": start["room"]}
        onsets, speeds, lifts, aside = [ONSET] * len(chord), [SPEED] * len(chord), [LIFT] * len(chord), start["aside"]
        for _ in range(ROUNDS):
            try:
                if hand is None or aside != hand.piano.aside.tolist():
                    hand = Hand(chord, fingers, aside, deeper, begin)
                found = hand.play(onsets, speeds, lifts)
            except (ArithmeticError, ValueError) as error:
                tries.append({**about, "aside": aside, "error": str(error)})
                break
            tries.append({**about, "well": well(found), **found})
            onsets, speeds, lifts, aside = correct(found, chord, fingers)
    kept = strict = None
    replays = []
    for t in sorted((t for t in tries if t.get("well")), key=lambda t: t["arm_effort"]):
        about = {"start": t["start"], "coarse_arm_effort": t["arm_effort"]}
        try:
            hand = Hand(chord, fingers, t["aside"], t["deeper"], starts[t["start"]]["begin"], timestep=0.0005)
            again = hand.play(t["onsets"], t["speeds"], t["lifts"])
            replays.append({**about, "well": well(again, **HALF), "strict": well(again), **again})
        except (ArithmeticError, ValueError) as error:
            replays.append({**about, "well": False, "strict": False, "error": str(error)})
        if kept is None and replays[-1]["well"]:
            kept = {**t, "fine_arm_effort": again["arm_effort"]}
        if replays[-1]["strict"]:
            strict = {**t, "fine_arm_effort": again["arm_effort"]}
            break
    muscles = [piano.model.actuator(i).name for i in np.flatnonzero(own_muscles(piano.model))]
    return {"chord": name, "fingers": list(fingers), "seed": seed, "muscles": muscles,
            "begin": [s["begin"] if s["begin"] is None else np.round(s["begin"], 5).tolist() for s in starts],
            "tries": tries, "kept": kept, "strict": strict, "replays": replays, "wall_s": round(time.time() - began, 1)}


def cases():
    return [(name, fingers, seed) for seed in SEEDS for name, chord in CHORDS.items() for fingers in combinations((1, 2, 3, 4, 5), len(chord))]


def main(path):
    path = Path(path)
    done = {(r["chord"], tuple(r["fingers"]), r["seed"]) for r in finished(path, REVISION)}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a", encoding="utf-8") as out:
        for future in as_completed([pool.submit(tune, *case) for case in cases() if case not in done]):
            r = future.result()
            out.write(json.dumps({"revision": REVISION, **r}) + "\n")
            out.flush()
            print(r["chord"], r["fingers"], r["seed"], r["kept"] and round(r["kept"]["arm_effort"], 3), r["wall_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
