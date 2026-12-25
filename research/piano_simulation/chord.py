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
import re
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

import numpy as np                                                      # noqa: E402

from body_piano import ARM_JOINTS, HAND_JOINTS, WRIST_JOINTS, BodyPiano, Performer, Place, plain     # noqa: E402
from control import Stroke, moment_arms                                 # noqa: E402
from runs import finished, revision                                     # noqa: E402

CHORDS = {
    "C E G": (72, 76, 79), "E G C": (76, 79, 84), "G C E": (79, 84, 88), "D F# A": (74, 78, 81),
    "C E G Bb": (72, 76, 79, 82), "C C": (72, 84)}
# Whether the hand keeps its usual tilt, and how much further into the keys it is (m).
STARTS = ((True, 0.0), (True, 0.01), (False, 0.0), (False, 0.01))
ROUNDS = 8                                         # tries per start
ASIDE, FURTHEST = 0.003, 0.006                      # m, a step away from a neighbour key, and all steps together
ONSET, SPEED, END = 0.3, 0.25, 0.65                 # s, m/s, s
LIFT, UP, RELEASE = 0.4, 0.16, 0.48                 # s: a finger starts up, takes this long, and its key counts as let go
FASTEST = 0.5                                       # m/s, the most that a finger is asked for
LATE, UNEVEN = 0.005, 0.1                           # a chord counts within these: s, share of SPEED
TOGETHER = 0.05                                     # s, between the first and the last key that is let go
OVER = 0.05                                         # rad, how far a joint of the arm may go beyond its range
GAIN = 0.7                                          # share of an error that the next try corrects
REVISION = revision("body.py", "body_piano.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py",
                    "model.py", "chord.py", budget=len(STARTS) * ROUNDS)


class Meter:
    """Counts what the muscles of the right arm and hand do, and how far the simulation is strained."""

    def __init__(self, piano):
        self.piano, m = piano, piano.model
        names = [m.joint(j).name for j in m.dof_jntid]
        arm = np.array([not n.endswith("_l") and plain(n).startswith((*HAND_JOINTS, *WRIST_JOINTS, *ARM_JOINTS)) for n in names])
        # "flexion" starts the wrist's name and "flex_extension" the back's, so no trunk joint is among them.
        self.dofs, (self.low, self.high) = np.flatnonzero(arm), m.jnt_range[m.dof_jntid[arm]].T
        self.at, self.own = m.jnt_qposadr[m.dof_jntid[arm]], None
        self.arm, self.step = arm, piano.step
        self.clear()

        # Which key or finger of the right hand each shape belongs to.
        self.key, self.finger = {}, {}
        for shape in range(m.ngeom):
            body = m.body(m.geom_bodyid[shape]).name
            if body.startswith("key"):
                self.key[shape] = piano.keys[int(body[3:].split("_")[0])]
            elif body.endswith("thumb_r"):
                self.finger[shape] = 1
            elif (found := re.fullmatch(r"(?:(\d)proxph|(?:mid|dist)ph(\d))_r", body)):
                self.finger[shape] = int(found[1] or found[2])
        self.clear()

    def clear(self):
        self.effort = self.arm_effort = self.gave = self.took = self.over = self.deep = 0.0
        self.touched = set()                        # (finger, key)

    def __call__(self, excitation):
        events, d, dt = self.step(excitation), self.piano.data, self.piano.timestep
        if self.own is None:
            strength = np.abs(moment_arms(self.piano.model, d))
            self.own = strength[:, self.arm].max(1) > strength[:, ~self.arm].max(1)
        power = (d.actuator_force * d.actuator_velocity)[self.own]
        self.effort += float((d.act ** 2).sum()) * dt
        self.arm_effort += float((d.act[self.own] ** 2).sum()) * dt
        self.gave += float(np.clip(power, 0, None).sum()) * dt
        self.took += float(np.clip(-power, 0, None).sum()) * dt
        for one, other in d.contact.geom[:d.ncon].tolist():
            for key, finger in ((one, other), (other, one)):
                if key in self.key and finger in self.finger:
                    self.touched.add((self.finger[finger], self.key[key]))
        q = d.qpos[self.at]
        self.over = max(self.over, float(np.maximum(self.low - q, q - self.high).max()))
        self.deep = max(self.deep, float(-d.contact.dist.min(initial=0.0)))
        return events

    def read(self):
        return {"effort": self.effort, "arm_effort": self.arm_effort, "work_J": self.gave, "negative_work_J": self.took,
                "limit_overshoot": self.over, "penetration_m": self.deep}


class Hand:
    """One chord with one set of fingers at one place on the keys, ready to be played."""

    def __init__(self, chord, fingers, level=True, shift=0.0, aside=None, **body):
        self.chord = tuple(chord)
        self.piano = BodyPiano(tuple(Place("r", f, n) for f, n in zip(fingers, chord)), **body)
        for name in ("INTO_WHITE", "INTO_BLACK"):
            setattr(self.piano, name, getattr(BodyPiano, name) + shift)
        self.piano.INTO_WITH_THUMB = {f: into + shift for f, into in BodyPiano.INTO_WITH_THUMB.items()}
        self.fingers = tuple(fingers)
        if aside is not None:
            self.piano.aside[:] = aside
        self.ready = self.piano.ready(level=level, aim=True)
        self.meter = self.piano.step = Meter(self.piano)

    def play(self, onsets, speeds, lifts):
        """One try: what each key did, other keys that sounded, and what it cost."""
        strokes = {i: [Stroke(finger, float(t), float(v), hold=float(max(0.0, up - t)), up=UP)]
                   for i, (finger, t, v, up) in enumerate(zip(self.fingers, onsets, speeds, lifts))}
        player = Performer(self.piano, self.ready, strokes, END)
        self.meter.clear()
        player.play()
        struck = [(self.piano.keys[e.key], round(e.time, 5), round(e.velocity, 4))
                  for e in self.piano.events if e.kind == "onset"]
        notes = [next(((t, v) for key, t, v in struck if key == note), None) for note in self.chord]
        released = {self.piano.keys[e.key]: round(e.time, 5) for e in self.piano.events if e.kind == "release"}
        return {"onsets": [float(t) for t in onsets], "speeds": [float(v) for v in speeds], "lifts": [float(t) for t in lifts],
                "notes": notes, "releases": [released.get(note) for note in self.chord],
                "missed": notes.count(None), "extra": [s for s in struck if s[0] not in self.chord],
                "repeated": len(struck) - len({s[0] for s in struck}), "aside": self.piano.aside.tolist(),
                "touched": sorted(self.meter.touched), "unmet_Nm": player.unmet, **self.meter.read()}


def well(found, late=LATE, uneven=UNEVEN):
    """All notes once, no other, in time and at the wanted speed, and no joint far beyond its range."""
    if found["missed"] or None in found["releases"] or np.ptp(found["releases"]) > TOGETHER:
        return False
    return found["limit_overshoot"] <= OVER and not found["extra"] and not found["repeated"] and all(
        abs(t - ONSET) <= late and abs(v / SPEED - 1) <= uneven for t, v in found["notes"])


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


def tune(name, fingers):
    """Try a chord with these fingers. Keeps the try with the least arm effort among those that are played well."""
    began, chord, tries = time.time(), CHORDS[name], []
    for level, shift in STARTS:
        start, hand = {"level": level, "shift": shift}, None
        onsets, speeds, lifts, aside = ([value] * len(chord) for value in (ONSET, SPEED, LIFT, 0.0))
        for _ in range(ROUNDS):
            try:
                if hand is None or aside != hand.piano.aside.tolist():
                    hand = Hand(chord, fingers, level, shift, aside)
                found = hand.play(onsets, speeds, lifts)
            except (ArithmeticError, ValueError) as error:
                tries.append({**start, "aside": aside, "error": str(error)})
                break
            tries.append({**start, "well": well(found), **found})
            onsets, speeds, lifts, aside = correct(found, chord, fingers)
    kept = min((t for t in tries if t.get("well")), key=lambda t: t["arm_effort"], default=None)
    record = {"chord": name, "fingers": list(fingers), "tries": tries, "kept": kept, "half_step": None}
    if kept:
        hand = Hand(chord, fingers, kept["level"], kept["shift"], kept["aside"], timestep=0.0005)
        again = hand.play(kept["onsets"], kept["speeds"], kept["lifts"])
        record["half_step"] = {"well": well(again, 0.02, 0.2), **again}
    return {**record, "wall_s": round(time.time() - began, 1)}


def cases():
    return [(name, fingers) for name, chord in CHORDS.items() for fingers in combinations((1, 2, 3, 4, 5), len(chord))]


def main(path):
    path = Path(path)
    done = {(r["chord"], tuple(r["fingers"])) for r in finished(path, REVISION)}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a", encoding="utf-8") as out:
        for future in as_completed([pool.submit(tune, *case) for case in cases() if case not in done]):
            r = future.result()
            out.write(json.dumps({"revision": REVISION, **r}) + "\n")
            out.flush()
            print(r["chord"], r["fingers"], r["kept"] and round(r["kept"]["arm_effort"], 3), r["wall_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
