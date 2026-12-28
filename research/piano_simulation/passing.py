"""Passages in which the right thumb passes under the hand (#227).

    python passing.py OUT.jsonl         # all cases; finished ones are skipped

A plan for the fingertips alone sends the thumb through the other fingers, because the shapes of the fingers do not collide in
this model. `guide` finds a way around them. As with the chords, what is asked of each finger is corrected after every try.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from body_piano import BodyPiano, Performer, Place, right_arm
from chord import FASTEST, GAIN, SPEED, Meter, strain, worst
from control import Stroke
from runs import finished, revision

PASSAGES = {"C D E F G A": (72, 74, 76, 77, 79, 81), "G A B C D E": (67, 69, 71, 72, 74, 76)}
FINGERS = (1, 2, 3, 1, 2, 3)
CASES = [("C D E F G A", ioi) for ioi in (0.3, 0.4, 0.5, 0.6)] + [("G A B C D E", 0.5)]      # and s from note to note
DRAWS, ROUNDS = 8, 4                # hands that go down a little elsewhere on their keys, and tries for each
SHIFT = 0.001                       # m, how far elsewhere, at most
ONSET, UNEVEN, LET_GO = 0.02, 0.2, 0.05     # s, share of SPEED, s: a note counts within these. A key is let go as the next one sounds
NOTE_FLAWS = {"missed notes", "extra notes", "time", "speed", "release"}
EVERY = 5                           # rows of the plan between two postures that are worked on
WIDTHS = (0.05,) * 6 + (0.04,) * 6 + (0.03,) * 6 + (0.02,) * 6    # s, how far each round evens out the way
SLIDE = 0.02                        # s, how far the way of the tips along and across the keys is evened out
DEEPEST = -0.012                    # m, how deep thumb and fingers may still overlap in the first round

WHITE = (0, 2, 4, 5, 7, 9, 11)
APART = 0.004                       # m, planned between the thumb and the other fingers
CLEAR = 0.004                       # m, idle fingertips above the tops of the black keys
OFF, TIGHT, BEYOND = 0.0005, 0.0005, 0.002     # m, m, rad: a posture of the plan may miss its tips, the room and the joint ranges by this
REFINE = 8                          # times that postures are added between two others where the way in between misses by more
FAR = 0.03                          # m, distances beyond this are not told apart
REVISION = revision("body.py", "body_piano.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py",
                    "model.py", "chord.py", "posture.py", "passing.py", budget=DRAWS * ROUNDS)


def guide(performer, log=None):
    """A posture for each time of a performer's plan.

    Starts from the plan that ignores that the thumb runs into the other fingers. Each round evens out the joints over time and
    then puts the tips back where they belong, with a little more room for the thumb.
    """
    piano, m = performer.body, performer.body.model
    performer.guide, apart, performer.apart = None, performer.apart, None
    path = performer._path()
    performer.apart = apart
    rows = np.unique(np.r_[np.arange(0, len(path), EVERY), len(path) - 1])
    at = m.jnt_qposadr[m.dof_jntid[np.flatnonzero(right_arm(m))]]
    kept = path[rows].copy()
    goals = np.array([tips(performer, q) for q in path])
    # That plan leaves open where on the key a finger slides while it goes down, and changes its mind abruptly.
    goals[:, :, :2] = gaussian_filter1d(goals[:, :, :2], SLIDE / performer.interval, axis=0, mode="nearest")
    ranges = piano.joint_ranges(path[0])
    low = piano.key_height - 0.01
    # Idle fingers stay above the black keys. Their knuckles do that, not the arm.
    over = piano.key_height + piano.keyboard.black_back_height + CLEAR
    give = performer.stroke + 0.1 * performer.travel
    playing = {(p.side, p.finger) for p in piano.places}
    for side in {p.side for p in piano.places}:
        give[[any(n == f"mcp{f}_flexion_{side}" and (side, f) not in playing for f in range(2, 6)) for n in piano.names]] = 1.0
    step = EVERY * performer.interval
    for number, width in enumerate(WIDTHS):
        share = min(1.0, (number + 1) / (len(WIDTHS) / 2))
        room = DEEPEST + (apart - DEEPEST) * share
        kept[:, at] = gaussian_filter1d(kept[:, at], width / step, axis=0, mode="nearest")
        for k, q in enumerate(kept):
            piano.expand(q)
            found = piano.reach(q, performer.first, goals[rows[k]], give, tolerance=1e-6, apart=room, over=low + (over - low) * share)
            if found is None:
                raise ArithmeticError(f"no way for the thumb at {performer.times[rows[k]]:.2f} s with {1000 * room:.0f} mm of room")
            kept[k] = found
        if log:
            speed = np.abs(np.gradient(kept[:, at], step, axis=0))
            log(number, round(1000 * room, 1), round(float(speed.max()), 1), round(performer.times[rows[int(speed.max(1).argmax())]], 2))
    for again in range(REFINE + 1):
        path[:, at] = CubicSpline(performer.times[rows], kept[:, at])(performer.times)
        for q in path:
            piano.expand(q)
        bad = misses(performer, path, goals, ranges, apart)
        if log:
            log("check", len(rows), int((bad > 1).sum()), round(float(bad.max()), 2))
        if (bad <= 1).all():
            return path
        if again == REFINE:
            break
        # Another posture where each stretch between two of them is worst. One that is itself wrong is put right again.
        ends = np.r_[rows, len(path)]
        worst_rows = [a + int(np.argmax(bad[a:b])) for a, b in zip(ends, ends[1:]) if not (bad[a:b] <= 1).all()]
        for row in worst_rows:
            found = piano.reach(path[row], performer.first, goals[row], give, tolerance=1e-6, apart=apart, over=over)
            if found is None:
                raise ArithmeticError(f"no way for the thumb at {performer.times[row]:.2f} s between two postures")
            path[row] = found
        rows = np.union1d(rows, worst_rows)
        kept = path[rows].copy()
    raise ArithmeticError(f"the way between the postures misses its limits {bad.max():.1f} times over at {performer.times[int(bad.argmax())]:.2f} s")


def tips(performer, q):
    performer.body.look(q)
    return np.array([performer.body.tip(i, performer.body.scratch) for i in performer.first])


def misses(performer, path, goals, ranges, apart):
    """How far every posture of a path misses its tips, the room for the thumb and the joint ranges (1: as far as it may)."""
    low, high, at = ranges
    found = [(np.linalg.norm(tips(performer, q) - goal, axis=1).max() / OFF, (apart - nearest(performer.body, q)) / TIGHT,
              max((low - q[at]).max(), (q[at] - high).max()) / BEYOND) for q, goal in zip(path, goals)]
    return np.nan_to_num(np.max(found, axis=1), nan=np.inf)


def first_asked(onsets, gap=0.06):
    return list(onsets), [SPEED] * len(onsets), [t + onsets[1] - onsets[0] - gap for t in onsets]


def passage(notes, start=0.4, ioi=0.4, gap=0.06, up=0.1, settle=0.1, asked=None):
    """(places, strokes, travels, seconds) for notes [(finger, MIDI number)] of the right hand going up white keys, one every `ioi` seconds.

    Each key is held until `gap` before the next one sounds. Once a thumb that has passed under sounds its key, the other
    fingers move on together and are over their next keys `settle` before the next note. A finger that has no note before or
    after that waits where it would play in a hand with a white key for each finger. asked: (onsets, speeds, times at which the
    fingers start up) to ask for instead of these.
    """
    onsets, scale = [start + i * ioi for i in range(len(notes))], [n for n in range(21, 109) if n % 12 in WHITE]
    if any(n not in scale for _, n in notes):
        raise ValueError("a passage goes over white keys")
    asked = asked or first_asked(onsets, gap)
    turns = [0] + [i for i, (finger, _) in enumerate(notes) if finger == 1 and i]
    if notes[0][0] != 1 or len(turns) == 1:
        raise ValueError("a passage starts with the thumb, which passes under at least once")
    places, strokes, travels = [], {}, {}
    for turn, end in zip(turns, turns[1:] + [len(notes)]):
        if len({finger for finger, _ in notes[turn:end]}) < end - turn:
            raise ValueError("each finger plays once at most before the thumb passes again")
    used = {finger for finger, _ in notes}
    for number, turn in enumerate(turns):
        end = turns[number + 1] if number + 1 < len(turns) else len(notes)
        window = onsets[turn] + up - gap, onsets[turn] + ioi - settle
        plays = {finger: i for i, (finger, _) in enumerate(notes) if turn <= i < end}
        for finger in sorted(used):
            place = len(places)
            if finger in plays:
                i = plays[finger]
                places.append(Place("r", finger, notes[i][1]))
                strokes[place] = [Stroke(finger, asked[0][i], asked[1][i], hold=asked[2][i] - asked[0][i], up=up)]
            else:
                places.append(Place("r", finger, scale[scale.index(notes[turn][1]) + finger - 1]))
            if number and finger != 1:
                travels[place] = window
    return tuple(places), strokes, travels, onsets[-1] + ioi


def placement(keyboard, places):
    """(aside, deeper) of the places: fingers in the middle of the gap between the black keys, and a thumb that has passed
    a little away from the finger that it passed."""
    aside, deeper, thumbs = np.zeros(len(places)), np.zeros(len(places)), 0
    for i, place in enumerate(places):
        if place.finger == 1:
            aside[i], deeper[i], thumbs = 0.002 * (thumbs > 0), -0.003, thumbs + 1
            continue
        middle, half = keyboard.middle(place.note), keyboard.white_width / 2
        left, right = middle - half, middle + half
        if keyboard.is_black(place.note - 1):
            left = max(left, keyboard.middle(place.note - 1) + keyboard.black_width / 2)
        if keyboard.is_black(place.note + 1):
            right = min(right, keyboard.middle(place.note + 1) - keyboard.black_width / 2)
        aside[i], deeper[i] = (left + right) / 2 - middle, {3: -0.005}.get(place.finger, 0.0)
    return aside, deeper


def play(notes, shift=None, guided=True, timestep=0.001, **timing):
    """Let the whole body play notes with a thumb that passes under. Returns what each key did and how the body fared.

    shift: (aside, deeper) in m that are added to `placement`, one value for each place.
    """
    places, strokes, travels, seconds = passage(notes, **timing)
    piano = BodyPiano(places, timestep=timestep)
    piano.aside[:], piano.deeper[:] = np.array(placement(piano.keyboard, places)) + (0 if shift is None else np.asarray(shift))
    performer = Performer(piano, piano.ready(aim=True), strokes, seconds, travels=travels, guide=guide if guided else None,
                          arm={"thumb": 1.0, "pro_sup": 1.0, "deviation": 1.0}, apart=APART if guided else None)
    planned = min(nearest(piano, q) for q in performer.path)
    meter = piano.step = Watch(piano)
    meter.look()
    performer.play()
    mujoco.mj_forward(piano.model, piano.data)
    meter.look()
    if not np.isfinite([[e.time, e.velocity] for e in piano.events]).all() or not np.isfinite(meter.room):
        raise FloatingPointError("a key or the thumb could not be measured")
    return {**{kind + "s": [(piano.keys[e.key], round(e.time, 5), round(e.velocity, 4)) for e in piano.events if e.kind == kind]
               for kind in ("onset", "release")},
            "planned_room_m": planned, "room_m": meter.room, "thumb_clear": meter.room > 0, **meter.read()}


def nearest(piano, q=None):
    """Least distance (m, negative: overlap, at most FAR) between the thumb and the other fingers of the right hand."""
    data = piano.data
    if q is not None:
        piano.look(q)
        data = piano.scratch
    thumb, others = piano.digits["r"]
    return min(mujoco.mj_geomDistance(piano.model, data, one, other, FAR, None) for one in thumb for finger in others for other in finger)


class Watch(Meter):
    """Also watches the room between the thumb and the other fingers. Their shapes do not collide in this model."""

    def clear(self):
        super().clear()
        self.room = FAR

    def look(self):
        super().look()
        self.room = float(np.minimum(self.room, nearest(self.piano)))


def flaws(found, notes, onsets):
    """What is wrong with a passage, and how far beyond its limit it is (1: at the limit; empty: all is well).

    The thumb must touch nothing: the 1 mm that other parts of the body may overlap is not granted to it.
    """
    keys, struck = [n for _, n in notes], found["onsets"]
    first = {key: (t, v) for key, t, v in reversed(struck)}
    ups = {key: t for key, t, _ in reversed(found["releases"])}
    heard = [(first[k], t) for k, t in zip(keys, onsets) if k in first]
    size = {"missed notes": 10 * (len(keys) - len(heard)), "extra notes": 5 * (len(struck) - len(heard)),
            "time": worst(abs(t - wanted) / ONSET for (t, _), wanted in heard),
            "speed": worst(abs(v / SPEED - 1) / UNEVEN for (_, v), _ in heard),
            "release": worst(abs(ups[k] - after) / LET_GO if k in ups else 10 for k, after in zip(keys, onsets[1:]))}
    size.update(strain(found))
    size["thumb in finger"] = 0.0 if found["room_m"] > 0 else 1.0 + max(1e-9, -found["room_m"] / 0.001)
    return {k: float(v) for k, v in size.items() if not v <= 1}


def counts(found):
    """Whether a try passed everything: the notes, the thumb and the body. The same rule for both time steps."""
    return found.get("flaws") == {}


def well_played(found):
    """Whether the notes are right and the thumb touches nothing, whatever the body had to do for it."""
    return "error" not in found and not (NOTE_FLAWS | {"thumb in finger"}) & set(found["flaws"])


def correct(found, notes, onsets, asked):
    """Onsets, speeds and times to start up to ask for next."""
    times, speeds, lifts = (list(a) for a in asked)
    first = {key: (t, v) for key, t, v in reversed(found["onsets"])}
    ups = {key: t for key, t, _ in reversed(found["releases"])}
    for i, (_, key) in enumerate(notes):
        if key in first and abs(first[key][0] - onsets[i]) < 0.05:
            times[i] = float(np.clip(times[i] - GAIN * (first[key][0] - onsets[i]), onsets[i] - 0.03, onsets[i] + 0.03))
            speeds[i] = float(np.clip(speeds[i] * (SPEED / max(first[key][1], 0.05)) ** GAIN, 0.15, FASTEST))
        if i + 1 < len(notes) and key in ups and abs(ups[key] - onsets[i + 1]) < 0.15:
            nominal = onsets[i + 1] - 0.06
            lifts[i] = float(np.clip(lifts[i] - GAIN * (ups[key] - onsets[i + 1]), nominal - 0.04, nominal + 0.04))
    return times, speeds, lifts


def attempt(name, ioi, draw):
    """One hand: ROUNDS tries. Those that count are played again with half the time step, by effort, until one counts there too.

    checks: the tries that do not count, though their notes are right and the thumb touches nothing, with half the time step.
    """
    began, notes, rng = time.time(), list(zip(FINGERS, PASSAGES[name])), np.random.default_rng([draw, round(1000 * ioi)])
    onsets = [0.4 + i * ioi for i in range(len(notes))]
    shift = rng.uniform(-SHIFT, SHIFT, (2, len(notes))) * (draw > 0)
    asked, tries, replays, checks = first_asked(onsets), [], [], []

    def once(asked, **more):
        try:
            found = play(notes, shift, ioi=ioi, asked=asked, **more)
            return {"asked": asked, "flaws": flaws(found, notes, onsets), **found}
        except (ArithmeticError, ValueError) as error:
            return {"asked": asked, "error": str(error)}

    for _ in range(ROUNDS):
        tries.append(once(asked))
        if "error" in tries[-1]:
            break
        asked = correct(tries[-1], notes, onsets, asked)
    for t in sorted(filter(counts, tries), key=lambda t: t["arm_effort"]):
        replays.append({"coarse_arm_effort": t["arm_effort"], **once(t["asked"], timestep=0.0005)})
        if counts(replays[-1]):
            break
    for t in tries:
        if well_played(t) and not counts(t):
            checks.append({"coarse_arm_effort": t["arm_effort"], **once(t["asked"], timestep=0.0005)})
    plain = once(first_asked(onsets), guided=False) if draw == 0 else None
    return {"passage": name, "ioi": ioi, "draw": draw, "shift": shift.tolist(), "tries": tries, "replays": replays, "checks": checks, "unguided": plain,
            "wall_s": round(time.time() - began, 1)}


def main(path):
    path, wanted = Path(path), [(*case, draw) for case in CASES for draw in range(DRAWS)]
    done = {(r["passage"], r["ioi"], r["draw"]) for r in finished(path, REVISION)}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a", encoding="utf-8") as out:
        for future in as_completed([pool.submit(attempt, *case) for case in wanted if case not in done]):
            r = future.result()
            out.write(json.dumps({"revision": REVISION, **r}) + "\n")
            out.flush()
            print(r["passage"], r["ioi"], r["draw"], [t.get("flaws", t.get("error")) for t in r["tries"]], len(r["replays"]), r["wall_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
