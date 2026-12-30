"""Passages in which the right thumb passes under the hand, or going down the hand over the thumb (#227).

    python passing.py OUT.jsonl [slips] [changed] [manners] [down]    # finished cases are skipped. The words: see `main`

A plan for the fingertips alone sends the thumb through the other fingers, because the shapes of the fingers do not collide in
this model. `guide` finds a way around them. As with the chords, what is asked of each finger is corrected after every try.
"""
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

from body_piano import BodyPiano, Performer, Place, right_arm, smooth
from chord import FASTEST, GAIN, SPEED, Meter, strain, worst
from control import Stroke
from extensor import SOFT, Slips
from keys import PARAMETERS
from runs import finished, revision

PASSAGES = {                        # [(finger, MIDI number)]
    "C D E F G A": list(zip((1, 2, 3, 1, 2, 3), (72, 74, 76, 77, 79, 81))),
    "G A B C D E": list(zip((1, 2, 3, 1, 2, 3), (67, 69, 71, 72, 74, 76))),
    "C D E F G A B C": list(zip((1, 2, 3, 1, 2, 3, 4, 5), (72, 74, 76, 77, 79, 81, 83, 84))),
    "G A B C D E F G": list(zip((1, 2, 3, 1, 2, 3, 4, 5), (67, 69, 71, 72, 74, 76, 77, 79))),
    "C D E F G A B": list(zip((1, 2, 3, 4, 1, 2, 3), (72, 74, 76, 77, 79, 81, 83))),
    "G A B C D E F": list(zip((1, 2, 3, 4, 1, 2, 3), (67, 69, 71, 72, 74, 76, 77))),
}


def backwards(name):
    return " ".join(reversed(name.split()))


PASSAGES.update({backwards(name): notes[::-1] for name, notes in list(PASSAGES.items())})       # the same keys and fingers, going down
CASES = [(name, ioi) for name, tempi in (("C D E F G A B C", (0.3, 0.4, 0.5)), ("G A B C D E F G", (0.5,)), ("C D E F G A", (0.3, 0.4, 0.5, 0.6)),
                                         ("G A B C D E", (0.5,)), ("C D E F G A B", (0.4, 0.5)), ("G A B C D E F", (0.5,)))
         for ioi in tempi]          # s from note to note
MANNERED = CASES[1]                 # the passage that is also played in the other manners
LOUD = 0.4                          # m/s
MANNERS = {                         # (speed of note i of n in m/s, seconds that its key is held, for `ioi` s from note to note)
    "even": lambda i, n, ioi: (SPEED, ioi),
    "soft": lambda i, n, ioi: (0.15, ioi),
    "loud": lambda i, n, ioi: (LOUD, ioi),
    "growing": lambda i, n, ioi: (0.15 + 0.25 * i / (n - 1), ioi),
    "detached": lambda i, n, ioi: (SPEED, 0.6 * ioi),
    "accented": lambda i, n, ioi: (0.2 if i % 2 else 0.35, ioi if i % 2 else 0.6 * ioi),
}
START = 0.4                         # s, when the first note sounds
DRAWS, ROUNDS = 8, 4                # hands that go down a little elsewhere on their keys, and tries for each
SHIFT = 0.001                       # m, how far elsewhere, at most
ONSET, UNEVEN, LET_GO = 0.02, 0.2, 0.05     # s, share of the wanted speed, s: a note counts within these
NOTE_FLAWS = {"missed notes", "extra notes", "time", "speed", "release"}
EVERY = 5                           # rows of the plan between two postures that are worked on
ARM = ("elv_angle_r", "shoulder_elv_r", "shoulder_rot_r", "elbow_flexion_r", "pro_sup_r")
CURVED, EASE = 0.9, 2.0             # rad, s: the little finger's middle joint is planned at least so bent, after that time
STEPS = 24                          # of the search for a calm way
HEAVY, LIGHT = 5.0, 100.0           # rad/s^2, accelerations that count as small for the arm and for hand and fingers
EARLY = 0.003                       # m, room beyond what is asked at which the search already looks at two shapes
INNER, CAREFUL = 6, 0.05            # times that a step is worked out anew, for what comes to matter by it, and rad that count as a long step
NEAR, BENT = 1e-4, 1e-3             # m, rad, that count as small: misses of tips and room, joints beyond their range
HOME, FIRM = 0.5, 0.05              # rad, the same for the distance from the first plan, and for that joint of the little finger
THROUGH = 0.5                       # for a note of LOUD: share of the time to the let-off for which a finger that came to its key still goes down on it
SLIDE = 0.02                        # s, how far the way of the tips along and across the keys is evened out
THUMB_UP = 0.2                      # s, in which the thumb comes up. Faster, its muscles cannot stop it before it hits the index finger
LAG = 10                            # rows of the plan by which a finger that comes up may stay behind the first plan
GENTLE = 0.3                        # like GAIN, for when a finger starts up: with more, a key comes up early and late by turns
WEIGHT = PARAMETERS["downweight_lowest"]["value"]       # N, enough to push down any key
# s before a note is wanted, and after its key should be let go, in which its finger may be on that key: to get ready, and to
# leave it (a key may come up 50 ms late, and the finger has to come up from it). At any other time it has no business there.
READY, LEAVE = 0.1, 0.1
AFTER = 0.1                         # s, played on after the last key should be up
EARLIEST = 0.12                     # s, how much sooner than planned a finger may start up, for a key that comes up late
DEEPEST = -0.012                    # m, how deep thumb and fingers may still overlap when the search starts

TIP, BESIDE = 0.007, 0.0025          # m, half as wide as a fingertip, and its room to a white key on the right
WHITE = (0, 2, 4, 5, 7, 9, 11)
APART = 0.004                       # m, planned between the thumb and the other fingers
LEANT = 0.003                       # m, further to the right for the thumb that ends a way down
CLEAR = 0.004                       # m, idle fingertips above the tops of the black keys
OFF, TIGHT, BEYOND = 0.0005, 0.0005, 0.002     # m, m, rad: a posture of the plan may miss its tips, the room and the joint ranges by this
REFINE = 8                          # times that postures are added between two others where the way in between misses by more
FAR = 0.03                          # m, distances beyond this are not told apart
STEP = 0.0005                       # s, time step. With 1 ms the slips of the tendons shake
REVISION = revision("body.py", "extensor.py", "body_piano.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py",
                    "model.py", "chord.py", "posture.py", "passing.py", budget=DRAWS * ROUNDS)


def guide(performer, held=None, log=None, tight=None):
    """A posture for each time of a performer's plan.

    Starts from the plan that ignores that the thumb runs into the other fingers, and looks for the calmest way near it that keeps
    the tips where they belong and leaves room for the thumb.

    held: {finger: [(s, s)]} when a finger has to be at its place. In between it may be anywhere above the keys. Others always have to.
    tight: the slips that idle end joints are planned to be held by, if any.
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
    # Idle fingers stay above the black keys. Their knuckles do that, not the arm.
    over = piano.key_height + piano.keyboard.black_back_height + CLEAR
    floors, wide = np.full((2, *goals.shape[:2]), np.nan)
    for j, finger in enumerate(piano.places[i].finger for i in performer.first):
        if finger in (held or {}):
            here = np.any([(performer.times >= a) & (performer.times <= b) for a, b in held[finger]] or [np.zeros(len(path), bool)], axis=0)
            # That plan pulls the tip towards the player as the key goes down. On the key it stays where it touches it.
            # The same just before and after, because the postures there count for the way to and from the key.
            for a, b in held[finger]:
                on = np.flatnonzero((performer.times >= a) & (performer.times <= b))
                first, last = on[0], on[-1]
                goals[max(first - 2 * EVERY, 0):last + 2 * EVERY + 1, j, 1] = goals[first, j, 1]
                goals[last:last + 2 * EVERY + 1, j, 0] = goals[last, j, 0]
            floors[:, j] = np.where(here, np.nan, minimum_filter1d(goals[:, j, 2], 2 * LAG + 1))
            wide[:, j] = np.where(maximum_filter1d(here, 2 * EVERY + 1), np.nan, floors[:, j])
    give = performer.stroke + 0.1 * performer.travel
    playing = {(p.side, p.finger) for p in piano.places}
    for side in {p.side for p in piano.places}:
        give[[any(n == f"mcp{f}_flexion_{side}" and (side, f) not in playing for f in range(2, 6)) for n in piano.names]] = 1.0
    kept = calmest(performer, kept, goals[rows], wide[rows], ranges, apart, over, log, tight)
    for again in range(REFINE + 1):
        path[:, at] = CubicSpline(performer.times[rows], kept[:, at])(performer.times)
        for q in path:
            piano.expand(q)
        bad = misses(performer, path, goals, ranges, apart, floors, over)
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
            found = piano.reach(path[row], performer.first, goals[row], give, tolerance=1e-6, apart=apart, over=over, floors=floors[row])
            if found is None:
                raise ArithmeticError(f"no way for the thumb at {performer.times[row]:.2f} s between two postures")
            path[row] = found
        rows = np.union1d(rows, worst_rows)
        kept = path[rows].copy()
    raise ArithmeticError(f"the way between the postures misses its limits {bad.max():.1f} times over at {performer.times[int(bad.argmax())]:.2f} s")


def calmest(performer, kept, goals, floors, ranges, apart, over, log=None, tight=None):
    """The calmest way near `kept`: least squares over all its postures at once.

    What counts, each in units of what is thought small: accelerations of the joints, misses of the tips, lack of room for the
    thumb, sunk fingertips, joints beyond their range, end joints straighter than the tendons can hold them, and a little the
    distance from where the way began.
    """
    piano, m, n = performer.body, performer.body.model, len(kept)
    mine = np.flatnonzero(right_arm(m)[piano.free])
    at = m.jnt_qposadr[m.dof_jntid[np.asarray(piano.free)[mine]]]
    size, step, begin, kept = len(at), EVERY * performer.interval, kept[:, at].copy(), kept.copy()
    calm = np.array([1 / (HEAVY if m.joint(int(j)).name in ARM else LIGHT) for j in m.dof_jntid[np.asarray(piano.free)[mine]]]) ** 2 / step ** 4
    # The first plan has a straight little finger. That one gives way when it presses.
    home = np.full(size, HOME)
    middle = np.array([m.joint(int(j)).name.startswith("pm5") for j in m.dof_jntid[np.asarray(piano.free)[mine]]])
    eased = smooth(np.arange(n) * step / EASE)
    begin[:, middle] += eased[:, None] * np.maximum(CURVED - begin[:, middle], 0)
    home[middle] = FIRM
    second = np.diff(np.eye(n), 2, axis=0)
    second = second.T @ second                    # of which only five diagonals are not zero
    low, high, limited = ranges
    low, high = (np.array([dict(zip(limited, side)).get(j, end) for j in at]) for side, end in ((low, -np.inf), (high, np.inf)))
    fingers = [piano.places[i].finger for i in performer.first]
    free = [{f for f, floor in zip(fingers, row) if not np.isnan(floor)} for row in floors]
    for number in range(STEPS):
        share = min(1.0, (number + 1) / (STEPS / 2))
        room, bottom = DEEPEST + (apart - DEEPEST) * share, piano.key_height - 0.01
        rows = []                                 # for each posture: slopes, what is missing, and whether it only matters if positive
        for k, q in enumerate(kept):
            piano.look(q)
            d, G = piano.scratch, piano.tangent(q)[:, mine]
            J, miss, oneway = [], [], []
            for j, i in enumerate(performer.first):
                off, slopes = goals[k, j] - piano.tip(i, d), piano.tip_slopes(i, d) @ G
                if np.isnan(floors[k, j]):
                    J.extend(slopes)
                    miss.extend(off)
                    oneway.extend([False] * 3)
                else:
                    J.append(slopes[2])
                    miss.append(bottom + (floors[k, j] - bottom) * share - piano.tip(i, d)[2])
                    oneway.append(True)
            early = [(short - EARLY, slope) for short, slope in piano.crowded(performer.first, d, room + EARLY)]
            for short, slope in early + piano.sunk(performer.first, d, bottom + (over - bottom) * share):
                J.append(slope @ G)
                miss.append(short)
                oneway.append(True)
            if tight:
                # A key pushes the end joint straight, so only fingers in the air are held to this.
                for finger, short, slope in tight.stretched(q):
                    if finger not in free[k]:
                        continue
                    J.append(slope @ G * NEAR / SOFT * eased[k])
                    miss.append(short * NEAR / SOFT * eased[k])
                    oneway.append(True)
            rows.append((np.array(J) / NEAR, np.array(miss) / NEAR, np.array(oneway)))
        x, change = kept[:, at], np.zeros((n, size))
        for _ in range(INNER):                    # which one-way rows matter depends on the step itself
            blocks, pull = np.zeros((n, size, size)), np.zeros((n, size))
            for k, (J, miss, oneway) in enumerate(rows):
                on = ~oneway | (miss - J @ change[k] > 0)
                blocks[k], pull[k] = J[on].T @ J[on], J[on].T @ miss[on]
            beyond = np.where(x + change < low, low - x, np.where(x + change > high, high - x, 0))
            outside = (x + change < low) | (x + change > high)
            diagonal = outside / BENT ** 2 + 1 / home ** 2 + 1 / CAREFUL ** 2
            pull += beyond * outside / BENT ** 2 + (begin - x) / home ** 2 - calm * (second @ x)
            band = np.zeros((3 * size, n * size))
            for a in range(size):
                for b in range(a, size):
                    band[b - a, a::size] = blocks[:, b, a]
            for far in (0, 1, 2):
                band[far * size, : (n - far) * size] += np.outer(np.diag(second, far), calm).ravel()
            band[0] += diagonal.ravel()
            change = solveh_banded(band, pull.ravel(), lower=True).reshape(n, size)
        change *= 0.2 / max(0.2, np.abs(change).max())
        kept[:, at] += change
        for q in kept:
            piano.expand(q)
        if log:
            jolt = np.abs(np.diff(kept[:, at], 2, axis=0) / step ** 2).max()
            log(number, round(1000 * room, 1), round(float(np.abs(change).max()), 4), round(float(jolt)))
    return kept


def tips(performer, q):
    performer.body.look(q)
    return np.array([performer.body.tip(i, performer.body.scratch) for i in performer.first])


def misses(performer, path, goals, ranges, apart, floors=None, over=None):
    """How far every posture of a path misses its tips, the least height of the idle fingers, the room for the thumb and the
    joint ranges (1: as far as it may)."""
    low, high, at = ranges
    floors = np.full(np.shape(goals)[:2], np.nan) if floors is None else floors

    def off(q, goal, floor):
        now = tips(performer, q)
        return np.where(np.isnan(floor), np.linalg.norm(now - goal, axis=1), floor - now[:, 2]).max()

    def sunk(q):
        if over is None:
            return 0.0
        performer.body.look(q)
        return max((short for short, _ in performer.body.sunk(performer.first, performer.body.scratch, over)), default=0.0)

    found = [(off(q, goal, floor) / OFF, sunk(q) / OFF, (apart - nearest(performer.body, q)) / TIGHT,
              max((low - q[at]).max(), (q[at] - high).max()) / BEYOND) for q, goal, floor in zip(path, goals, floors)]
    return np.nan_to_num(np.max(found, axis=1), nan=np.inf)


def needed(places, strokes, travels):
    """{finger: [(s, s)]} when each finger but the thumb has to be at its place: from its arrival there until it starts up again."""
    held = {place.finger: [] for place in places if place.finger != 1}
    for i, group in strokes.items():
        if places[i].finger != 1:
            held[places[i].finger].append((travels[i][1] if i in travels else -np.inf, max(s.onset + s.hold for s in group)))
    return held


# What a passage should sound like, one value per note: when it sounds (s), speed of the key (m/s), when its key is let go (s)
Wanted = namedtuple("Wanted", "onsets speeds ends")


def wanted(count, ioi, manner="even"):
    onsets = [START + i * ioi for i in range(count)]
    speeds, held = zip(*(MANNERS[manner](i, count, ioi) for i in range(count)))
    return Wanted(onsets, list(speeds), [t + h for t, h in zip(onsets, held)])


def first_asked(goal, gap=0.06):
    """(onsets, speeds, times at which the fingers start up) for the first try: a key comes up about `gap` after its finger starts."""
    return list(goal.onsets), list(goal.speeds), [t - gap for t in goal.ends]


def goal_of(asked, gap=0.06):
    """What a passage is to sound like if `asked` is its first try, the other way round than `first_asked`."""
    return Wanted(list(asked[0]), list(asked[1]), [t + gap for t in asked[2]])


def passage(notes, start=START, ioi=0.4, gap=0.06, up=0.1, settle=0.1, asked=None, thumb_up=THUMB_UP):
    """(places, strokes, travels, seconds) for notes [(finger, MIDI number)] of the right hand going up or down white keys, one every `ioi` seconds.

    Unless asked otherwise, each finger starts up `gap` before the next key sounds. Once a thumb that has passed under sounds its key, the other
    fingers move on together and are over their next keys `settle` before the next note. A finger that has no note before or
    after that waits where it would play in a hand with a white key for each finger. asked: (onsets, speeds, times at which the
    fingers start up) to ask for instead of these. up: s, in which a finger comes up; the thumb takes thumb_up.
    """
    onsets, scale = [start + i * ioi for i in range(len(notes))], [n for n in range(21, 109) if n % 12 in WHITE]
    if any(n not in scale for _, n in notes):
        raise ValueError("a passage goes over white keys")
    asked = asked or first_asked(Wanted(onsets, [SPEED] * len(notes), [t + ioi for t in onsets]), gap)
    down, thumbs = notes[0][1] > notes[-1][1], [i for i, (finger, _) in enumerate(notes) if finger == 1]
    # Where the hand gets a new place: going up with a thumb that has passed under, going down after a thumb over which the others pass
    turns = [0] + [i + down for i in thumbs[:-1]] if down else thumbs
    if len(thumbs) < 2 or notes[-1 if down else 0][0] != 1:
        raise ValueError("a passage starts with the thumb, or going down ends with it, and passes it at least once")
    places, strokes, travels = [], {}, {}
    for turn, end in zip(turns, turns[1:] + [len(notes)]):
        if len({finger for finger, _ in notes[turn:end]}) < end - turn:
            raise ValueError("each finger plays once at most before the thumb passes again")
    used = set(range(1, 6)) if down else {finger for finger, _ in notes}     # going down, fingers without a note would sink onto keys
    for number, turn in enumerate(turns):
        end = turns[number + 1] if number + 1 < len(turns) else len(notes)
        thumb = onsets[turn - down]                 # the others go to their places while it plays
        window = thumb + up - gap, thumb + ioi - settle
        lowest = min(n for _, n in notes[turn:end])
        plays = {finger: i for i, (finger, _) in enumerate(notes) if turn <= i < end}
        for finger in sorted(used):
            place = len(places)
            if finger in plays:
                i = plays[finger]
                places.append(Place("r", finger, notes[i][1]))
                strokes[place] = [Stroke(finger, asked[0][i], asked[1][i], hold=asked[2][i] - asked[0][i],
                                         up=thumb_up if finger == 1 else up)]
            else:
                places.append(Place("r", finger, scale[scale.index(lowest) + finger - 1]))
            if number and finger != 1:
                travels[place] = window
    return tuple(places), strokes, travels, onsets[-1] + ioi + AFTER


def momentum(places, strokes, notes, goal):
    """{place: share} for `Performer`: a finger that has just come to its key goes into it without a stop, the more so the louder the
    note. From rest on the key, a thumb that has just passed under cannot make it fast enough. Up to SPEED it can, and stopping
    on the key first makes the speed surer. How loud is what the note should sound like (goal), not the speed that a try asks for: that one
    is corrected from try to try, and the way into the key would change with it."""
    wanted = {tuple(note): speed for note, speed in zip(notes, goal.speeds)}
    return {place: THROUGH * float(np.clip((wanted[places[place].finger, places[place].note] - SPEED) / (LOUD - SPEED), 0, 1)) for place in strokes}


def placement(keyboard, places, clear=True, little=False):
    """(aside, deeper) of the places: fingers in the middle of the gap between the black keys but clear of the next white keys,
    and a thumb that has passed a little away from the finger that it passed. After the ring finger it reaches so far that it
    slips off the front of a key unless it goes down further in. There is little more room between two black keys than a fingertip
    needs, so the middle and ring fingers play in front of them once no thumb has to pass there any more. clear=False: without regard
    to the next white keys and the black keys, and with less room between the thumb and the key before it.
    Going down, the hand has the same places the other way round, but for two that would press the key on the left as well: the thumb
    that ends the way is LEANT further to the right, and a little finger that starts it (little=True) as far as it can be."""
    turned = [place.note for place in places if place.finger == 1]
    if turned[0] > turned[-1]:
        size = len({place.finger for place in places})
        order = [i for start in range(0, len(places), size) for i in range(len(places) - size - start, len(places) - start)]
        aside, deeper = (x[np.argsort(order)] for x in placement(keyboard, [places[i] for i in order], clear))
        for i, place in enumerate(places):
            if place.finger == 1 and place.note == turned[-1]:
                aside[i] += LEANT
            if place.finger == 5 and i < size and little:
                aside[i] = keyboard.white_width / 2 + keyboard.gap - TIP - BESIDE
        return aside, deeper
    aside, deeper, thumbs = np.zeros(len(places)), np.zeros(len(places)), []
    for i, place in enumerate(places):
        if place.finger == 1:
            far = thumbs and sum(not keyboard.is_black(n) for n in range(thumbs[-1], place.note)) > 3
            aside[i], deeper[i] = (0.004, 0.007) if far else ((0.004 if clear else 0.002) * bool(thumbs), -0.003)
            thumbs.append(place.note)
            continue
        middle, half = keyboard.middle(place.note), keyboard.white_width / 2
        left, right = middle - half, middle + half
        if keyboard.is_black(place.note - 1):
            left = max(left, keyboard.middle(place.note - 1) + keyboard.black_width / 2)
        if keyboard.is_black(place.note + 1):
            right = min(right, keyboard.middle(place.note + 1) - keyboard.black_width / 2)
        passed = any(later.finger == 1 for later in places[i:])                         # by a thumb, under this finger
        room = half + keyboard.gap - TIP - BESIDE                                       # to either side, clear of the next white keys
        # The hand leans to the right over a thumb that passes, and with it the finger, away from the key on the left.
        aside[i] = np.clip((left + right) / 2 - middle, -np.inf if passed or not clear else -room, room if clear else np.inf)
        deeper[i] = ({3: -0.011, 4: -0.01} if clear and not passed else {3: -0.005}).get(place.finger, 0.0)
    return aside, deeper


def play(notes, shift=None, guided=True, timestep=STEP, slips=True, changed=True, goal=None, **timing):
    """Let the whole body play notes with a thumb that passes under. Returns what each key did and how the body fared.

    shift: (aside, deeper) in m that are added to `placement`, one value for each place. slips: see extensor.py.
    changed: with the changes to the plan of #377: idle end joints planned as the slips can hold them (also when `slips` is
    False), fingers clear of the keys beside their own (see `placement`), a thumb that comes up more slowly, and fingers that go into
    the key of a loud note without a stop on it (see `momentum`).
    goal: when the notes are wanted, to tell which touches of the keys belong to them, and how loud. Without it, what is `asked` is
    taken for what is wanted, so give it with an `asked` that has been corrected.
    """
    places, strokes, travels, seconds = passage(notes, **({} if changed else {"thumb_up": 0.1}), **timing)
    if goal is None:
        asked = timing.get("asked")
        goal = goal_of(asked, timing.get("gap", 0.06)) if asked else wanted(len(notes), timing.get("ioi", 0.4))
    piano = BodyPiano(places, timestep=timestep, slips=slips)
    piano.aside[:], piano.deeper[:] = np.array(placement(piano.keyboard, places, clear=changed, little=notes[0][0] == 5)) + (0 if shift is None else np.asarray(shift))
    tight = (piano.slips or Slips(piano.model)) if changed else None
    around = partial(guide, held=needed(places, strokes, travels), tight=tight) if guided else None
    performer = Performer(piano, piano.ready(aim=True), strokes, seconds, travels=travels, guide=around,
                          arm={"thumb": 1.0, "pro_sup": 1.0, "deviation": 1.0}, apart=APART if guided else None,
                          through=momentum(places, strokes, notes, goal) if changed else None)
    planned = min(nearest(piano, q) for q in performer.path)
    meter = piano.step = Watch(piano, allowed(notes, goal))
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


def allowed(notes, goal):
    """{(finger, key): [(from, to)]}: when a finger may be on a key, from the notes that it plays there."""
    found = {}
    for note, onset, end in zip(notes, goal.onsets, goal.ends):
        found.setdefault(tuple(note), []).append((onset - READY, end + LEAVE))
    return found


class Watch(Meter):
    """Also watches the room between the thumb and the other fingers, whose shapes do not collide in this model, what the slips
    of the tendons add to the work of the muscles, and which fingers touch a key when they have no note there (see `allowed`)."""

    def __init__(self, piano, allowed=None):
        self.allowed = allowed or {}
        super().__init__(piano)

    def clear(self):
        super().clear()
        self.room = FAR
        self.slip_work = np.zeros(4)
        self.strays = {}        # (finger, key): [s of contact, s in which it presses down with WEIGHT or more, largest force, largest force down]

    def __call__(self, excitation):
        time = self.piano.data.time                 # of the contacts that the step works out
        events, piano, d = super().__call__(excitation), self.piano, self.piano.data
        if piano.slips:
            power, added = d.actuator_force * d.actuator_velocity, np.zeros(piano.model.nu)
            added[piano.slips.muscles] = piano.slips.power
            added, both = added[self.own], (power + added)[self.own]
            self.slip_work += [np.clip(x, 0, None).sum() * piano.timestep for x in (added, -added, both, -both)]
        now = {}
        for i, (one, other) in enumerate(d.contact.geom[:d.ncon].tolist()):
            for key, finger, way in (one, other, -1), (other, one, 1):          # the force is that of the first on the second
                pair = self.finger.get(finger), self.key.get(key)
                if None not in pair and not any(a <= time <= b for a, b in self.allowed.get(pair, ())):
                    force = np.zeros(6)
                    mujoco.mj_contactForce(piano.model, d, i, force)
                    now[pair] = now.get(pair, 0) + way * d.contact.frame[i].reshape(3, 3).T @ force[:3]
        for pair, force in now.items():
            self.stray(pair, float(np.linalg.norm(force)), float(-force[2]))
        return events

    def stray(self, pair, force, down):
        """One step in which a finger touches a key where it has no note at that time."""
        found, step = self.strays.setdefault(pair, [0.0] * 4), self.piano.timestep
        found[:] = found[0] + step, found[1] + step * (down >= WEIGHT), np.maximum(found[2], force), np.maximum(found[3], down)

    def read(self):
        """strays: (finger, key, whether it plays that key at another time, s of contact, s in which it presses down with WEIGHT or
        more, largest force in N, largest force down in N), only for the time in which the finger has no note on that key.
        slip_: what the slips add to and take from the work of the muscles on the joints. joint_: that work with the slips."""
        names = "slip_work_J", "slip_negative_work_J", "joint_work_J", "joint_negative_work_J"
        found = {**super().read(), "strays": [(*pair, pair in self.allowed, *(round(float(x), 5) for x in v)) for pair, v in sorted(self.strays.items())]}
        return {**found, **(dict(zip(names, self.slip_work.tolist())) if self.piano.slips else {})}

    def look(self):
        super().look()
        self.room = float(np.minimum(self.room, nearest(self.piano)))


def flaws(found, notes, goal):
    """What is wrong with a passage, and how far beyond its limit it is (1: at the limit; empty: all is well).

    The thumb must touch nothing: the 1 mm that other parts of the body may overlap is not granted to it.
    """
    keys, struck = [n for _, n in notes], found["onsets"]
    first = {key: (t, v) for key, t, v in reversed(struck)}
    ups = {key: t for key, t, _ in reversed(found["releases"])}
    heard = [(first[k], want) for k, *want in zip(keys, goal.onsets, goal.speeds) if k in first]
    size = {"missed notes": 10 * (len(keys) - len(heard)), "extra notes": 5 * (len(struck) - len(heard)),
            "time": worst(abs(t - time) / ONSET for (t, _), (time, _) in heard),
            "speed": worst(abs(v / speed - 1) / UNEVEN for (_, v), (_, speed) in heard),
            "release": worst(abs(ups[k] - after) / LET_GO if k in ups else 10 for k, after in zip(keys, goal.ends))}
    size.update(strain(found))
    size["thumb in finger"] = 0.0 if found["room_m"] > 0 else 1.0 + max(1e-9, -found["room_m"] / 0.001)
    return {k: float(v) for k, v in size.items() if not v <= 1}


def counts(found):
    """Whether a try passed everything: the notes, the thumb and the body. The same rule for both time steps."""
    return found.get("flaws") == {}


def well_played(found):
    """Whether the notes are right and the thumb touches nothing, whatever the body had to do for it."""
    return "error" not in found and not (NOTE_FLAWS | {"thumb in finger"}) & set(found["flaws"])


def correct(found, notes, goal, asked):
    """Onsets, speeds and times to start up to ask for next."""
    times, speeds, lifts = (list(a) for a in asked)
    first = {key: (t, v) for key, t, v in reversed(found["onsets"])}
    ups, (onsets, aims, ends) = {key: t for key, t, _ in reversed(found["releases"])}, goal
    for i, (_, key) in enumerate(notes):
        if key in first and abs(first[key][0] - onsets[i]) < 0.05:
            times[i] = float(np.clip(times[i] - GAIN * (first[key][0] - onsets[i]), onsets[i] - 0.03, onsets[i] + 0.03))
            speeds[i] = float(np.clip(speeds[i] * (aims[i] / max(first[key][1], 0.05)) ** GAIN, 0.6 * aims[i], FASTEST))
        if key in ups and abs(ups[key] - ends[i]) < 0.25:
            nominal = ends[i] - 0.06
            lifts[i] = float(np.clip(lifts[i] - GENTLE * (ups[key] - ends[i]), nominal - EARLIEST, nominal + 0.04))
    return times, speeds, lifts


def attempt(name, ioi, draw, manner="even", slips=True, changed=True):
    """One hand: ROUNDS tries. Those that count are all played again with half the time step, by effort.

    checks: the tries that do not count, though their notes are right and the thumb touches nothing, with half the time step.
    """
    began, notes, rng = time.time(), PASSAGES[name], np.random.default_rng([draw, round(1000 * ioi)])
    goal = wanted(len(notes), ioi, manner)
    shift = rng.uniform(-SHIFT, SHIFT, (2, len(passage(notes)[0]))) * (draw > 0)
    asked, tries, replays, checks = first_asked(goal), [], [], []

    def once(asked, **more):
        try:
            found = play(notes, shift, ioi=ioi, asked=asked, slips=slips, changed=changed, goal=goal, **more)
            return {"asked": asked, "flaws": flaws(found, notes, goal), **found}
        except (ArithmeticError, ValueError) as error:
            return {"asked": asked, "error": str(error)}

    for _ in range(ROUNDS):
        tries.append(once(asked))
        if "error" in tries[-1]:
            break
        asked = correct(tries[-1], notes, goal, asked)
    for t in sorted(filter(counts, tries), key=lambda t: t["arm_effort"]):
        replays.append({"coarse_arm_effort": t["arm_effort"], **once(t["asked"], timestep=STEP / 2)})
    for t in tries:
        if well_played(t) and not counts(t):
            checks.append({"coarse_arm_effort": t["arm_effort"], **once(t["asked"], timestep=STEP / 2)})
    plain = once(first_asked(goal), guided=False) if draw == 0 and manner == "even" else None
    return {"passage": name, "ioi": ioi, "manner": manner, "draw": draw, "slips": slips, "changed": changed, "shift": shift.tolist(), "tries": tries, "replays": replays, "checks": checks, "unguided": plain,
            "wall_s": round(time.time() - began, 1)}


def main(path, *words):
    """words: `slips` and `changed` are left out if named; `manners`: the passage of MANNERED in every other manner, not CASES;
    `down`: the same going down."""
    options = {name: name not in words for name in ("slips", "changed")}
    if set(words) - {*options, "manners", "down"}:
        raise SystemExit("words: slips, changed, manners, down")
    manners = [name for name in MANNERS if name != "even"] if "manners" in words else ["even"]
    path, cases = Path(path), [MANNERED] if "manners" in words else CASES
    if "down" in words:
        cases = [(backwards(name), ioi) for name, ioi in cases]
    hands = [(*case, draw, manner) for case in cases for manner in manners for draw in range(DRAWS)]
    before = finished(path, REVISION)
    done = {(r["passage"], r["ioi"], r["draw"], r["manner"]) for r in before}
    if done - set(hands) or any(r[name] != options[name] for r in before for name in options):
        raise SystemExit(f"{path} holds results of another version")
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a", encoding="utf-8") as out:
        for future in as_completed([pool.submit(attempt, *hand, **options) for hand in hands if hand not in done]):
            r = future.result()
            out.write(json.dumps({"revision": REVISION, **r}) + "\n")
            out.flush()
            print(r["passage"], r["ioi"], r["manner"], r["draw"], [t.get("flaws", t.get("error")) for t in r["tries"]], len(r["replays"]), r["wall_s"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
