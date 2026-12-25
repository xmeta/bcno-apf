"""Leaps of the right middle finger with a fixed and with a moving trunk (#228).

    python leap.py OUT.jsonl          # all searches; finished ones are skipped

Every plan plays the same two notes. Its effort comes from inverse dynamics along the plan,
so a plan is judged without a controller; `check` then plays the best one in the simulator.
Whether the plan is possible, whether the notes were right and whether the body stayed within its
limits while playing are three questions with an answer each; see `failures`, `played_well` and `strained`.

clamped  trunk, pelvis and legs are held by something outside the body, free of charge
held     the trunk stays still, but muscles, bench and floor must hold it
mobile   the lumbar spine bends and turns as the search likes
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time

import cma
import mujoco
import numpy as np

from body import SUPPORT, share
from body_piano import BodyPiano, OutOfReach, Performer, Place
from control import Stroke, smooth
from runs import finished, revision

FIRST, HOLD, UP, SPEED = 0.25, 0.05, 0.08, 0.25     # s, s, s, m/s
START = 79                                          # first key (G5), 0.2 m to the right of the middle
LEAPS = (91, 103, 108, 55)                          # one and two octaves up, highest key, two octaves down
TIMES = (0.6, 0.9)                                  # s between the two onsets
WAYS = ("clamped", "held", "mobile")
ARM = ("elbow_flexion", "elv_angle", "shoulder_elv", "shoulder_rot", "pro_sup")
BUDGET, STEP = 120, 0.01
UNMET, OVER = 1.0, 0.02                             # tolerances of a plan: N m, rad beyond a joint limit
OVER_PLAYED = 0.05                                  # rad beyond a joint limit while playing; limits are springs, as in study.py
OVERLAP = 0.001                                     # m, how far two parts of the body may enter each other
ROOT_N, ROOT_NM = 1.0, 1.0                          # what bench and floor may fail to carry: N, N m
ONSET, SPEED_SHARE = 0.020, 0.2                     # a note is played well within these: s, share of SPEED


REVISION = revision("body.py", "body_piano.py", "keys.py", "keyboard.py", "keyboard.json", "parameters.json", "control.py",
                    "model.py", "leap.py", budget=BUDGET)


class Leap:
    def __init__(self, note, seconds):
        self.note, self.seconds = note, seconds
        self.body = BodyPiano((Place("r", 3, START), Place("r", 3, note)))
        self.ready = self.body.ready()
        self.strokes = {i: [Stroke(3, FIRST + i * seconds, SPEED, hold=HOLD, up=UP)] for i in (0, 1)}
        self.end = FIRST + seconds + HOLD + UP
        b, m = self.body, self.body.model
        names = np.array(b.names)
        self.trunk_rows = np.isin(names, ("root", "flex_extension", "lat_bending", "axial_rotation")) | np.array(
            [n.startswith(("hip", "knee", "ankle", "subtalar", "mtp")) for n in names])
        joints = m.dof_jntid[b.free[6:]]
        self.positions, (self.low, self.high) = m.jnt_qposadr[joints], m.jnt_range[joints].T
        self.group = None

    def overlap(self, data):
        """How deep (m) the deepest contact between two parts of the body is.

        Sees only what MuJoCo reports as contacts: the pairs of simple shapes that MyoSim lists, such as an
        upper arm and the torso. Other pairs may pass through each other unnoticed.
        """
        bodies = self.body.model.geom_bodyid[data.contact.geom]
        own = (self.body.model.body_rootid[bodies] == self.body.model.body("Full Body").id).all(1)
        return float(-data.contact.dist[own].min(initial=0.0))          # not a number stays that

    def player(self, x, interval):
        """x: log2 weights of the arm joints, then trunk angles (rad) and their lead (0.1 s)."""
        times = Performer.timetable(self.end, interval)
        trunk = None
        if len(x) > len(ARM):
            leave, arrive = FIRST + HOLD + UP / 2, FIRST + self.seconds
            begin = max(0.0, leave - 0.1 * max(0.0, x[-1]))
            trunk = smooth((times - begin) / (arrive - leave))[:, None] * x[len(ARM):-1]
        arm = {name: 2.0 ** value for name, value in zip(ARM, x)}
        return Performer(self.body, self.ready, self.strokes, self.end, interval, trunk=trunk, arm=arm)

    def judge(self, x, clamped=False):
        """Effort (s: sum of squared activations over time) and what the plan demands."""
        b, m, d = self.body, self.body.model, self.body.data
        try:
            plan = self.player(x, STEP)
        except OutOfReach as error:
            return {"effort": None, "feasible": False, "reached": error.share}
        angles = plan.path[:, self.positions]
        over = float(np.maximum(self.low - angles, angles - self.high).max())
        keep = ~self.trunk_rows if clamped else np.ones(len(b.free), bool)
        activation, unmet, root, supports, com, start, overlap = [], [], [], [], [], None, 0.0
        for i in range(1, len(plan.times) - 1 - plan.lead):
            q = plan.path[i]
            d.qpos[:], d.qvel[:], d.ctrl[:] = q, b.tangent(q) @ plan.speed[i], 0
            b.look(q)
            A, need, weight = plan.equations(d, q, plan.speed[i], plan.acceleration[i], plan.push(i))
            overlap = max(overlap, self.overlap(d))
            top = b.bounds(A[:, m.nu:], SUPPORT)
            if clamped:
                A = A[:, :m.nu]
                top = top[:m.nu]
            x_, start = share((A * weight[:, None])[keep], (need * weight)[keep], 1e-3, start, top)
            activation.append(x_[:m.nu])
            missing = A @ x_ - need
            unmet.append(float(np.abs(missing[keep & (np.arange(len(keep)) >= 6)]).max()))
            if not clamped:         # the pelvis floats freely, so its six rows are the balance of the whole body
                root.append([np.linalg.norm(missing[:3]), np.linalg.norm(missing[3:6])])
            com.append(d.subtree_com[0].copy())
            if not clamped:
                _, owner = b.support_columns(d, plan.friction)
                rows, load = b.supports(d), {"seat": 0.0, "foot": 0.0}
                for (k, ray), f in zip(owner, x_[m.nu:] * SUPPORT):
                    load[rows[k][0].split(":")[0]] += float(ray[2] * f)
                supports.append([load["seat"], load["foot"]])
            if self.group is None:
                strength = np.abs(A[:, :m.nu])
                self.group = np.where(strength[self.trunk_rows].max(0) > strength[~self.trunk_rows].max(0),
                                      "trunk and legs", "arms and hands")
        a = np.array(activation) ** 2 * STEP
        force, moment = (float(v) for v in np.max(root, 0)) if root else (None, None)
        found = {
            "effort": float(a.sum()), "unmet_Nm": max(unmet), "unmet_total": float(np.sum(unmet) * STEP),
            "over_rad": over, "overlap_m": overlap,
            "root_N": force, "root_Nm": moment,
            "effort_arms": float(a[:, self.group == "arms and hands"].sum()),
            "effort_trunk": float(a[:, self.group == "trunk and legs"].sum()),
            "com_travel_m": float(np.linalg.norm(np.ptp(np.array(com), 0))),
            "seat_N": np.ptp(np.array(supports)[:, 0]).item() if supports else None,
            "feet_N": np.ptp(np.array(supports)[:, 1]).item() if supports else None}
        return {**found, "feasible": not failures(found)}

    def cost(self, x, clamped):
        r = self.judge(x, clamped)
        if r["effort"] is None:
            return 1e5 * (1 - r["reached"]) + 1e4, r
        beyond = 1e3 * max(0.0, r["over_rad"] - OVER / 2) + 3e3 * max(0.0, r["overlap_m"] - OVERLAP / 2)
        return r["effort"] + 50 * r["unmet_total"] + beyond, r

    def check(self, x):
        """Play the plan with the feedback controller. Returns the onsets, and how far the body went beyond its
        joint limits and into itself in any state from the first to the last.

        Watched are the joints that move by themselves. Those that follow another joint, such as the five of the
        lumbar spine, are not looked at one by one.
        """
        b, player = self.body, self.player(np.asarray(x), 0.002)
        step, over, overlap = b.step, np.zeros(len(self.positions)), 0.0

        def look(data):
            nonlocal over, overlap
            angles = data.qpos[self.positions]
            over = np.maximum(over, np.maximum(self.low - angles, angles - self.high))
            overlap = float(np.maximum(overlap, self.overlap(data)))

        def watched(excitation):
            events = step(excitation)
            look(b.data)            # new angles, but the contacts of the state before the step
            return events

        b.start(*self.ready)
        look(b.data)
        b.step = watched
        try:
            rows = player.play()
        finally:
            b.step = step
        mujoco.mj_forward(b.model, b.data)                  # contacts of the last state
        look(b.data)
        worst = {"over_rad": float(over.max()), "over_joint": b.names[6 + int(over.argmax())], "overlap_m": overlap}
        if not np.isfinite([worst["over_rad"], overlap]).all():
            raise FloatingPointError("the body could not be measured")
        return {"onsets": [[b.keys[e.key], round(e.time, 4), round(e.velocity, 3)] for e in b.events if e.kind == "onset"],
                "effort": float(rows[:, -1].sum() * 0.002), "unmet_Nm": player.unmet, **worst}


def failures(result):
    """What makes a plan impossible: {measure: value} of each limit that it breaks."""
    if result["effort"] is None:
        return {"reached": result["reached"]}
    limits = {"unmet_Nm": UNMET, "over_rad": OVER, "overlap_m": OVERLAP, "root_N": ROOT_N, "root_Nm": ROOT_NM}
    return {k: result[k] for k, limit in limits.items() if result[k] is not None and not result[k] <= limit}


def strained(played):
    """The same for a performance: how far the body went into itself or beyond its joint limits, if too far."""
    return {k: played[k] for k, limit in (("overlap_m", OVERLAP), ("over_rad", OVER_PLAYED)) if not played[k] <= limit}


def played_well(record):
    """Whether the controller struck the two keys, no other, in time and at about the wanted speed.

    Only the notes count here; see `accepted` for the body. None: the plan was not played.
    """
    played = record.get("played")
    if not played:
        return None
    onsets, wanted = played.get("onsets", []), ((START, FIRST), (record["note"], FIRST + record["seconds"]))
    return len(onsets) == 2 and all(
        key == note and abs(time - when) <= ONSET and abs(speed / SPEED - 1) <= SPEED_SHARE
        for (key, time, speed), (note, when) in zip(onsets, wanted))


def accepted(record):
    """A possible plan, played with the right notes and without straining the body."""
    return bool(played_well(record)) and not failures(record["result"]) and not strained(record["played"])


def search(note, seconds, way, seed, budget=BUDGET):
    began, leap = time.time(), Leap(note, seconds)
    size = len(ARM) + (4 if way == "mobile" else 0)
    scale = np.array([1.0] * len(ARM) + [0.1, 0.1, 0.1, 1.0])[:size]
    limit = np.array([3.0] * len(ARM) + [0.6, 0.4, 0.6, 3.0])[:size]
    start = np.zeros(size)
    if way == "mobile":
        start[len(ARM) + 1:len(ARM) + 3] = 0.05 * np.sign(note - START)
    es = cma.CMAEvolutionStrategy(start / scale, 1.0, {
        "seed": seed + 1, "popsize": 10, "verbose": -9, "bounds": [(-limit / scale).tolist(), (limit / scale).tolist()]})
    best = (np.inf, None, None)
    used = 0
    while used < budget:
        points = es.ask()
        costs = []
        for point in points:
            value, result = leap.cost(point * scale, way == "clamped")
            costs.append(value)
            if value < best[0]:
                best = (value, (point * scale).tolist(), result)
        used += len(points)
        es.tell(points, costs)
    record = {"note": note, "distance_m": leap.body.keyboard.distance(START, note), "seconds": seconds, "way": way, "seed": seed, "searched": used,
              "cost": best[0], "x": best[1], "result": best[2]}
    if way != "clamped" and best[2]["effort"] is not None:
        try:
            record["played"] = leap.check(best[1])
        except (FloatingPointError, ArithmeticError) as error:
            record["played"] = {"error": str(error)}
    record["wall_s"] = round(time.time() - began, 1)
    return record


def main(path):
    path = Path(path)
    label = lambda r: (r["note"], r["seconds"], r["way"], r["seed"])     # noqa: E731
    done = {label(r) for r in finished(path, REVISION)}
    jobs = [(d, t, w, s) for s in (0, 1) for t in TIMES for d in LEAPS for w in WAYS
            if (d, t, w, s) not in done]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool, path.open("a") as out:
        for future in as_completed([pool.submit(search, *job) for job in jobs]):
            record = future.result()
            out.write(json.dumps({"revision": REVISION, **record}) + "\n")
            out.flush()
            print(label(record), record["result"], record.get("played"), record["wall_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
