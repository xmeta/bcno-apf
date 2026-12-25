"""Repeated notes on one key: which finger patterns can play them, at what effort? (#228)

A rollout plays six strokes with a chosen finger pattern and scores the last
four. The optimiser may change how the strokes are made, never which finger
makes them; the patterns are compared by separate searches with equal budgets.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per worker process

from dataclasses import asdict, dataclass, field
import math

import cma
import mujoco
import numpy as np

from control import Player, Stroke, moment_arms
from model import (FINGER_ARMATURE, FINGER_BODIES, FINGERS, POSTURE, TIP_SITES, PianoHand,
                   set_finger_inertia)

WARMUP, SCORED = 2, 4
CONTROL_S = 0.002       # s between commands to the muscles
TRIES = 8               # cheapest plans of a search that are checked with half the time step
AHEAD = 5               # commands in which a muscle may reach what is wanted
START = 0.3             # s of the first wanted onset
SPEED_TOLERANCE = 0.2   # share of the wanted speed
FINGER_JOINTS = tuple(j for j in POSTURE if j[:3] in ("mcp", "pm2", "pm3", "pm4", "pm5", "md2", "md3", "md4", "md5"))


def onset_tolerance(ioi):
    """15% of the inter-onset interval, within 8 to 20 ms."""
    return min(0.020, max(0.008, 0.15 * ioi))


@dataclass(frozen=True)
class Condition:
    fingers: tuple          # repeated in this order
    ioi: float              # s between onsets
    speed: float            # m/s of the key at let-off
    overrides: dict = field(default_factory=dict)       # simulator parameters
    changes: tuple = ()     # "no_force_velocity", "damped_forearm", "damped_wrist", "heavy_fingers"
    effort: str = "activation"
    size: float = 1.0       # of hand and arm; 1 = as in MyoSim


class Recorder:
    """Keeps what the effort measures need from every time step."""

    def __init__(self, sim):
        self.sim, self.rows, self.arms = sim, [], []
        self.step = sim.step
        sim.step = self

    def __call__(self, excitation):
        d = self.sim.data
        events = self.step(excitation)
        self.rows.append(np.concatenate([[d.time], d.act, d.actuator_force, d.actuator_velocity]))
        if len(self.rows) % 5 == 1:
            self.arms.append((d.time, moment_arms(self.sim.model, d)[:, self.sim.hand_dofs] * d.actuator_force[:, None]))
        return events

    def close(self):
        self.sim.step = self.step

    def effort(self, begin, end, notes):
        """Measures per note over [begin, end)."""
        sim, n, dt = self.sim, self.sim.model.nu, self.sim.timestep
        table = np.array(self.rows)
        table = table[(table[:, 0] >= begin) & (table[:, 0] < end)]
        if not len(table):
            return {}
        act, force, velocity = table[:, 1:n + 1], table[:, n + 1:2 * n + 1], table[:, 2 * n + 1:]
        power = force * velocity
        torque = np.array([t for time, t in self.arms if begin <= time < end])
        pull = np.clip(torque, 0, None).sum(1)
        push = -np.clip(torque, None, 0).sum(1)
        tension = -force
        names = sim.muscles
        crossing = {f: [names.index(k) for k in names if k[:-2].endswith(str(f)) or (f == 2 and k == "EIP_r")
                        or (f == 5 and k == "EDM_r")] for f in (2, 3, 4, 5)}
        return {
            "activation": float(act.sum() * dt / notes),                         # s
            "activation_squared": float((act ** 2).sum() * dt / notes),          # s
            "positive_work": float(np.clip(power, 0, None).sum() * dt / notes),  # J
            "negative_work": float(-np.clip(power, None, 0).sum() * dt / notes),  # J
            # Torque that opposing muscles cancel at each joint, summed over joints.
            "co_contraction": float(np.minimum(pull, push).sum(1).mean() * (end - begin) / notes),  # N m s
            "peak_finger_tension": float(max(tension[:, i].sum(1).max() for i in crossing.values())),  # N
            "peak_mean_activation": float(act.mean(0).max()),      # busiest muscle, time average
            "busiest_muscle": names[int(act.mean(0).argmax())],
            "roughness": float((np.diff(act, axis=0) ** 2).sum() / dt / notes),   # 1/s
            "mean_activation": act.mean(0).round(5).tolist(),
        }


def heavy_fingers(sim):
    """Give fingers 2 to 5 the inertia that MyoSim has, with every centre of mass on the joint."""
    m = sim.model
    for finger in (2, 3, 4, 5):
        for body in FINGER_BODIES[finger]:
            m.body_inertia[m.body(body).id] = 1e-4 * sim.size ** 5
            m.body_ipos[m.body(body).id] = 0
    for name in FINGER_JOINTS:
        m.dof_armature[m.joint(name).dofadr[0]] = 1e-4 * sim.size ** 5


def own_length(sim):
    """How long each finger is in this model, relative to the index finger."""
    m = sim.model
    length = {f: sum(np.linalg.norm(end) for end in (*(m.body(b).pos for b in FINGER_BODIES[f][1:]), m.site(TIP_SITES[f]).pos))
              for f in (2, 3, 4, 5)}
    return {f: value / length[2] for f, value in length.items()}


INERTIA = {
    "heavy_fingers": heavy_fingers,
    "tenth_armature": lambda sim: set_finger_inertia(sim.model, size=sim.size, armature=FINGER_ARMATURE / 10),
    "half_armature": lambda sim: set_finger_inertia(sim.model, size=sim.size, armature=FINGER_ARMATURE / 2),
    "double_armature": lambda sim: set_finger_inertia(sim.model, size=sim.size, armature=2 * FINGER_ARMATURE),
    "fingers_by_length": lambda sim: set_finger_inertia(sim.model, size=sim.size, stretch=own_length(sim)),
}


def build(condition, timestep=0.001):
    sim = PianoHand(condition.overrides, timestep=timestep, aim=tuple(sorted(set(condition.fingers))), size=condition.size)
    m = sim.model
    for change in condition.changes:
        if change == "no_force_velocity":
            m.actuator_gainprm[:, 6] = 1e6      # maximal shortening speed far out of reach
        elif change == "damped_forearm":
            m.dof_damping[m.joint("pro_sup_r").dofadr[0]] = 100.0
        elif change == "damped_wrist":
            for name in ("flexion_r", "deviation_r"):
                m.dof_damping[m.joint(name).dofadr[0]] = 100.0
        elif change in INERTIA:
            INERTIA[change](sim)
            mujoco.mj_setConst(m, mujoco.MjData(m))
            sim.reset()
        else:
            raise ValueError(f"unknown change: {change}")
    return sim


# name: (value at 0, scale of one unit, lowest, highest)
SHARED = {
    "lead": (0.012, 0.008, 0.0, 0.08), "speed": (0.8, 0.2, 0.3, 4.0), "lift": (-0.002, 0.002, -0.0045, 0.012),
    "hold": (0.06, 0.08, 0.0, 0.6), "up": (0.40, 0.15, 0.1, 2.0), "log_stiffness": (9.4, 0.5, 6.0, 11.0),
    "hold_force": (0.9, 0.5, 0.0, 4.0), "rest_lift": (0.008, 0.002, 0.002, 0.012),
    "shift": (0.0, 0.003, -0.008, 0.008), "log_effort": (0.0, 1.5, -9.0, 4.0), "idle_care": (0.3, 0.2, 0.05, 1.0),
    "bottom": (0.0005, 0.001, -0.002, 0.004), "bend": (6.0, 3.0, 1.0, 20.0),
    "press": (0.5, 0.25, 0.0, 1.5),
}
PER_FINGER = {"speed_of": (1.0, 0.2, 0.4, 2.5), "delay_of": (0.0, 0.006, -0.04, 0.04)}


def parameters(condition):
    names = list(SHARED)
    if len(set(condition.fingers)) > 1:
        names += [f"{p}_{f}" for f in sorted(set(condition.fingers)) for p in PER_FINGER]
    return names


def decode(names, x):
    result = {}
    for name, value in zip(names, x):
        centre, scale, low, high = SHARED.get(name) or PER_FINGER[name.rsplit("_", 1)[0]]
        result[name] = float(np.clip(centre + scale * value, low, high))
    return result


def rollout(sim, condition, x, keep=False):
    """Play one plan, given as search point or as {parameter: value}. Returns task errors, effort and a cost."""
    p = x if isinstance(x, dict) else decode(parameters(condition), x)
    ioi, count = condition.ioi, WARMUP + SCORED
    wanted = START + ioi * np.arange(count)
    strokes = []
    for i, onset in enumerate(wanted):
        f = condition.fingers[i % len(condition.fingers)]
        strokes.append(Stroke(
            f, float(onset + p.get(f"delay_of_{f}", 0.0)), condition.speed * p["speed"] * p.get(f"speed_of_{f}", 1.0),
            lift=p["lift"], hold=p["hold"] * ioi, up=p["up"] * ioi))
    key = sim.model.body("key0").id
    home = sim.model.body_pos[key, 0]
    stiffness = math.exp(p["log_stiffness"])
    sim.model.body_pos[key, 0] = home + p["shift"]
    recorder = Recorder(sim)
    end = float(wanted[-1] + ioi / 2)
    try:
        player = Player(sim, strokes, rest_lift=p["rest_lift"], hold_force=p["hold_force"], lead=p["lead"],
                        bottom=p["bottom"], idle_care=p["idle_care"], bend=p["bend"], press=p["press"],
                        effort=math.exp(p["log_effort"]), interval=CONTROL_S, ahead=AHEAD, stiffness=stiffness, damping=1.6 * math.sqrt(stiffness))
        events = player.play(end + 0.02)
        failed = False
    except (FloatingPointError, ArithmeticError, np.linalg.LinAlgError):
        events, failed = list(sim.events), True
    finally:
        recorder.close()
        sim.model.body_pos[key, 0] = home
    task = judge(condition, wanted, events, sim)
    begin = float(wanted[WARMUP] - ioi / 2)
    effort = {} if failed else recorder.effort(begin, end, SCORED)
    found = {"parameters": p, "failed": failed, "task": task, "effort": effort}
    if failed or not effort:
        # Notes struck before a breakdown do not make a plan playable.
        task["feasible"], found["cost"] = False, 1e4
    else:
        found["cost"] = 100 * task["violation"] + effort[condition.effort] / effort_scale(condition.effort)
    diagnostics = sim.diagnostics() if not failed else {}
    found["physics"] = {k: diagnostics.get(k) for k in (
        "peak_tip_force_N", "peak_penetration_m", "peak_limit_overshoot", "energy_residual_J")}
    if not failed and (diagnostics["peak_penetration_m"] > 0.002 or diagnostics["peak_limit_overshoot"] > 0.05):
        # Playing by breaking the model is not playing.
        task["feasible"], found["cost"] = False, found["cost"] + 100
    if keep:
        found["excitations"], found["events"] = np.array(player.excitations), events
        found["posture"] = dict(zip(player.names, player.plan(0.0)[0]))
    return found


def effort_scale(name):
    """Brings each effort measure to the order of one."""
    return {"activation": 0.2, "activation_squared": 0.05, "positive_work": 0.05, "co_contraction": 0.02}[name]


def judge(condition, wanted, events, sim):
    """Errors of the notes. All six must sound once each; the last four must be in tolerance."""
    tolerance, ioi = onset_tolerance(condition.ioi), condition.ioi
    onsets = [(e.time, e.velocity) for e in events if e.kind == "onset"]
    slots = [[o for o in onsets if t - ioi / 2 <= o[0] < t + ioi / 2] for t in wanted]
    missed = sum(not s for s in slots)
    extra = len(onsets) - sum(bool(s) for s in slots)
    violation, onset_errors, speed_errors = 0.0, [], []
    for i, (t, slot) in enumerate(zip(wanted, slots)):
        weight = 1.0 if i >= WARMUP else 0.3
        if not slot:
            violation += 6 * weight
            continue
        time, speed = min(slot, key=lambda o: abs(o[0] - t))
        late, fast = time - t, speed / condition.speed - 1
        if i >= WARMUP:
            onset_errors.append(late)
            speed_errors.append(fast)
        # Aim a little inside the tolerance.
        violation += weight * (min(3, max(0, abs(late) / tolerance - 0.8)) + min(3, max(0, abs(fast) / SPEED_TOLERANCE - 0.8)))
    violation += 3 * extra
    feasible = (not missed and not extra and all(abs(e) <= tolerance for e in onset_errors)
                and all(abs(e) <= SPEED_TOLERANCE for e in speed_errors))
    return {"feasible": feasible, "missed": missed, "extra": extra, "violation": violation / len(wanted),
            "onset_errors": onset_errors, "speed_errors": speed_errors}


def check_by_replay(condition, x):
    """Repeat the plan in a new simulator, then play its excitations without the controller."""
    sim = build(condition)
    found = rollout(sim, condition, x, keep=True)
    if found["failed"]:
        return {"failed": True}
    wanted = START + condition.ioi * np.arange(WARMUP + SCORED)
    shift = found["parameters"]["shift"]
    result = {"excitations": found["excitations"].round(4).tolist(), "posture": found["posture"]}
    for name, step in (("same_step", 0.001), ("half_step", 0.0005)):
        other = build(condition, timestep=step)
        other.model.body_pos[other.model.body("key0").id, 0] += shift
        try:
            other.replay(result["excitations"], hold=round(CONTROL_S / step), posture=result["posture"])
            result[name] = judge(condition, wanted, other.events, other)
        except FloatingPointError:
            result[name] = {"feasible": False, "unstable": True}
    return result


def sturdy(condition, plans, tries=TRIES):
    """The cheapest plan that also plays with half the time step, and its rank.

    Only the `tries` cheapest are checked, so None says nothing about dearer ones.

    A plan that works at one time step only owes its notes to small numerical accidents.
    """
    sim = build(condition, timestep=0.0005)
    for rank, plan in enumerate(sorted(plans, key=lambda p: p["cost"])[:tries]):
        again = rollout(sim, condition, plan["x"])
        if again["task"]["feasible"]:
            return {"rank": rank, "coarse": plan, "fine": again}
    return None


def optimise(condition, budget=240, seed=0, start=None, population=12):
    """CMA-ES over the stroke plan. Returns the best rollout and all feasible ones."""
    sim, names = build(condition), parameters(condition)
    x0 = np.zeros(len(names)) if start is None else np.asarray(start, float)
    options = {"seed": seed + 1, "popsize": population, "verbose": -9, "maxfevals": budget}
    search = cma.CMAEvolutionStrategy(x0, 0.6, options)
    best, archive, plans, first, used = None, [], [], None, 0
    while used < budget:
        points = search.ask()
        results = []
        for x in points:
            found = rollout(sim, condition, x)
            used += 1
            found["x"] = [float(v) for v in x]
            results.append(found["cost"])
            if found["task"]["feasible"]:
                first = first or used
                archive.append({**found["effort"], "cost": found["cost"]})
                plans.append(found)
            if best is None or found["cost"] < best["cost"]:
                best = found
        search.tell(points, results)
    best["replay"] = check_by_replay(condition, best["x"])
    return {"condition": asdict(condition), "seed": seed, "rollouts": used, "first_feasible": first,
            "feasible_rollouts": len(archive), "best": best, "sturdy": sturdy(condition, plans),
            "archive": archive}


def run_search(job):
    condition, budget, seed = job
    result = optimise(condition, budget, seed)
    # Only measures of the feasible rollouts are kept, not their muscle details.
    result["archive"] = [{k: v for k, v in row.items() if k not in ("mean_activation", "busiest_muscle")}
                         for row in result["archive"]]
    return result
