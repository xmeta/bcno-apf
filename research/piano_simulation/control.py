"""Reference controller: follow joint paths using muscle excitations only.

Computed muscle control: the joint torques that a path needs are shared among
the muscles with the least sum of squared activations. It reads the full
simulator state, so it is a reference, not a model of how a person plays.
"""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.linalg.lapack import dposv

from model import FINGER_BODIES, FINGERS, POSTURE, TIP_BODIES, lowest_tip


def smooth(s):
    """Minimum-jerk path from 0 to 1."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def moment_arms(model, data):
    """Joint torque per newton of actuator force; rows: actuators, columns: joints."""
    dense = np.zeros((model.nu, model.nv))
    mujoco.mju_sparse2dense(
        dense, data.actuator_moment.ravel(), data.moment_rownnz, data.moment_rowadr,
        data.moment_colind.ravel())
    return dense


def muscle_lines(model, data):
    """(gain, passive) with force = gain * activation + passive for each muscle."""
    m, d = model, data
    gain, bias = np.empty(m.nu), np.empty(m.nu)
    for i in range(m.nu):
        prm, limits = m.actuator_gainprm[i, :9], m.actuator_lengthrange[i]
        gain[i] = mujoco.mju_muscleGain(
            d.actuator_length[i], d.actuator_velocity[i], limits, m.actuator_acc0[i], prm)
        bias[i] = mujoco.mju_muscleBias(
            d.actuator_length[i], limits, m.actuator_acc0[i], m.actuator_biasprm[i, :9])
    return gain, bias


def share_load(matrix, torque, effort=1e-5, start=None):
    """Activations a in [0, 1] minimising |matrix a - torque|^2 + effort |a|^2.

    Block pivoting (Judice and Pires 1994): guess which activations lie on a bound, solve for the
    others, and move every activation that breaks the optimality conditions to the other group.
    If that stops helping, only the last one moves, which cannot cycle. The problem is strictly
    convex, so the point that meets the conditions is the minimum.
    """
    n = matrix.shape[1]
    hessian = matrix.T @ matrix + effort * np.eye(n)
    linear = matrix.T @ torque
    slack = 1e-10 * (1 + np.abs(linear).max())
    a = np.zeros(n) if start is None else np.asarray(start, float)
    low, high = a <= 0, a >= 1
    fewest, chances = n + 1, 5
    for _ in range(5000):
        a = high.astype(float)
        free = np.flatnonzero(~(low | high))
        if len(free):
            rest = linear[free] - hessian[free] @ a
            a[free] = dposv(hessian[free][:, free], rest)[1]
        gradient = hessian @ a - linear
        under, over = a < -1e-12, a > 1 + 1e-12
        leave = (low & (gradient < -slack)) | (high & (gradient > slack))
        wrong = np.flatnonzero(under | over | leave)
        if not len(wrong):
            return np.clip(a, 0, 1)
        if len(wrong) < fewest:
            fewest, chances = len(wrong), 5
        elif chances:
            chances -= 1
        else:
            wrong = wrong[-1:]
        low[wrong], high[wrong] = under[wrong], over[wrong]
    raise ArithmeticError("load sharing did not converge")


def reach(sim, finger, drop, posture=None, iterations=200, start=None, aside=False, bend=1.0):
    """Joint angles that put a finger's lowest point `drop` m below the resting key top.

    Only that finger moves, by the smallest change of its joint angles; the point
    may move along the key. With `aside` it keeps its own sideways place instead of
    going over the key. `bend`: how readily the middle joint takes part, against the
    knuckle. The muscles that lift a finger also straighten it, so a finger that must
    rise fast needs more than 1. The search begins at the angles in `start`. Returns
    the angles and the remaining distance in m.
    """
    m, d = sim.model, mujoco.MjData(sim.model)
    for name, value in dict(POSTURE, **(posture or {})).items():
        d.joint(name).qpos[0] = value
    names = ([f"mcp{finger}_flexion_r", f"mcp{finger}_abduction_r", f"pm{finger}_flexion_r"] if finger > 1
             else ["cmc_flexion_r", "cmc_abduction_r", "mp_flexion_r"])
    joints, share = [m.joint(n) for n in names], np.array([1.0, 1.0, bend])
    dofs = [j.dofadr[0] for j in joints]
    mujoco.mj_forward(m, d)
    key = d.body("key0").xpos
    # Two fingers do not fit side by side: each aims a little to its own side.
    side = lowest_tip(m, d, finger)[0] - key[0]
    if not aside:
        side = np.clip(side, -0.006, 0.006)
    goal = np.array([key[0] + side, key[2] - drop])
    for name, value in (start or {}).items():
        d.joint(name).qpos[0] = value
    jacobian = np.zeros((3, m.nv))
    body = m.body(TIP_BODIES[finger]).id
    for _ in range(iterations):
        mujoco.mj_forward(m, d)
        tip = lowest_tip(m, d, finger)
        error = goal - tip[[0, 2]]
        if np.abs(error).max() < 1e-4:
            break
        mujoco.mj_jac(m, d, jacobian, None, tip, body)
        J = jacobian[[0, 2]][:, dofs]
        now = np.array([d.qpos[j.qposadr[0]] for j in joints])
        change = share * (J.T @ np.linalg.solve((J * share) @ J.T + 1e-7 * np.eye(2), error))
        for j, value in zip(joints, now + np.clip(change, -0.1, 0.1)):
            d.qpos[j.qposadr[0]] = np.clip(value, *j.range)
    return {n: float(d.joint(n).qpos[0]) for n in names}, float(np.abs(error).max())


class MuscleTracker:
    """Turns wanted joint angles, speeds and accelerations into excitations."""

    def __init__(self, sim, interval=0.002, stiffness=5000.0, damping=113.0, effort=1.0, ahead=5):
        """ahead: number of intervals in which the muscles may reach what is wanted. More is calmer."""
        self.sim, self.interval, self.effort = sim, interval, effort
        self.kp, self.kd, self.ahead = stiffness, damping, ahead
        # Share of the full weight and stiffness that each joint gets.
        self.care = np.ones(len(sim.hand_dofs))
        self.unmet = 0.0      # largest torque (N m) the muscles could not supply
        self.start = None

    def excitation(self, angle, speed, acceleration, load=None, carried=None):
        """load: torques (N m) that the plan puts on the keys; carried: inertia (kg m2) of keys being pressed."""
        sim, m, d = self.sim, self.sim.model, self.sim.data
        hand = sim.hand_dofs
        sim.refresh()
        wanted = np.zeros(m.nv)
        feedback = (self.kp * self.care * (angle - d.qpos[hand])
                    + self.kd * np.sqrt(self.care) * (speed - d.qvel[hand]))
        wanted[hand] = acceleration + feedback
        torque = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, torque, wanted)
        torque += d.qfrc_bias - d.qfrc_passive
        if load is not None:
            torque[hand] += load
        if carried is not None:
            # A finger on a key moves the key too. The plan's own share is in the load already.
            torque[hand] += carried @ feedback
        gain, passive = muscle_lines(m, d)
        arms = moment_arms(m, d)[:, hand]
        # Commands reach the muscles through sim.coupling.
        matrix = (arms * gain[:, None]).T
        need = torque[hand] - arms.T @ passive
        # Weigh torque errors by the motion they cause: light joints need small errors.
        mass = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, mass)
        weight = self.care / np.sqrt(np.diag(mass)[hand])
        # Muscles rise and fall at a limited rate. So choose the excitations u themselves, by what
        # the activations will be after a few intervals: act + rate * (coupling u - act).
        act = np.clip(d.act, 0, 1)
        slow, prm = 0.5 + 1.5 * act, m.actuator_dynprm
        rise = np.minimum(1, self.ahead * self.interval / (prm[:, 0] * slow))
        fall = np.minimum(1, self.ahead * self.interval * slow / prm[:, 1])
        u = act if self.start is None else self.start
        for _ in range(3):                 # the rate depends on the direction, so guess and repeat
            up = sim.coupling @ u > act
            rate = np.where(up, rise, fall)
            stay, move = act * (1 - rate), rate[:, None] * sim.coupling
            u = share_load(np.vstack([(matrix @ move) * weight[:, None], np.sqrt(self.effort) * move]),
                           np.concatenate([(need - matrix @ stay) * weight, -np.sqrt(self.effort) * stay]), 1e-7, u)
            if ((sim.coupling @ u > act) == up).all():
                break
        self.start = u
        self.unmet = max(self.unmet, float(np.abs(matrix @ (stay + move @ u) - need).max()))
        return u


@dataclass(frozen=True)
class Stroke:
    finger: int
    onset: float            # s, when the key should pass let-off
    speed: float            # m/s of the key front at let-off
    lift: float = 0.003     # m above the resting key before the stroke; negative: from a key that is only partly up
    hold: float = 0.05      # s between onset and the start of the upward movement
    up: float = 0.08        # s for the upward movement


class Player:
    """Follows a list of strokes on key 0 and records the excitations it used."""

    def __init__(self, sim, strokes, rest_lift=0.008, hold_force=0.5, lead=0.012, bottom=0.0005,
                 idle_care=1.0, bend=6.0, press=0.5, end_care=0.3, **tracker):
        """bottom: how far below the key bed (m) a pressing finger aims; bend: see reach;
        press: share of the key's inertia that counts when a finger on the key is off its plan;
        end_care: how much the end joints count. No muscle moves them alone, and being light they
        would otherwise count most, so that the rest of the finger is bent to serve them."""
        self.sim, self.strokes = sim, sorted(strokes, key=lambda s: s.onset)
        if any(s.speed <= 0 or s.lift <= -sim.p["rearm_depth"] or s.up <= 0 or s.hold < 0 for s in self.strokes):
            raise ValueError("invalid stroke")
        self.bottom, self.press = bottom, press
        self.rest_lift, self.hold_force, self.lead = rest_lift, hold_force, lead
        self.names = [sim.model.joint(int(j)).name for j in sim.hand_dofs]
        self.tracker = MuscleTracker(sim, **tracker)
        # Fingers that play nothing are only held loosely.
        playing = {s.finger for s in self.strokes}
        for f in set(FINGERS) - playing:
            for body in FINGER_BODIES[f] + (("firstmc_r",) if f == 1 else ()):
                own = sim.model.jnt_bodyid[sim.hand_dofs] == sim.model.body(body).id
                self.tracker.care[own] = idle_care
        for i, name in enumerate(self.names):
            if name.startswith("md"):
                self.tracker.care[i] *= end_care
        # Joint angles of each finger on a grid of tip depths, for interpolation.
        self.grid = np.linspace(-max(0.012, rest_lift), sim.p["key_travel"] + max(bottom, 0.0005), 7)
        self.angles = {}
        for f in FINGERS:
            found = []
            for depth in self.grid:
                found.append(reach(sim, f, depth, start=found[-1] if found else None, aside=f not in playing, bend=bend)[0])
            self.angles[f] = (list(found[0]), np.array([list(a.values()) for a in found]))
        self.excitations = []

    def depth(self, finger, times):
        """Planned tip depth (m, positive below the resting key top) at each time."""
        times = np.asarray(times, float)
        letoff, limit = self.sim.p["letoff_depth"], self.sim.p["key_travel"] + self.bottom
        planned, value = np.full(times.shape, -self.rest_lift), -self.rest_lift
        for s in self.strokes:
            if s.finger != finger:
                continue
            way = s.lift + letoff
            half = 1.875 * way / s.speed      # let-off is passed at the peak of the speed
            begin, turn = s.onset - half, s.onset + s.hold
            # From wherever the last stroke left the finger to this stroke's lift ...
            approach = planned + (-s.lift - planned) * smooth((times - begin + 0.08) / 0.08)
            # ... down to the key bed, held there, and up again.
            down = np.minimum(limit, -s.lift + 2 * way * smooth((times - begin) / (2 * half)))
            top = min(limit, -s.lift + 2 * way * float(smooth((s.hold + half) / (2 * half))))
            back = top + (-s.lift - top) * smooth((times - turn) / s.up)
            planned = np.where(times < begin, approach, np.where(times < turn, down, back))
        return planned

    def plan(self, times):
        """Joint angles at each time; rows: times."""
        times = np.atleast_1d(np.asarray(times, float))
        q = np.tile([POSTURE[n] for n in self.names], (len(times), 1))
        for f in FINGERS:
            names, table = self.angles[f]
            depth = self.depth(f, times)
            for column, name in enumerate(names):
                q[:, self.names.index(name)] = np.interp(depth, self.grid, table[:, column])
        return q

    def key_push(self, times, h=0.002):
        """Force (N) that the plan needs on the key, per playing finger."""
        p, pushes = self.sim.p, {}
        for f in {s.finger for s in self.strokes}:
            before, now, after = (self.depth(f, times + k * h) for k in (-1, 0, 1))
            speed = (after - before) / (2 * h)
            mass = np.where((now < p["letoff_depth"]) & (speed > 0), p["key_mass"], p["key_mass_after_letoff"])
            moving = (p["balance_force"] + p["key_friction"] * np.sign(speed) + p["key_damping"] * speed
                      + mass * (after - 2 * now + before) / h ** 2)
            force = np.where(now >= p["key_travel"], p["balance_force"] + self.hold_force, moving)
            pushes[f] = np.where(now > 0, np.clip(force, 0, 5), 0.0)
        return pushes

    def play(self, duration, h=0.002, **start):
        """Run from rest; return the events. The excitations stay in self.excitations."""
        sim, interval = self.sim, self.tracker.interval
        repeat = round(interval / sim.timestep)
        if abs(repeat * sim.timestep - interval) > 1e-12 or repeat < 1:
            raise ValueError("the control interval must be a multiple of the time step")
        sim.reset(posture=dict(zip(self.names, self.plan(0.0)[0])), **start)
        self.excitations = []
        times = np.arange(round(duration / interval)) * interval + self.lead      # muscles build up force slowly
        before, now, after = self.plan(times - h), self.plan(times), self.plan(times + h)
        speed, acceleration = (after - before) / (2 * h), (after - 2 * now + before) / h ** 2
        pushes = self.key_push(times)
        jacobian = np.zeros((3, sim.model.nv))
        for i in range(len(times)):
            load, carried = np.zeros(sim.model.nv), np.zeros((len(sim.hand_dofs),) * 2)
            for f, push in pushes.items():
                if push[i]:
                    mujoco.mj_jac(sim.model, sim.data, jacobian, None, lowest_tip(sim.model, sim.data, f),
                                  sim.model.body(TIP_BODIES[f]).id)
                    load -= jacobian[2] * push[i]
                    down = jacobian[2, sim.hand_dofs]
                    mass = sim.p["key_mass" if sim.coupled[0] else "key_mass_after_letoff"]
                    carried += self.press * mass * np.outer(down, down)
            u = self.tracker.excitation(now[i], speed[i], acceleration[i], load[sim.hand_dofs], carried)
            self.excitations.append(u)
            for _ in range(repeat):
                sim.step(u)
        return list(sim.events)
