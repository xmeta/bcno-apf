"""Reference controller: follow joint paths using muscle excitations only.

Computed muscle control: the joint torques that a path needs are shared among
the muscles with the least sum of squared activations. It reads the full
simulator state, so it is a reference, not a model of how a person plays.
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from model import FINGERS, POSTURE, TIP_BODIES, lowest_tip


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

    Projected Newton method (Bertsekas 1982). The problem is strictly convex, so
    the point where it stops, meeting the optimality conditions, is the minimum.
    """
    n = matrix.shape[1]
    hessian = matrix.T @ matrix + effort * np.eye(n)
    linear = matrix.T @ torque
    a = np.zeros(n) if start is None else np.clip(start, 0, 1)
    gradient = hessian @ a - linear
    for _ in range(100):
        free = ~(((a <= 0) & (gradient > 0)) | ((a >= 1) & (gradient < 0)))
        if np.abs(gradient[free]).max(initial=0) < 1e-9:
            return a
        direction = np.zeros(n)
        direction[free] = -np.linalg.solve(hessian[np.ix_(free, free)], gradient[free])
        size = 1.0
        while True:
            trial = np.clip(a + size * direction, 0, 1)
            move = trial - a
            # Exact change of the quadratic cost; accept any sufficient decrease.
            change = gradient @ move + move @ hessian @ move / 2
            if change <= 1e-4 * (gradient @ move) or size < 1e-12:
                break
            size /= 2
        a = trial
        gradient = hessian @ a - linear
    raise ArithmeticError("load sharing did not converge")


def reach(sim, finger, drop, posture=None, iterations=200):
    """Joint angles that put a finger's lowest point `drop` m below the resting key top.

    Only that finger moves, by the smallest change of its joint angles; the point
    may move along the key. Returns the angles and the remaining distance in m.
    """
    m, d = sim.model, mujoco.MjData(sim.model)
    for name, value in dict(POSTURE, **(posture or {})).items():
        d.joint(name).qpos[0] = value
    names = ([f"mcp{finger}_flexion_r", f"mcp{finger}_abduction_r", f"pm{finger}_flexion_r"] if finger > 1
             else ["cmc_flexion_r", "cmc_abduction_r", "mp_flexion_r"])
    joints = [m.joint(n) for n in names]
    dofs = [j.dofadr[0] for j in joints]
    mujoco.mj_forward(m, d)
    key = d.body("key0").xpos
    # Two fingers do not fit side by side: each aims a little to its own side.
    side = np.clip(lowest_tip(m, d, finger)[0] - key[0], -0.006, 0.006)
    goal = np.array([key[0] + side, key[2] - drop])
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
        change = J.T @ np.linalg.solve(J @ J.T + 1e-7 * np.eye(2), error)
        for j, value in zip(joints, now + np.clip(change, -0.1, 0.1)):
            d.qpos[j.qposadr[0]] = np.clip(value, *j.range)
    return {n: float(d.joint(n).qpos[0]) for n in names}, float(np.abs(error).max())


class MuscleTracker:
    """Turns wanted joint angles, speeds and accelerations into excitations."""

    def __init__(self, sim, interval=0.002, stiffness=2500.0, damping=80.0, effort=1e-3):
        self.sim, self.interval, self.effort = sim, interval, effort
        self.kp, self.kd = stiffness, damping
        self.unmet = 0.0      # largest torque (N m) the muscles could not supply
        self.start = None

    def excitation(self, angle, speed, acceleration, load=None):
        sim, m, d = self.sim, self.sim.model, self.sim.data
        hand = sim.hand_dofs
        sim.refresh()
        wanted = np.zeros(m.nv)
        wanted[hand] = (acceleration + self.kp * (angle - d.qpos[hand]) + self.kd * (speed - d.qvel[hand]))
        torque = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, torque, wanted)
        torque += d.qfrc_bias - d.qfrc_passive
        if load is not None:
            torque[hand] += load
        gain, passive = muscle_lines(m, d)
        arms = moment_arms(m, d)[:, hand]
        # Commands reach the muscles through sim.coupling.
        matrix = (arms * gain[:, None]).T
        need = torque[hand] - arms.T @ passive
        # Weigh torque errors by the motion they cause: light joints need small errors.
        mass = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, mass)
        weight = 1 / np.sqrt(np.diag(mass)[hand])
        activation = share_load(
            (matrix @ sim.coupling) * weight[:, None], need * weight, self.effort, self.start)
        self.start = activation
        self.unmet = max(self.unmet, float(np.abs(matrix @ np.clip(sim.coupling @ activation, 0, 1) - need).max()))
        # Invert the first-order activation dynamics over one interval.
        target = np.clip(sim.coupling @ activation, 0, 1)
        prm = m.actuator_dynprm[:, :2]
        slow = 0.5 + 1.5 * np.clip(d.act, 0, 1)
        constant = np.where(target > d.act, prm[:, 0] * slow, prm[:, 1] / slow)
        excitation = d.act + (target - d.act) * constant / self.interval
        return np.clip(np.linalg.solve(sim.coupling, excitation), 0, 1)


@dataclass(frozen=True)
class Stroke:
    finger: int
    onset: float            # s, when the key should pass let-off
    speed: float            # m/s of the key front at let-off
    lift: float = 0.003     # m above the resting key before the stroke
    hold: float = 0.05      # s between onset and the start of the upward movement
    up: float = 0.08        # s for the upward movement


class Player:
    """Follows a list of strokes on key 0 and records the excitations it used."""

    bottom = 0.0005         # m below the key bed that a pressing finger aims at

    def __init__(self, sim, strokes, rest_lift=0.008, hold_force=0.5, lead=0.012, **tracker):
        self.sim, self.strokes = sim, sorted(strokes, key=lambda s: s.onset)
        if any(s.speed <= 0 or s.lift < 0 or s.up <= 0 or s.hold < 0 for s in self.strokes):
            raise ValueError("invalid stroke")
        self.rest_lift, self.hold_force, self.lead = rest_lift, hold_force, lead
        self.names = [sim.model.joint(int(j)).name for j in sim.hand_dofs]
        self.tracker = MuscleTracker(sim, **tracker)
        # Joint angles of each finger on a grid of tip depths, for interpolation.
        travel = sim.p["key_travel"]
        self.grid = np.linspace(-max(0.012, rest_lift), travel + self.bottom, 9)
        self.angles = {}
        for f in FINGERS:
            found = [reach(sim, f, depth) for depth in self.grid]
            self.angles[f] = (list(found[0][0]), np.array([list(a.values()) for a, _ in found]))
        self.excitations = []

    def depth(self, finger, t):
        """Planned tip depth (m, positive below the resting key top)."""
        value, letoff = -self.rest_lift, self.sim.p["letoff_depth"]
        limit = self.sim.p["key_travel"] + self.bottom
        for s in self.strokes:
            if s.finger != finger:
                continue
            way = s.lift + letoff
            half = 1.875 * way / s.speed      # let-off is passed at the peak of the speed
            if t < s.onset - half:
                # Move from wherever the last stroke ended to this stroke's lift.
                near = smooth((t - (s.onset - half - 0.08)) / 0.08)
                return value + (-s.lift - value) * near
            if t < s.onset + s.hold:
                return min(limit, -s.lift + 2 * way * smooth((t - s.onset + half) / (2 * half)))
            top = min(limit, -s.lift + 2 * way * smooth((s.hold + half) / (2 * half)))
            value = top + (-s.lift - top) * smooth((t - s.onset - s.hold) / s.up)
        return value

    def plan(self, t):
        """Joint angles at time t."""
        q = np.array([POSTURE[n] for n in self.names])
        for f in FINGERS:
            names, table = self.angles[f]
            depth = self.depth(f, t)
            for column, name in enumerate(names):
                q[self.names.index(name)] = np.interp(depth, self.grid, table[:, column])
        return q

    def key_load(self, t, h=0.002):
        """Joint torques that balance the push of the key on the planned fingers."""
        sim, p = self.sim, self.sim.p
        load, jacobian = np.zeros(sim.model.nv), np.zeros((3, sim.model.nv))
        for f in {s.finger for s in self.strokes}:
            before, now, after = (self.depth(f, t + k * h) for k in (-1, 0, 1))
            if now <= 0:
                continue
            speed = (after - before) / (2 * h)
            if now >= p["key_travel"]:
                force = p["balance_force"] + self.hold_force
            else:
                mass = p["key_mass"] if now < p["letoff_depth"] and speed > 0 else p["key_mass_after_letoff"]
                force = (p["balance_force"] + p["key_friction"] * np.sign(speed) + p["key_damping"] * speed
                         + mass * (after - 2 * now + before) / h ** 2)
            tip = lowest_tip(sim.model, sim.data, f)
            mujoco.mj_jac(sim.model, sim.data, jacobian, None, tip, sim.model.body(TIP_BODIES[f]).id)
            load -= jacobian[2] * np.clip(force, 0, 5)
        return load[sim.hand_dofs]

    def play(self, duration, h=0.002, **start):
        """Run from rest; return the events. The excitations stay in self.excitations."""
        sim, interval = self.sim, self.tracker.interval
        repeat = round(interval / sim.timestep)
        if abs(repeat * sim.timestep - interval) > 1e-12 or repeat < 1:
            raise ValueError("the control interval must be a multiple of the time step")
        sim.reset(posture=dict(zip(self.names, self.plan(0.0))), **start)
        self.excitations = []
        for i in range(round(duration / interval)):
            t = i * interval + self.lead      # muscles need time to build up force
            before, now, after = self.plan(t - h), self.plan(t), self.plan(t + h)
            u = self.tracker.excitation(
                now, (after - before) / (2 * h), (after - 2 * now + before) / h ** 2, self.key_load(t))
            self.excitations.append(u)
            for _ in range(repeat):
                sim.step(u)
        return list(sim.events)
