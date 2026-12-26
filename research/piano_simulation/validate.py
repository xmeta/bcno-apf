"""Physical checks of the simulator. Writes reference/validation.json.

    python validate.py            # all checks and the sensitivity table
"""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import platform
import sys
import time

import mujoco
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import linprog

try:
    import resource
except ImportError:     # Windows
    resource = None

from control import Player, Stroke, moment_arms, muscle_lines
from model import (FINGERS, PARAMETERS, POSTURE, ROBOPIANIST_KEY, TIP_BODIES, PianoHand,
                   events_as_dicts, lowest_tip)

REFERENCE = Path(__file__).resolve().parent / "reference"
SPEED = 0.25
GRAM_FORCE = 0.00980665


def moment_arm_error(sim, poses=20, h=1e-5, seed=0):
    """Largest gap (m) between MuJoCo's moment arms and d(length)/d(angle)."""
    m, d, rng = sim.model, mujoco.MjData(sim.model), np.random.default_rng(seed)
    worst, compared = 0.0, 0
    for _ in range(poses):
        low, high = m.jnt_range.T
        pose = low + (high - low) * rng.uniform(0.1, 0.9, m.nq)
        d.qpos[:] = pose
        mujoco.mj_forward(m, d)
        arms = moment_arms(m, d)
        for j in sim.hand_dofs:
            lengths = []
            for step in (-h, -h / 2, h / 2, h):
                d.qpos[:] = pose
                d.qpos[j] += step
                mujoco.mj_fwdPosition(m, d)
                lengths.append(d.actuator_length.copy())
            wide, narrow = (lengths[3] - lengths[0]) / (2 * h), (lengths[2] - lengths[1]) / h
            # A tendon that jumps between wrapping paths has no derivative there.
            smooth = np.abs(wide - narrow) < 1e-6
            compared += int(smooth.sum())
            worst = max(worst, float(np.abs(arms[:, j] - narrow)[smooth].max()))
    return {"largest_error_m": worst, "compared": compared, "of": poses * len(sim.hand_dofs) * m.nu}


def equation_of_motion_error(sim, steps=300, seed=0):
    """Largest |M qdd + bias - (muscle + passive + constraint)| in N m, with contact."""
    m, d, rng = sim.model, sim.data, np.random.default_rng(seed)
    sim.reset()
    worst, contacts = 0.0, 0
    command = np.zeros(m.nu)
    for i in range(steps):
        if i % 20 == 0:
            command = 0.3 * rng.random(m.nu)
        sim.step(command)
        sim.refresh()
        left = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, left, d.qacc)
        right = d.qfrc_actuator + d.qfrc_passive + d.qfrc_constraint - d.qfrc_bias
        worst = max(worst, float(np.abs(left - right).max()))
        muscle = moment_arms(m, d).T @ d.actuator_force
        worst = max(worst, float(np.abs(muscle - d.qfrc_actuator).max()))
        contacts += d.ncon
    return {"largest_error_Nm": worst, "contacts_seen": contacts}


class NoTouch:
    """Switches contacts off, so that a key moves without the hand."""

    def __init__(self, sim):
        self.option = sim.model.opt

    def __enter__(self):
        self.option.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)

    def __exit__(self, *_):
        self.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)


def static_key_grams(sim, step=0.5):
    """Weights (g) on the key front that just make it sink and just let it rise."""
    m, d, dof = sim.model, sim.data, sim.key_dofs[0]

    def moves(grams, depth):
        sim.reset()
        d.qpos[dof] = np.arcsin(depth / sim.p["key_length"])
        # Weight only: the added inertia of the test weight is left out.
        d.qfrc_applied[dof] = grams * GRAM_FORCE * sim.p["key_length"]
        for _ in range(100):
            mujoco.mj_step(m, d)
        return sim.key_depth()[0] - depth

    with NoTouch(sim):
        down = next(g for g in np.arange(0, 200, step) if moves(g, 0.002) > 1e-4)
        up = next(g for g in np.arange(200, 0, -step) if moves(g, 0.004) < -1e-4)
    return {"down_g": float(down), "up_g": float(up)}


def key_return_time(sim):
    """Free rise from the key bed to the re-arming depth, against a separate integration."""
    sim.reset()
    p, dof = sim.p, sim.key_dofs[0]
    sim.data.qpos[dof] = np.arcsin(p["key_travel"] / p["key_length"])
    sim.coupled[0] = False
    sim._set_key_inertia()
    with NoTouch(sim):
        while sim.data.time < 1 and not sim.events:
            sim.step(np.zeros(sim.model.nu))
    mass, travel = p["key_mass_after_letoff"], p["key_travel"]

    def motion(_, state):
        depth, speed = state
        push = p["balance_force"] + p["balance_rise"] * depth / travel - p["key_friction"]
        return [speed, (-push - p["key_damping"] * speed) / mass]

    def arrived(_, state):
        return state[0] - p["rearm_depth"]
    arrived.terminal = True
    theory = solve_ivp(motion, (0, 1), [travel, 0.0], events=arrived, rtol=1e-9, atol=1e-12)
    return {"simulated_s": sim.events[0].time if sim.events else None,
            "theory_s": float(theory.t_events[0][0]) if len(theory.t_events[0]) else None}


def strongest_press(sim, finger):
    """Largest steady downward force (N) at the finger tip in the start posture.

    Linear programme over activations in [0, 1]: every joint in balance to within
    0.01 N m (what its passive spring takes up in 0.3 rad), the elbow fixed, a
    frictionless vertical load. Enslaving is ignored.
    """
    sim.reset()
    m, d, hand = sim.model, sim.data, sim.hand_dofs
    gain, passive = muscle_lines(m, d)
    arms = moment_arms(m, d)[:, hand]
    jacobian = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacobian, None, lowest_tip(m, d, finger), m.body(TIP_BODIES[finger]).id)
    lift = jacobian[2, hand]        # joint torque of a 1 N upward push on the tip
    equality = np.column_stack([(arms * gain[:, None]).T, lift])
    # The joints' passive springs rest in this posture, so they carry nothing.
    target = d.qfrc_bias[hand] - arms.T @ passive
    result = linprog(np.r_[np.zeros(m.nu), -1], A_ub=np.vstack([equality, -equality]),
                     b_ub=np.r_[target + 0.01, 0.01 - target],
                     bounds=[(0, 1)] * m.nu + [(0, None)])
    return float(result.x[-1]) if result.success else None


def rearm_time(speed, force=0.0, push=0.0, timestep=0.0001):
    """Time (s) from let-off at a given speed until the key can sound again.

    A downward force (N) acts on the key front for `push` s after let-off, as from a finger that then
    leaves the key. The key bed is a stiff spring with damping, so a short hard push makes the key
    return sooner. These are measured cases, not a shortest possible time.
    """
    sim = PianoHand(timestep=timestep, aim=(2,))
    sim.reset()
    p, d, dof = sim.p, sim.data, sim.key_dofs[0]
    d.qpos[dof], d.qvel[dof] = np.arcsin(p["letoff_depth"] / p["key_length"]), speed / p["key_length"]
    sim.coupled[0] = False
    sim._set_key_inertia()
    with NoTouch(sim):
        while d.time < 0.2 and not sim.events:
            d.qfrc_applied[dof] = force * p["key_length"] if d.time < push else 0.0
            sim.step(np.zeros(sim.model.nu))
    return sim.events[0].time if sim.events else None


def rearm_table(speeds=(0.2, 0.25, 0.3), forces=(1.0, 3.0, 10.0, 30.0), pushes=(0.002, 0.004, 0.008)):
    rows = [{"speed": v, "force_N": 0.0, "push_s": 0.0, "rearm_s": rearm_time(v)} for v in speeds]
    return rows + [{"speed": v, "force_N": f, "push_s": t, "rearm_s": rearm_time(v, f, t)}
                   for v in speeds for f in forces for t in pushes]


def fixture(sim, fingers=(2, 2, 2), interval=0.3, **tracker):
    """The reference strokes on one key; returns the player with its excitations."""
    strokes = [Stroke(f, 0.25 + i * interval, SPEED) for i, f in enumerate(fingers)]
    player = Player(sim, strokes, **tracker)
    player.play(0.25 + len(fingers) * interval)
    return player


def onsets(events):
    return [(e.time, e.velocity) for e in events if e.kind == "onset"]


def one_stroke_rows():
    """Excitations of a single stroke, 2 ms per row."""
    sim = PianoHand(aim=(2,))
    return fixture(sim, fingers=(2,)).excitations


def _replay(job):
    rows, overrides, timestep = job
    sim = PianoHand(overrides, timestep=timestep, aim=(2,))
    start = time.perf_counter()
    try:
        sim.replay(rows, hold=round(0.002 / timestep), posture=job_posture())
    except FloatingPointError as error:
        return {"error": str(error)}
    result = sim.diagnostics()
    result.update(timestep_s=timestep, onsets=onsets(sim.events),
                  steps_per_s=sim.data.time / timestep / (time.perf_counter() - start))
    return result


_POSTURE = {}


def job_posture():
    """Start posture of the one-stroke fixture (the raised fingers of Player)."""
    if not _POSTURE:
        sim = PianoHand(aim=(2,))
        player = Player(sim, [Stroke(2, 0.25, SPEED)])
        _POSTURE.update(zip(player.names, player.plan(0.0)[0]))
    return _POSTURE


def _tracked(overrides):
    sim = PianoHand(overrides, aim=(2,))
    try:
        fixture(sim, fingers=(2,))
    except (FloatingPointError, ArithmeticError) as error:
        return {"error": str(error)}
    return {"onsets": onsets(sim.events), **sim.diagnostics()}


def peak_memory_MB():
    """Peak resident memory of this process, or None where Python cannot tell."""
    if resource is None:
        return None
    # Kilobytes on Linux, bytes on macOS.
    unit = 1024 ** 2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


def main():
    began = time.perf_counter()
    sim = PianoHand(aim=(2,))
    report = {
        "provenance": sim.provenance(),
        "moment_arms": moment_arm_error(sim),
        "equation_of_motion": equation_of_motion_error(sim),
        "key_touch_weight": static_key_grams(sim),
        "key_return": key_return_time(sim),
        "key_return_robopianist_values": key_return_time(PianoHand(ROBOPIANIST_KEY, aim=(2,))),
        "key_rearm": rearm_table(),
        "strongest_press_N": {str(f): strongest_press(sim, f) for f in FINGERS},
    }
    rows = one_stroke_rows()
    # The single hand's key has no note, so the downweights do not reach it.
    variants = [(name, end, entry[end]) for name, entry in PARAMETERS.items()
                if name != "comment" and not name.startswith("downweight")
                for end in ("low", "high")]
    job_posture()     # filled before the workers are forked
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        steps = pool.map(_replay, [(rows, None, dt) for dt in (0.000125, 0.00025, 0.0005, 0.001, 0.002)])
        fixed = pool.map(_replay, [(rows, {n: v}, 0.001) for n, _, v in variants])
        tracked = pool.map(_tracked, [{n: v} for n, _, v in variants])
        report["time_step"] = list(steps)
        report["sensitivity"] = [
            {"parameter": n, "end": end, "value": v, "same_excitations": a, "same_plan": b}
            for (n, end, v), a, b in zip(variants, fixed, tracked)]
        report["default"] = {"same_excitations": _replay((rows, None, 0.001)), "same_plan": _tracked(None)}
    report["run"] = {
        "machine": platform.machine(), "processor_count": os.cpu_count(), "python": platform.python_version(),
        "cpu": next((line.split(":")[1].strip() for line in open("/proc/cpuinfo") if "model name" in line), None)
        if os.path.exists("/proc/cpuinfo") else None,
        "wall_s": time.perf_counter() - began,
        "peak_memory_MB": peak_memory_MB(),
    }
    REFERENCE.mkdir(exist_ok=True)
    (REFERENCE / "validation.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    done = main()
    for name in ("moment_arms", "equation_of_motion", "key_touch_weight", "key_return",
                 "key_return_robopianist_values", "strongest_press_N", "run"):
        print(name, json.dumps(done[name]))
    for row in done["time_step"]:
        print("dt", {k: row.get(k) for k in ("timestep_s", "onsets", "energy_residual_J", "work_muscle_positive_J", "peak_tip_force_N", "peak_penetration_m", "steps_per_s", "error")})
    print("default", done["default"]["same_excitations"]["onsets"], done["default"]["same_plan"]["onsets"])
    for row in done["sensitivity"]:
        a, b = row["same_excitations"], row["same_plan"]
        fmt = lambda r: [(round(t - 0.25, 3), round(v, 3)) for t, v in r["onsets"]] if "onsets" in r else r["error"]
        print(f"{row['parameter']:24}{row['end']:5}{row['value']:<9} {fmt(a)} {fmt(b)}")
