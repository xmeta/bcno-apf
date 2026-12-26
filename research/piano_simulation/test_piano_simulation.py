import itertools
import json
import math
from pathlib import Path
import unittest

import mujoco
import numpy as np

from control import MuscleTracker, Player, Stroke, moment_arms, muscle_lines, share_load, smooth
from model import DEFAULTS, FINGER_ARMATURE, PARAMETERS, POSTURE, ROBOPIANIST_KEY, Event, PianoHand, resolve
from score import Note, Tolerance, evaluate
import validate

STROKE = json.loads((Path(__file__).parent / "reference" / "stroke.json").read_text(encoding="utf-8"))


def replay(sim, rows=None):
    hold = round(STROKE["row_s"] / sim.timestep)
    rows = STROKE["excitations"] if rows is None else rows
    return sim.replay(rows, hold=hold, posture=STROKE["posture"])


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = PianoHand(aim=(2,))

    def test_parameters_are_documented(self):
        for name, entry in PARAMETERS.items():
            if name == "comment":
                continue
            with self.subTest(name):
                self.assertLessEqual(entry["low"], entry["value"])
                self.assertLessEqual(entry["value"], entry["high"])
                self.assertIn(entry["basis"], ("literature", "upstream", "chosen", "assumed"))
                self.assertTrue(entry["unit"] and entry["source"])

    def test_refuses_bad_parameters(self):
        for bad in ({"nonsense": 1}, {"key_mass": float("nan")}, {"key_mass": -1}, {"key_mass": True},
                    {"rearm_depth": 0.009}, {"key_mass_after_letoff": 0.3}, {"balance_rise": 0}):
            with self.subTest(bad), self.assertRaises(ValueError):
                resolve(bad)
        self.assertEqual(resolve(), DEFAULTS)
        resolve(ROBOPIANIST_KEY)

    def test_only_muscles_move_the_hand(self):
        m = self.sim.model
        self.assertEqual((m.nu, len(self.sim.hand_dofs)), (39, 23))
        self.assertTrue((m.actuator_dyntype == mujoco.mjtDyn.mjDYN_MUSCLE).all())
        self.assertTrue((m.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE).all())
        self.assertTrue((m.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON).all())
        self.sim.reset()
        self.sim.refresh()
        # No muscle acts on the key directly.
        np.testing.assert_array_equal(moment_arms(m, self.sim.data)[:, self.sim.key_dofs], 0)

    def test_moment_arms_are_length_derivatives(self):
        found = validate.moment_arm_error(self.sim, poses=5)
        self.assertLess(found["largest_error_m"], 1e-6)
        self.assertGreater(found["compared"], 0.95 * found["of"])

    def test_equation_of_motion_with_contact(self):
        found = validate.equation_of_motion_error(self.sim)
        self.assertGreater(found["contacts_seen"], 0)
        self.assertLess(found["largest_error_Nm"], 1e-4)

    def test_muscle_force_and_activation(self):
        """Compare with the published formulas, written out again here."""
        m, d = self.sim.model, self.sim.data
        rng = np.random.default_rng(3)
        for _ in range(20):
            low, high = m.jnt_range.T
            d.qpos[:] = low + (high - low) * rng.random(m.nq)
            d.qvel[:] = rng.normal(0, 3, m.nv)
            d.act[:], d.ctrl[:] = rng.random(m.nu), rng.random(m.nu)
            mujoco.mj_forward(m, d)
            gain, passive = muscle_lines(m, d)
            np.testing.assert_allclose(d.actuator_force, gain * d.act + passive, atol=1e-9)
            for i in range(m.nu):
                r0, r1, force, _, lmin, lmax, vmax, fpmax, fvmax = m.actuator_gainprm[i, :9]
                a, b = m.actuator_lengthrange[i]
                optimal = (b - a) / (r1 - r0)
                length = r0 + (d.actuator_length[i] - a) / optimal
                speed = d.actuator_velocity[i] / (optimal * vmax)
                self.assertAlmostEqual(
                    gain[i], -force * force_length(length, lmin, lmax) * force_velocity(speed, fvmax), places=6)
                u, act = d.ctrl[i], d.act[i]
                rise, fall = m.actuator_dynprm[i, :2]
                time = rise * (0.5 + 1.5 * act) if u > act else fall / (0.5 + 1.5 * act)
                self.assertAlmostEqual(d.act_dot[i], (u - act) / time, places=6)
                self.assertGreater(passive[i], -force * fpmax * 4)
                self.assertLessEqual(passive[i], 0)

    def test_key_touch_weight_and_return(self):
        grams = validate.static_key_grams(self.sim, step=1.0)
        self.assertAlmostEqual(grams["down_g"], 50, delta=2)
        self.assertAlmostEqual(grams["up_g"], 20, delta=2)
        for key in ({}, ROBOPIANIST_KEY, {"key_mass_after_letoff": 0.208}):
            with self.subTest(key):
                found = validate.key_return_time(PianoHand(key, aim=(2,)))
                self.assertAlmostEqual(found["simulated_s"] / found["theory_s"], 1, delta=0.03)

    def test_hammer_changes_the_inertia_used_by_the_solver(self):
        sim, m = PianoHand(aim=(2,)), None
        m = sim.model
        for coupled, mass in ((True, 0.208), (False, 0.045), (True, 0.208)):
            sim.coupled[0] = coupled
            sim._set_key_inertia()
            sim.refresh()
            dense = np.zeros((m.nv, m.nv))
            mujoco.mj_fullM(m, sim.data, dense)
            dof = sim.key_dofs[0]
            self.assertAlmostEqual(dense[dof, dof], mass * 0.22 ** 2, places=7)

    def test_enslaving_reaches_neighbours_only(self):
        sim = self.sim
        command = np.zeros(sim.model.nu)
        command[sim.muscles.index("FDP3_r")] = 1
        reached = dict(zip(sim.muscles, sim.coupling @ command))
        self.assertEqual({k for k, v in reached.items() if v}, {"FDP2_r", "FDP3_r", "FDP4_r"})
        self.assertAlmostEqual(reached["FDP2_r"], DEFAULTS["enslaving"])


def force_length(length, low, high):
    if not low <= length <= high:
        return 0.0
    left, right = (low + 1) / 2, (1 + high) / 2
    if length <= left:
        return ((length - low) / (left - low)) ** 2 / 2
    if length <= 1:
        return 1 - ((1 - length) / (1 - left)) ** 2 / 2
    if length <= right:
        return 1 - ((length - 1) / (right - 1)) ** 2 / 2
    return ((high - length) / (high - right)) ** 2 / 2


def force_velocity(speed, most):
    if speed <= -1:
        return 0.0
    if speed <= 0:
        return (speed + 1) ** 2
    if speed <= most - 1:
        return most - (most - 1 - speed) ** 2 / (most - 1)
    return most


class Running(unittest.TestCase):
    def test_reference_stroke(self):
        sim = PianoHand(aim=(2,))
        depth = replay(sim)
        # Fingertip impacts amplify rounding, hence not bit for bit between machines.
        np.testing.assert_allclose(depth[:, 0], STROKE["key_depth_m"], atol=5e-5)
        self.assertEqual([e.kind for e in sim.events], [e["kind"] for e in STROKE["events"]])
        for now, stored in zip(sim.events, STROKE["events"]):
            self.assertAlmostEqual(now.time, stored["time"], delta=5e-4)
            self.assertAlmostEqual(now.velocity, stored["velocity"], delta=5e-3)
        self.within_tolerances(sim)

    def within_tolerances(self, sim):
        found = sim.diagnostics()
        self.assertLess(found["peak_penetration_m"], 0.002)
        self.assertLess(found["peak_limit_overshoot"], 0.05)
        self.assertLess(sim.key_depth().max(), sim.p["key_travel"] + 0.0006)

    def test_replay_and_restore_are_exact(self):
        sim, rows = PianoHand(aim=(2,)), np.array(STROKE["excitations"])
        first = replay(sim)
        events, end = list(sim.events), sim.diagnostics()
        np.testing.assert_array_equal(first, replay(PianoHand(aim=(2,))))
        replay(sim, rows[:140])
        saved = sim.snapshot()
        for attempt in range(2):
            if attempt:
                sim.restore(saved)
            for row in rows[140:]:
                for _ in range(2):
                    sim.step(row)
            self.assertEqual(sim.events, events)
            self.assertEqual(sim.diagnostics(), end)

    def test_seeded_start(self):
        sim = PianoHand(aim=(2,))
        a, b, c = (sim.reset(seed=s, noise=0.02)["qpos"] for s in (1, 1, 2))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a != c).any())

    def test_energy_balance_and_time_step(self):
        found = {dt: PianoHand(timestep=dt, aim=(2,)) for dt in (0.00025, 0.0005, 0.001)}
        residual, onset = {}, {}
        for dt, sim in found.items():
            replay(sim)
            residual[dt] = abs(sim.diagnostics()["energy_residual_J"])
            onset[dt] = next(e for e in sim.events if e.kind == "onset")
            self.within_tolerances(sim)
        moved = found[0.001].diagnostics()["work_muscle_positive_J"]
        self.assertLess(residual[0.001], 0.02 * moved)
        self.assertLess(residual[0.0005], 0.7 * residual[0.001])
        self.assertAlmostEqual(onset[0.001].time, onset[0.0005].time, delta=0.002)
        self.assertAlmostEqual(onset[0.001].velocity, onset[0.0005].velocity, delta=0.005)
        self.assertAlmostEqual(onset[0.0005].velocity, onset[0.00025].velocity, delta=0.005)

    def test_hammer_events_keep_speed_or_momentum(self):
        """Let-off keeps the key's speed; re-arming keeps its angular momentum. A finger is on the key."""
        gaps = {}
        for dt in (0.0005, 0.001, 0.002):
            sim, seen = PianoHand(timestep=dt, aim=(2,)), []
            change = sim._change_inertia

            def watched(i, coupled, sim=sim, change=change, seen=seen):
                before, work = sim.data.qvel.copy(), sim.work["hammer"]
                change(i, coupled)
                seen.append((coupled, before, sim.data.qvel.copy(), sim.work["hammer"] - work, sim.data.ncon))
            sim._change_inertia = watched
            replay(sim)
            self.assertEqual([s[0] for s in seen], [False, True])
            self.assertGreater(seen[0][4], 0)
            length, dof = sim.p["key_length"], sim.key_dofs[0]
            whole, bare = sim.p["key_mass"] * length ** 2, sim.p["key_mass_after_letoff"] * length ** 2
            for (coupled, before, after, work, _), event in zip(seen, (sim.events[0], sim.events[1])):
                old, new = (bare, whole) if coupled else (whole, bare)
                self.assertAlmostEqual(after[dof], before[dof] * (old / new if coupled else 1), places=12)
                self.assertAlmostEqual(work, (new * after[dof] ** 2 - old * before[dof] ** 2) / 2, places=12)
                self.assertLess(work, 0)        # neither event may add energy
                np.testing.assert_array_equal(np.delete(after, dof), np.delete(before, dof))
                # The switch happens up to one step late: its speed nears the event's speed.
                gaps.setdefault(event.kind, []).append(abs(before[dof] * length - event.velocity))
        for kind, (fine, middle, coarse) in gaps.items():
            with self.subTest(kind):
                self.assertLess(fine, 0.004)
                self.assertLess(coarse, 0.02)

    def test_relaxed_muscles_do_not_add_energy(self):
        sim = PianoHand(aim=(2,))
        sim.reset(posture={"flexion_r": -0.3})
        sim.refresh()
        energy = [sim.data.energy.sum()]
        for _ in range(500):
            sim.step(np.zeros(sim.model.nu))
            sim.refresh()
            energy.append(sim.data.energy.sum())
        # Passive muscle tension is elastic and may return a little stored energy.
        self.assertLess(energy[-1], energy[0])
        self.assertLess(max(np.diff(energy)), 1e-4)

    def test_neighbouring_keys(self):
        sim = PianoHand(aim=(2,), keys=(-1, 0, 1))
        sim.reset()
        x = [sim.data.body(f"key{i}").xpos[0] for i in range(3)]
        self.assertAlmostEqual(x[0] - x[1], 0.0235)
        self.assertGreater(x[0], x[2])      # higher keys lie to the player's right, at -x
        self.assertEqual(sim.key_depth().shape, (3,))

    def test_step_refuses_bad_input(self):
        sim = PianoHand(aim=(2,))
        for bad in (np.zeros(3), np.full(39, np.nan)):
            with self.assertRaises(ValueError):
                sim.step(bad)


class Control(unittest.TestCase):
    def test_load_sharing_is_optimal(self):
        rng = np.random.default_rng(5)
        for _ in range(50):
            matrix, torque = rng.normal(size=(6, 15)), rng.normal(size=6) * 5
            a = share_load(matrix, torque, 1e-3)
            gradient = matrix.T @ (matrix @ a - torque) + 1e-3 * a
            self.assertTrue(((a >= 0) & (a <= 1)).all())
            self.assertLess(np.abs(gradient[(a > 0) & (a < 1)]).max(initial=0), 1e-7)
            self.assertGreaterEqual(gradient[a == 0].min(initial=0), -1e-7)
            self.assertLessEqual(gradient[a == 1].max(initial=0), 1e-7)

    def test_smooth(self):
        self.assertEqual([float(smooth(x)) for x in (-1, 0, 0.5, 1, 2)], [0, 0, 0.5, 1, 1])

    def test_excitations_stay_in_range_and_hold_the_hand(self):
        sim = PianoHand(aim=(2,))
        tracker = MuscleTracker(sim)
        rest = np.array([POSTURE[sim.model.joint(int(j)).name] for j in sim.hand_dofs])
        sim.reset()
        for _ in range(150):
            u = tracker.excitation(rest, 0, 0)
            self.assertTrue(((u >= 0) & (u <= 1)).all())
            sim.step(u)
            sim.step(u)
        error = np.abs(sim.data.qpos[sim.hand_dofs] - rest)
        self.assertLess(error[:3].max(), 0.03)      # forearm and wrist
        self.assertLess(error.max(), 0.35)          # end joints sag; see README

    def test_repeated_strokes_with_one_finger(self):
        sim = PianoHand(aim=(2,))
        events = Player(sim, [Stroke(2, 0.25 + 0.3 * i, 0.25) for i in range(3)],
                        stiffness=5000.0, damping=110.0).play(1.15)
        self.assertEqual(len([e for e in events if e.kind == "onset"]), 3)

    def test_refuses_bad_strokes(self):
        with self.assertRaises(ValueError):
            Player(PianoHand(aim=(2,)), [Stroke(2, 0.2, 0.0)])


class Repeat(unittest.TestCase):
    def test_a_push_makes_the_key_return_sooner(self):
        free, pushed = validate.rearm_time(0.25), validate.rearm_time(0.25, force=10.0, push=0.004)
        self.assertGreater(free, 0.055)
        self.assertLess(pushed, 0.050)
        # The time step does not decide this.
        self.assertAlmostEqual(pushed, validate.rearm_time(0.25, force=10.0, push=0.004, timestep=0.00005), delta=0.001)


class Size(unittest.TestCase):
    def test_fingers_have_the_measured_inertia(self):
        sim = PianoHand(aim=(2,))
        m, d = sim.model, sim.data
        sim.reset(posture={name: 0.0 for name in POSTURE})
        mass = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, mass)
        knuckle = mass[(m.joint("mcp2_flexion_r").dofadr[0],) * 2]
        # Straight index finger of Wu et al. 2008: 0.56e-4 kg m2; MyoSim has 4.1e-4.
        self.assertAlmostEqual(knuckle, 0.56e-4 + FINGER_ARMATURE, delta=0.06e-4)

    def test_scaling_laws(self):
        def measures(sim):
            m, d = sim.model, sim.data
            rng = np.random.default_rng(0)
            low, high = m.jnt_range[sim.hand_dofs].T
            d.qpos[sim.hand_dofs] = rng.uniform(low, high)
            d.act[:] = 0.3
            mujoco.mj_forward(m, d)
            mass = np.zeros((m.nv, m.nv))
            mujoco.mj_fullM(m, d, mass)
            hand = sim.hand_dofs
            return (d.actuator_length.copy(), d.actuator_force.copy(), d.qfrc_actuator[hand].copy(),
                    np.diag(mass)[hand].copy(), m.jnt_stiffness[hand].copy(), m.dof_damping[hand].copy())

        normal = measures(PianoHand(aim=(2,)))
        for size in (0.9, 1.1):
            for found, was, power in zip(measures(PianoHand(aim=(2,), size=size)), normal, (1, 2, 3, 5, 3, 3)):
                np.testing.assert_allclose(found, was * size ** power, rtol=1e-6, atol=1e-12)
        with self.assertRaises(ValueError):
            PianoHand(size=2.0)


class Score(unittest.TestCase):
    notes = [Note(0, 0.1, 0.2, 0.25), Note(0, 0.4, 0.5, 0.25)]

    def played(self, *onsets, speed=0.25, key=0):
        return [e for t in onsets for e in (Event("onset", t, key, speed), Event("rearm", t + 0.1, key, -0.1),
                                            Event("release", t + 0.1, key, -0.1))]

    def test_counts(self):
        def counts(events):
            found = evaluate(self.notes, events)
            return found["correct"], found["missed"], found["extra"]
        self.assertEqual(counts(self.played(0.1, 0.4)), (2, 0, 0))
        self.assertEqual(counts(self.played(0.1)), (1, 1, 0))
        self.assertEqual(counts(self.played(0.1, 0.25, 0.4)), (2, 0, 1))
        self.assertEqual(counts(self.played(0.1, 0.4, key=1)), (0, 2, 2))
        self.assertEqual(counts(self.played(0.1, 0.4, speed=0.4)), (0, 0, 0))
        self.assertEqual(counts(self.played(0.1, 0.4)[:-1]), (1, 0, 0))     # second note never released
        self.assertEqual(counts([]), (0, 2, 0))

    def test_repeated_notes_are_matched_in_order(self):
        """Taking the nearest stroke first would leave the second note without one."""
        wanted = [Note(0, 0.100, 0.115, 0.25), Note(0, 0.130, 0.145, 0.25)]
        events = [e for t in (0.081, 0.111) for e in (Event("onset", t, 0, 0.25), Event("release", t + 0.015, 0, -0.1))]
        found = evaluate(wanted, events)
        self.assertEqual((found["correct"], found["missed"], found["extra"]), (2, 0, 0))
        self.assertAlmostEqual(found["notes"][0]["onset_error"], -0.019)

    def test_matching_against_all_matchings(self):
        rng = np.random.default_rng(7)
        tolerance = Tolerance()
        for _ in range(300):
            wanted = [Note(0, t, t + 0.05, 0.25) for t in np.sort(rng.uniform(0, 0.1, rng.integers(0, 5)))]
            played = np.sort(rng.uniform(0, 0.1, rng.integers(0, 5)))
            speeds = rng.choice([0.25, 0.5], len(played))
            # One key cannot overlap itself, so each release comes right before the next onset.
            ends = np.append(played[1:], 0.13)
            events = [e for t, end, v in zip(played, ends, speeds)
                      for e in (Event("onset", t, 0, v), Event("release", end, 0, -0.1))]
            best = (0, 0, 0.0)
            for size in range(min(len(wanted), len(played)) + 1):
                for ours in itertools.combinations(range(len(wanted)), size):
                    for theirs in itertools.combinations(range(len(played)), size):
                        errors = [abs(played[j] - wanted[i].onset) for i, j in zip(ours, theirs)]
                        if all(e <= tolerance.onset for e in errors):
                            right = sum(speeds[j] == 0.25 and abs(ends[j] - wanted[i].release) <= tolerance.release
                                        for i, j in zip(ours, theirs))
                            best = max(best, (size, right, -sum(errors)))
            found = evaluate(wanted, events)
            self.assertEqual((found["wanted"] - found["missed"], found["correct"]), best[:2])
            self.assertEqual(found["extra"], len(played) - best[0])
            error = sum(abs(r["onset_error"]) for r in found["notes"] if r["matched"])
            self.assertAlmostEqual(error, -best[2])

    def test_errors_and_bad_notes(self):
        row = evaluate(self.notes[:1], self.played(0.11, speed=0.3))["notes"][0]
        self.assertTrue(math.isclose(row["onset_error"], 0.01) and math.isclose(row["speed_error"], 0.2))
        for bad in (Note(0, 0.2, 0.1, 1), Note(0, 0.1, 0.2, 0), Note(0, math.nan, 0.2, 1)):
            with self.assertRaises(ValueError):
                evaluate([bad], [])


if __name__ == "__main__":
    unittest.main()
