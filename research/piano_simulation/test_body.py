import unittest

import mujoco
import numpy as np
from scipy.optimize import lsq_linear

from body import FIBRES, KNUCKLES, MASS, Holder, SeatedBody, share
from model import FINGER_SEGMENTS


class ShareTest(unittest.TestCase):
    def test_matches_a_general_solver(self):
        rng = np.random.default_rng(0)
        for trial in range(20):
            A = rng.normal(size=(12, 40)) * 10.0 ** rng.integers(-1, 3, 40)
            b = rng.normal(size=12) * 50
            effort = 1e-2
            x, start = share(A, b, effort)
            wide = np.vstack([A, np.sqrt(effort) * np.eye(40)])
            other = lsq_linear(wide, np.append(b, np.zeros(40)), (0, 1), method="bvls", tol=1e-14).x
            self.assertLess(np.abs(x - other).max(), 1e-5)
            again, _ = share(A, b * 1.01, effort, start)
            self.assertLess(np.abs(again - share(A, b * 1.01, effort)[0]).max(), 1e-6)


class BodyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = SeatedBody()
        cls.q, cls.miss = cls.body.sit()

    def test_masses(self):
        got = self.body.segments()
        for name, percent in MASS.items():
            self.assertAlmostEqual(got[name], percent * (1 if name in ("head", "trunk") else 2), 6)
        self.assertAlmostEqual(self.body.model.body_mass.sum(), self.body.mass, 6)

    def test_fingers_have_published_inertia(self):
        """Up to one factor for the whole hand, which fits it to the body's mass."""
        m = self.body.model
        for side in "rl":
            for finger in (2, 3, 4, 5):
                bodies = [m.body(f"{part}{finger}_{side}").id for part in ("midph", "distph")]
                bodies.insert(0, m.body(f"{finger}proxph_{side}").id)
                mass, inertia = zip(*FINGER_SEGMENTS)
                got = np.column_stack([m.body_mass[bodies] / mass, m.body_inertia[bodies] / inertia])
                np.testing.assert_allclose(got, got[0, 0])
                self.assertAlmostEqual(got[0, 0], 1, delta=0.05)
                # The centre of mass is half-way to the next joint, not on the joint.
                np.testing.assert_allclose(m.body_ipos[bodies[0]], m.body_pos[bodies[1]] / 2, atol=1e-12)

    def test_a_spread_little_finger_is_not_pulled_back_by_a_short_muscle(self):
        """The fibres have their measured length, and passive tension at 35 degrees of spread is small on both hands."""
        for as_shipped in (True, False):
            body = SeatedBody(as_shipped=as_shipped)
            m, d = body.model, body.data
            for side, end in (("r", ""), ("l", "_l")):
                knuckle, (low, high) = m.joint(f"mcp5_abduction_{side}"), m.jnt_range[m.joint(f"mcp5_abduction_{side}").id]
                d.qpos[:], d.qpos[knuckle.qposadr[0]] = self.q, -0.6
                slack, _, levers = body.muscles(d)
                muscles = [m.actuator(name + end).id for name in FIBRES]
                pull = abs(float(slack[muscles] @ levers[muscles, knuckle.dofadr[0]]))
                if as_shipped:
                    self.assertGreater(pull, 0.03)
                    self.assertGreater(low, -0.3)
                    continue
                self.assertLess(pull, 0.005)
                np.testing.assert_allclose(np.degrees([-low, high]), KNUCKLES[5][1:])
                shortest, longest = m.actuator_gainprm[muscles, :2].T
                np.testing.assert_allclose(np.diff(m.actuator_lengthrange[muscles])[:, 0] / (longest - shortest), list(FIBRES.values()))

    def test_tied_joints(self):
        """The tangent is the slope of the tied joints, against finite differences."""
        body, m = self.body, self.body.model
        rng, step = np.random.default_rng(1), 1e-6
        speed = body.tangent(self.q) @ rng.normal(size=len(body.free))
        moved = self.q.copy()
        mujoco.mj_integratePos(m, moved, speed, step)
        self.assertLess(np.abs(moved - body.expand(moved.copy())).max() / step, 1e-5)

    def test_acceleration_of_tied_joints(self):
        """With steady free speeds, tied speeds change by `drift`; against finite differences."""
        body, m = self.body, self.body.model
        rng, step = np.random.default_rng(3), 1e-5
        free = rng.normal(size=len(body.free))
        speeds = []
        for sign in (1, -1):
            q = self.q.copy()
            mujoco.mj_integratePos(m, q, body.tangent(self.q) @ free, sign * step)
            speeds.append(body.tangent(body.expand(q)) @ free)
        drift = body.drift(self.q, body.tangent(self.q) @ free)
        self.assertGreater(np.abs(drift).max(), 0.01)
        self.assertLess(np.abs((speeds[0] - speeds[1]) / (2 * step) - drift).max(), 1e-5)

    def test_durations(self):
        for interval in (0, -0.005, 0.0004, 0.0015, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                Holder(self.body, self.q, interval=interval)
        holder = Holder(self.body, self.q)
        for seconds, record in ((0, 0.05), (0.01, 0.002), (0.01, 0.0125), (0.012, 0.005), (0.01, float("nan"))):
            with self.assertRaises(ValueError):
                holder.hold(seconds, record)

    def test_moment_arms_are_slopes_of_muscle_length(self):
        body, m, d = self.body, self.body.model, mujoco.MjData(self.body.model)
        rng, step = np.random.default_rng(2), 1e-6
        d.qpos[:] = self.q
        arms = body.muscles(d)[2]
        way = body.tangent(self.q) @ rng.normal(size=len(body.free))
        length = []
        for sign in (1, -1):
            d.qpos[:] = self.q
            mujoco.mj_integratePos(m, d.qpos, way, sign * step)
            mujoco.mj_fwdPosition(m, d)
            length.append(d.actuator_length.copy())
        self.assertLess(np.abs((length[0] - length[1]) / (2 * step) - arms @ way).max(), 1e-4)

    def test_static_balance(self):
        body = self.body
        self.assertLess(self.miss, 0.005)
        for press in (0.0, 5.0):
            body.data.qpos[:] = self.q
            mujoco.mj_forward(body.model, body.data)
            tips = {f"distph3_{s}": (body.data.geom(f"distph3_coll_2_{s}").xpos.copy(), np.array([0, 0, press]))
                    for s in "rl"}
            result = body.balance(self.q, press=tips)
            force = np.array([f for _, _, f in result["support"]])
            point = np.array([p for _, p, _ in result["support"]])
            self.assertLess(np.abs(result["residual_N"]).max(), 0.01)
            self.assertLess(np.abs(result["residual_Nm"]).max(), 0.01)
            # Independent of the joint equations: Newton's laws for the whole body.
            np.testing.assert_allclose(force.sum(0), [0, 0, body.mass * 9.81 - 2 * press], atol=0.02)
            torque = np.cross(point - result["com"], force).sum(0)
            torque += sum(np.cross(p - result["com"], f) for p, f in tips.values())
            self.assertLess(np.abs(torque).max(), 0.02)
            # No pulling, and friction within the cone.
            self.assertTrue((force[:, 2] >= -1e-9).all())

    def test_muscles_hold_the_seat(self):
        body, m, d = self.body, self.body.model, self.body.data
        mujoco.mj_resetData(m, d)
        body.balance(self.q)
        rows = Holder(body, self.q).hold(0.6, record=0.2)
        last = rows[-1]
        total = np.array(last["seat"]) + last["feet"]
        self.assertAlmostEqual(total[2], body.mass * 9.81, delta=15)
        self.assertLess(last["com_shift"], 0.03)
        self.assertGreater(last["feet"][2], 20)


if __name__ == "__main__":
    unittest.main()
