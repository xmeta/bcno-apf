"""Seated whole body moved by 416 muscles: posture, supports, static balance (#227).

Lengths in m, forces in N, angles in rad. The body faces -y, its left is +x, the floor is z = 0.
"""
import warnings

import mujoco
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import least_squares

from extensor import Slips, dense_levers
from model import set_finger_inertia

THIGH = 0.065      # radius of the upper thigh on the bench (0.08 in MyoSim, below the pelvis shape)
SINK = 0.001       # how far the planned posture presses into bench and floor
SUPPORT = 400.0    # N along one edge of a friction cone that costs as much as a fully active muscle
STRONGEST = 4000.0  # N, upper bound along one edge
SIDES = ("r", "l")
# Percent of body mass, men, de Leva 1996, table 4 (link in README).
MASS = {"head": 6.94, "trunk": 43.46, "arm": 2.71, "forearm": 1.62, "hand": 0.61,
        "thigh": 14.16, "shank": 4.33, "foot": 1.37}
# The first body of each segment; bodies further out belong to it until the next one.
SEGMENTS = {"neck": "head", "humerus": "arm", "ulna": "forearm", "lunate": "hand",
            "femur": "thigh", "tibia": "shank", "talus": "foot"}
# These carry 104% and 226% of their strength as passive tension in relaxed standing.
OVERSTRETCHED = ("rect_abd_r", "rect_abd_l", "EO1_r", "EO1_l")
# Degrees that a knuckle extends beyond straight, and turns to the little finger's and to the thumb's side: means of 31
# adults who moved them themselves, wrist straight (Latz et al. 2017, PMC6436119). The middle finger's turns are the
# means for a wrist bent by 40 degrees either way; the table repeats another finger's row for the straight one.
# MyoSim stops at 0 and 15 degrees.
KNUCKLES = {2: (23, 20.7, 31.2), 3: (26, 20.0, 12.9), 4: (22, 28.0, 8.1), 5: (31, 48.5, 14.8)}
# m, fibres of the little finger's own muscles. MyoSim has 11, 13 and 22 mm, where those of its other fingers have 33 to 54.
# So short, they pull the finger back with more than all its other muscles once it spreads. The lumbrical and the palmar
# interosseous were measured by Jacobson et al. 1992 (as listed in PMC4155599), the abductor in one hand by Mirakhorlo et
# al. 2016 (International Biomechanics 3:40).
FIBRES = {"LU_RB5": 0.0501, "RI5": 0.0236, "UI_UB5": 0.0377}


def share(A, b, effort=1e-3, start=None, top=1.0, bottom=0.0, tolerance=1e-8):
    """x in [bottom, top] minimising |A x - b|^2 + effort |x|^2, and the multipliers to start the next call.

    A x = b is therefore met only nearly: what is left shrinks with `effort`.

    Newton's method on the dual, which has one unknown per equation (77) instead of one per
    muscle and support ray (496).  The dual is convex and piecewise quadratic: the slope along
    a step only rises, so bisection finds the best step length.
    """
    limit = tolerance * (1 + np.abs(b).max())
    eye = np.eye(len(b))

    def newton(y, effort, rounds):
        for _ in range(rounds):
            z = -(A.T @ y) / effort
            slope = y + b - A @ np.clip(z, bottom, top)
            if np.abs(slope).max() <= limit:
                return y, True
            F = A[:, (z > bottom) & (z < top)]
            step = -cho_solve(cho_factor(eye + F @ F.T / effort), slope)
            dz, by, bb = -(A.T @ step) / effort, step @ (y + b), step @ step

            def along(size):
                return by + size * bb + effort * (dz @ np.clip(z + size * dz, bottom, top))

            low, high = 0.0, 1.0
            while along(high) < 0 and high < 1e6:
                low, high = high, 2 * high
            for _ in range(50):
                size = 0.5 * (low + high)
                low, high = (size, high) if along(size) < 0 else (low, size)
            y = y + (1.0 if abs(along(1.0)) < 1e-12 * abs(along(0.0)) else high) * step
        return y, False

    if start is not None:
        y, done = newton(start, effort, 40)
        if done:
            return np.clip(-(A.T @ y) / effort, bottom, top), y
    # From scratch: make effort dear first, then cheaper in steps.
    y, scale = np.zeros(len(b)), 1e6
    while scale >= 1:
        y, done = newton(y, effort * scale, 60)
        if scale == 1:
            break
        y, scale = y / 10, scale / 10
    if not done:
        raise ArithmeticError("load sharing did not converge")
    return np.clip(-(A.T @ y) / effort, bottom, top), y


def whole(duration, unit, name):
    """How many units fit in a duration; refuses anything but a whole positive number."""
    count = duration / unit if np.isfinite(duration) else 0
    if count < 0.5 or abs(count - round(count)) > 1e-6:
        raise ValueError(f"{name} must be a positive whole multiple of {unit} s")
    return round(count)


class SeatedBody:
    """MyoSim's full body on a bench, facing -y, with independent joint coordinates.

    The model ties 51 joints (vertebrae, scapula, clavicle, knee) to others by polynomials.
    `expand` applies them and `tangent` gives d(all velocities)/d(independent velocities).
    """

    def __init__(self, bench=0.46, edge=-0.02, timestep=0.001, as_shipped=False, slips=False):
        """bench: height of the seat. edge: y of its front edge; the hips are near y = 0.06.

        as_shipped keeps MyoSim's segment masses, sluggish fingers, narrow knuckles, short little-finger muscles and
        overstretched abdominal muscles. slips: the tendons that straighten the fingers split in two, see extensor.py. That
        needs a time step of 0.5 ms.
        """
        import myo_sim

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Attaching a spec")
            spec = myo_sim.load_spec("myofullbody")
            spec.worldbody.add_geom(
                name="bench", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.35, 0.17, 0.02],
                pos=[0, edge + 0.17, bench - 0.02], contype=0, conaffinity=1, friction=[0.6, 0.005, 0.0001])
            for side in SIDES:
                spec.geom(f"femur1_col_{side}").size[0] = THIGH
            self._extend(spec)
            self.model = m = spec.compile()
        self.bench = bench
        m.opt.timestep = timestep
        self.data = mujoco.MjData(m)
        if not (m.eq_type == mujoco.mjtEq.mjEQ_JOINT).all():
            raise ValueError("only joints tied to joints are supported")
        tied = {int(m.jnt_dofadr[j]) for j in m.eq_obj1id}
        self.free = np.array([i for i in range(m.nv)
                              if i not in tied and not m.joint(m.dof_jntid[i]).name.startswith(("key", "pedal"))])
        self.names = [m.joint(m.dof_jntid[i]).name for i in self.free]
        self.mass = float(m.body_subtreemass[0])
        if not as_shipped:
            # Published fingers. Below they grow by 3%, with the whole hand, to fit this body's mass.
            for side in SIDES:
                set_finger_inertia(m, side)
                self._free_knuckles(side)
            now = self.segments()
            for body in range(1, m.nbody):
                name = self.segment(body)
                pair = 1 if name in ("head", "trunk") else 2
                scale = MASS[name] * pair / now[name]
                m.body_mass[body] *= scale
                m.body_inertia[body] *= scale
            mujoco.mj_setConst(m, self.data)
            for name in OVERSTRETCHED:
                m.actuator_biasprm[m.actuator(name).id, 7] = 0   # no passive force
        self.slips = Slips(m) if slips else None

    def advance(self):
        """One time step of `data`."""
        if self.slips:
            self.slips.step(self.data)
        else:
            mujoco.mj_step(self.model, self.data)

    def _free_knuckles(self, side):
        """Give the knuckles the range of KNUCKLES and the little finger's own muscles the fibres of FIBRES."""
        m = self.model
        for finger, degrees in KNUCKLES.items():
            back, outwards, inwards = np.radians(degrees)
            m.jnt_range[m.joint(f"mcp{finger}_flexion_{side}").id, 0] = -back
            m.jnt_range[m.joint(f"mcp{finger}_abduction_{side}").id] = -outwards, inwards
        for name, fibre in FIBRES.items():
            i = m.actuator(name if side == "r" else name + "_l").id
            # MuJoCo takes the fibre's length from the lengths of the whole muscle at two given stretches. The middle stays.
            shortest, longest = m.actuator_gainprm[i, :2]
            half = fibre * (longest - shortest) / 2
            m.actuator_lengthrange[i] = m.actuator_lengthrange[i].mean() + np.array([-half, half])

    def _extend(self, spec):
        """For subclasses: add to the model before it is compiled."""

    def segment(self, body):
        """The segment of MASS that a body belongs to."""
        m = self.model
        while body:
            name = m.body(body).name
            if (first := name.removesuffix("_r").removesuffix("_l")) in SEGMENTS:
                return SEGMENTS[first]
            body = m.body_parentid[body]
        return "trunk"

    def segments(self):
        """Percent of body mass in each segment, both sides together."""
        total = dict.fromkeys(MASS, 0.0)
        for body in range(1, self.model.nbody):
            total[self.segment(body)] += 100 * self.model.body_mass[body] / self.mass
        return total

    def ties(self, q):
        """Angle beyond rest of each joint that a tied joint follows; 0 for constants."""
        m = self.model
        leader = m.jnt_qposadr[m.eq_obj2id]
        return np.where(m.eq_obj2id >= 0, q[leader] - m.qpos0[leader], 0.0)

    def expand(self, q):
        """Set every tied joint from the joint it follows; passes let chains settle."""
        m = self.model
        tied = m.jnt_qposadr[m.eq_obj1id]
        for _ in range(3):
            x = self.ties(q)
            q[tied] = m.qpos0[tied] + sum(m.eq_data[:, k] * x ** k for k in range(5))
        return q

    def overlap(self, data):
        """How deep (m) the deepest contact between two parts of the body is.

        Sees only what MuJoCo reports as contacts: the pairs of simple shapes that MyoSim lists, such as an
        upper arm and the torso. Other pairs may pass through each other unnoticed.
        """
        bodies = self.model.geom_bodyid[data.contact.geom]
        own = (self.model.body_rootid[bodies] == self.model.body("Full Body").id).all(1)
        return float(-data.contact.dist[own].min(initial=0.0))          # not a number stays that

    def drift(self, q, speed):
        """Acceleration of the tied joints when the free ones keep their speed.

        All accelerations are tangent(q) @ (free accelerations) + drift(q, speed).
        """
        m = self.model
        tied, leader = m.jnt_dofadr[m.eq_obj1id], m.jnt_dofadr[m.eq_obj2id]
        x, follows = self.ties(q), m.eq_obj2id >= 0
        slope = sum(k * m.eq_data[:, k] * x ** (k - 1) for k in range(1, 5)) * follows
        bend = sum(k * (k - 1) * m.eq_data[:, k] * x ** (k - 2) for k in range(2, 5)) * follows
        result = np.zeros(m.nv)
        for _ in range(3):
            result[tied] = slope * result[leader] + bend * speed[leader] ** 2
        return result

    def tangent(self, q):
        """How all joint speeds follow from the free ones."""
        m = self.model
        tied, leader = m.jnt_dofadr[m.eq_obj1id], m.jnt_dofadr[m.eq_obj2id]
        x = self.ties(q)
        slope = sum(k * m.eq_data[:, k] * x ** (k - 1) for k in range(1, 5)) * (m.eq_obj2id >= 0)
        G = np.zeros((m.nv, len(self.free)))
        G[self.free, np.arange(len(self.free))] = 1
        for _ in range(3):
            G[tied] = slope[:, None] * G[leader]
        return G

    def pose(self, **angles):
        """A posture from joint angles; a name without _r/_l sets both sides."""
        m, q = self.model, self.model.qpos0.copy()
        for name, value in angles.items():
            hits = [n for n in (name, name + "_r", name + "_l")
                    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0]
            if not hits:
                raise KeyError(name)
            for n in hits:
                q[m.joint(n).qposadr[0]] = value
        return self.expand(q)

    def lowest(self, geom, data=None):
        """World position of the lowest point of a contact shape in the current state."""
        m, d = self.model, data or self.data
        g = m.geom(geom).id
        R, centre, size = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        down = R.T @ np.array([0, 0, -1.0])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local = size[0] * down + np.array([0, 0, np.sign(down[2]) * size[1]])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            local = size**2 * down / np.linalg.norm(size * down)
        else:
            raise ValueError(f"{geom} is neither a capsule nor an ellipsoid")
        return centre + R @ local

    def supports(self, data=None):
        """Where bench and floor touch the body: [(name, body, point, axes)], axes[0] the normal."""
        m, d = self.model, data or self.data
        rows = []
        for c in d.contact:
            ours = [g for g in (c.geom1, c.geom2) if m.geom_bodyid[g] != 0]
            if len(ours) != 1:
                continue
            axes = c.frame.reshape(3, 3).copy()
            if ours[0] == c.geom1:
                axes[0] *= -1  # MuJoCo's normal points from geom1 to geom2
            place = "seat" if m.geom("bench").id in (c.geom1, c.geom2) else "foot"
            rows.append((f"{place}:{m.geom(ours[0]).name}", m.geom_bodyid[ours[0]], c.pos.copy(), axes))
        return rows

    def loads(self):
        """Force (N) of the bench and of the floor on the body in the simulation, now."""
        m, d, force = self.model, self.data, np.zeros(6)
        total = {"seat": np.zeros(3), "foot": np.zeros(3)}
        for i, c in enumerate(d.contact):
            if 0 in (first := m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                mujoco.mj_contactForce(m, d, i, force)
                world = c.frame.reshape(3, 3).T @ force[:3]
                seat = m.geom("bench").id in (c.geom1, c.geom2)
                total["seat" if seat else "foot"] += world if first == 0 else -world
        return total

    def support_columns(self, data, friction):
        """Torques of unit pushes along the edges of each friction cone, with their owners."""
        m, columns, owner = self.model, [], []
        for k, (_, body, point, axes) in enumerate(self.supports(data)):
            J = np.zeros((3, m.nv))
            mujoco.mj_jac(m, data, J, None, point, body)
            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ray = axes.T @ np.array([1.0, friction * a, friction * b])
                columns.append(J.T @ ray)
                owner.append((k, ray))
        return np.array(columns).reshape(-1, m.nv).T, owner

    def sit(self, key=0.73, reach=0.40, spread=0.20, lean=0.0, curl=0.45):
        """Posture on the bench, soles on the floor, middle fingertips at height `key`.

        The fingertips lie `reach` in front of the hips and `spread` to each side; `lean` is
        forward bending of the lumbar spine. Everything else is the nearest to a usual posture.
        Returns joint positions and the largest miss (m) of hips, feet and fingertips.
        """
        m, d = self.model, self.data
        usual = dict(
            hip_flexion=1.45, hip_adduction=-0.2, hip_rotation=0.0, knee_angle=1.45, ankle_angle=0.0,
            subtalar_angle=0.0, elv_angle=0.8, shoulder_elv=0.4, shoulder_rot=0.0, elbow_flexion=1.4,
            pro_sup=1.0, flexion=-0.1, deviation=0.0)
        fingers = {f"{joint}{f}_flexion": curl * share for f in (2, 3, 4, 5)
                   for joint, share in (("mcp", 1), ("pm", 1), ("md", 0.6))}
        middle = np.array(list(usual.values()))
        low, high = np.array([m.joint(n + "_r").range for n in usual]).T
        width = high - low
        thighs = [m.geom(f"femur{k}_col_r").id for k in (1, 2)]

        def place(x):
            q = self.pose(flex_extension=-lean, **fingers, **dict(zip(usual, x[:-1])))
            q[:3], q[3:7] = (0, 0, x[-1]), m.qpos0[3:7]
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            return q

        def misses():
            hip = 0.5 * (d.body("femur_r").xpos + d.body("femur_l").xpos)
            tip = d.geom("distph3_coll_2_r").xpos - [hip[0] - spread, hip[1] - reach, key]
            down = [self.lowest(g)[2] + SINK for g in ("foot_col1_r", "foot_col3_r", "bofoot_col1_r")]
            seat = self.lowest("pelvis_col_r")[2] + SINK - self.bench
            inside = [min(0, SINK + mujoco.mj_geomDistance(m, d, g, m.geom("bench").id, 0.1, None)) for g in thighs]
            return np.array([*tip, *down, seat, *inside])

        def error(x):
            place(x)
            across = d.body("5proxph_r").xpos[2] - d.body("2proxph_r").xpos[2]
            wish = [d.body("calcn_r").xpos[0] + 0.14, d.body("toes_r").xpos[0] + 0.17,
                    d.body("lunate_r").xpos[2] - key - 0.05, across]
            return np.concatenate([50 * misses(), 20 * np.array(wish), 0.1 * (x[:-1] - middle) / width])

        fit = least_squares(
            error, np.append(middle, 0.45), x_scale=np.append(width, 0.2), ftol=1e-5, xtol=1e-5,
            bounds=(np.append(low + 0.03 * width, -1), np.append(high - 0.03 * width, 3)))
        q = place(fit.x)
        miss = float(np.abs(misses()).max())
        mujoco.mj_forward(m, d)
        return q, miss

    def muscles(self, data):
        """Muscle forces as `slack + gain * activation`, and moment arms, for the state in `data`."""
        m = self.model
        data.act[:] = 0
        mujoco.mj_fwdPosition(m, data)
        mujoco.mj_fwdVelocity(m, data)
        mujoco.mj_fwdActuation(m, data)
        slack = data.actuator_force.copy()
        data.act[:] = 1
        mujoco.mj_fwdActuation(m, data)
        R = dense_levers(m, data)
        if self.slips:
            self.slips.correct(data.qpos, R)
        return slack, data.actuator_force - slack, R

    def bounds(self, columns, support):
        """Upper bounds of the unknowns: full activation, and STRONGEST for each support edge."""
        return np.concatenate([np.ones(self.model.nu), np.full(columns.shape[1], STRONGEST / support)])

    def balance(self, q, friction=0.6, press=None, effort=1e-3, support=SUPPORT):
        """Muscle activations a and support forces f that hold posture `q` still.

        Minimises |unbalanced|^2 + effort * (sum a^2 + sum (f / support)^2), where unbalanced
        lists the static equations of the free coordinates in N and N m and f runs over the edges
        of the friction cones. So balance is met nearly, not exactly, and spreading the load over
        the supports is part of the cost: muscle activity is the least only given that choice.
        A larger `support` makes support forces cheaper; validate_body.py varies both numbers.

        `press` is {body: (point, force on the hand)} from the keys. `residual_N` and
        `residual_Nm` are what stays unbalanced on the pelvis and on all rotations.
        """
        m, d = self.model, self.data
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, 0, 0
        slack, gain, R = self.muscles(d)
        G = self.tangent(q)
        need = d.qfrc_bias - d.qfrc_passive - R.T @ slack
        for body, (point, force) in (press or {}).items():
            J = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, J, None, np.asarray(point, float), m.body(body).id)
            need = need - J.T @ np.asarray(force, float)
        columns, owner = self.support_columns(d, friction)
        rows = self.supports()
        A = G.T @ np.column_stack([R.T * gain, columns * support])
        b = G.T @ need
        x, _ = share(A, b, effort, top=self.bounds(columns, support))
        force = np.zeros((len(rows), 3))
        for (k, ray), value in zip(owner, x[m.nu:] * support):
            force[k] += ray * value
        d.act[:] = x[:m.nu]
        mujoco.mj_forward(m, d)
        return {
            "activation": x[:m.nu],
            "support": [(name, point, f) for (name, _, point, _), f in zip(rows, force)],
            "residual_N": (A @ x - b)[:3],
            "residual_Nm": (A @ x - b)[3:],
            "com": d.subtree_com[0].copy(),
        }


class Holder:
    """Keeps the body near a posture with muscle excitations only (no hidden joint torques).

    Every `interval` it asks for joint accelerations that pull back to the posture. It finds
    activations and support forces with the same soft trade-off as `SeatedBody.balance`, each
    equation weighed by the inertia of its coordinate. The support forces are only planned:
    in the simulation they come from contact.
    """

    # How many times heavier the end joints of the fingers count than they are. No muscle moves them alone,
    # and being light they would otherwise count most, so that the rest of the finger is bent to serve them.
    END = 30.0

    def __init__(self, body, q, interval=0.005, stiffness=100.0, damping=20.0, effort=0.3, friction=0.4,
                 ahead=5):
        """ahead: number of intervals in which the muscles may reach what is wanted. More is calmer."""
        self.ahead = ahead
        self.steps = whole(interval, body.model.opt.timestep, "interval")
        self.body, self.q, self.interval = body, q.copy(), interval
        self.kp, self.kd, self.effort, self.friction = stiffness, damping, effort, friction
        self.ends = np.flatnonzero([n.startswith("md") for n in body.names])
        self.scratch = mujoco.MjData(body.model)
        self.start, self.unmet = None, 0.0      # unmet: largest torque (N m) not supplied
        self.scratch.qpos[:] = q
        mujoco.mj_fwdPosition(body.model, self.scratch)
        self.com = self.scratch.subtree_com[0].copy()

    def equations(self, data, target, speed=0.0, acceleration=0.0, push=0.0):
        """What the muscles and supports must do now: (A, need) with A x = need, one row per free coordinate.

        x holds activations, then support forces in units of SUPPORT. The third result weighs
        the rows by the inertia of their coordinate.
        """
        b, m = self.body, self.body.model
        slack, gain, R = b.muscles(data)
        G = b.tangent(data.qpos)
        off, full = np.zeros(m.nv), np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, off, 1.0, data.qpos, target)
        feedback = self.kp * off[b.free] + self.kd * (speed - data.qvel[b.free])
        wanted = acceleration + feedback
        mujoco.mj_mulM(m, data, full, G @ wanted + b.drift(data.qpos, data.qvel))
        need = G.T @ (full + data.qfrc_bias - data.qfrc_passive - R.T @ slack - push) + self.carried(data, G, feedback)
        columns, _ = b.support_columns(data, self.friction)
        A = G.T @ np.column_stack([R.T * gain, columns * SUPPORT])
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, data, M)
        self.mass = G.T @ M @ G
        return A, need, 1 / np.sqrt(np.diag(self.mass))

    def carried(self, data, G, feedback):
        """Forces on the free coordinates that move what the body carries along by `feedback`. None here."""
        return 0.0

    def points(self, data):
        """Rows d(motion)/d(free speeds), in m or weighted m, that must be right first. None here."""
        return np.zeros((0, len(self.body.free)))

    def excitation(self, target=None, speed=0.0, acceleration=0.0, push=0.0):
        """416 excitations for the next interval, and the activations they aim at.

        target: joint positions (default: the posture); speed and acceleration: of the free
        coordinates; push: expected torques on all joints from things other than the supports.
        """
        m, d, s = self.body.model, self.body.data, self.scratch
        s.qpos[:], s.qvel[:], s.ctrl[:] = d.qpos, d.qvel, 0
        A, need, _ = self.equations(s, self.q if target is None else target, speed, acceleration, push)
        # Muscles rise and fall at a limited rate, so plan only with what they can reach soon.
        act, slow, prm = d.act, 0.5 + 1.5 * np.clip(d.act, 0, 1), m.actuator_dynprm
        rise = np.minimum(1, self.ahead * self.interval / (prm[:, 0] * slow))
        fall = np.minimum(1, self.ahead * self.interval * slow / prm[:, 1])
        top = self.body.bounds(A[:, m.nu:], SUPPORT)
        bottom = np.zeros_like(top)
        top[:m.nu], bottom[:m.nu] = act + (1 - act) * rise, act * (1 - fall)
        # What is missing counts by the acceleration it causes (Gauss: r' M^-1 r), and the
        # accelerations of the points in `points` count once more.
        self.mass[self.ends, self.ends] *= self.END
        rows = solve_triangular(np.linalg.cholesky(self.mass), np.eye(len(need)), lower=True)
        points = self.points(s)
        if len(points):
            rows = np.vstack([rows, np.linalg.solve(self.mass, points.T).T])
        # Light fingers make some rows large, and rounding leaves up to 1e-7 of the largest.
        x, self.start = share(rows @ A, rows @ need, self.effort, self.start, top, bottom, tolerance=1e-6)
        self.unmet = max(self.unmet, float(np.abs(A @ x - need)[6:].max()))
        goal = x[:m.nu]
        return np.clip(act + (goal - act) / np.where(goal > act, rise, fall), 0, 1), goal

    def settle(self, rounds=4, seconds=0.25):
        """Hold still and take the posture reached as the new one, a few times over.

        A computed posture presses into bench and floor a little differently from the simulated
        one. Pulling back to it for ever costs several times the effort of sitting.
        """
        for _ in range(rounds):
            self.hold(seconds, record=seconds)
            self.q = self.body.data.qpos.copy()
        self.com = self.body.data.subtree_com[0].copy()
        return self.q, self.body.data.act.copy()

    def hold(self, seconds, record=0.05):
        """Run from the current state of `body.data`; return a row every `record` s."""
        every = whole(record, self.interval, "record")
        rounds = whole(seconds, self.interval, "seconds")
        b = self.body
        m, d, rows = b.model, b.data, []
        for i in range(1, rounds + 1):
            d.ctrl[:] = self.excitation()[0]
            for _ in range(self.steps):
                b.advance()
            if i % every == 0:
                off = np.zeros(m.nv)
                mujoco.mj_differentiatePos(m, off, 1.0, self.q, d.qpos)
                load = b.loads()
                rows.append({
                    "time": float(d.time), "seat": load["seat"].tolist(), "feet": load["foot"].tolist(),
                    "com_shift": float(np.linalg.norm(d.subtree_com[0] - self.com)),
                    "largest_turn": float(np.abs(off[b.free][3:]).max()),
                    "effort": float((d.act ** 2).sum())})
        return rows
