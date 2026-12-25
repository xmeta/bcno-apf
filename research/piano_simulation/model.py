"""One muscle-driven right hand and one or more piano keys in MuJoCo (issue #227).

The hand is MyoSim's MyoHand (23 joints, 39 muscles, elbow fixed in space).
Only muscle excitations move it: no joint has a motor. SI units throughout.
"""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import warnings

import mujoco
import myo_sim
import numpy as np

from keys import (DEFAULTS, PARAMETERS, ROBOPIANIST_KEY, Event, KeyMechanics,  # noqa: F401
                  events_as_dicts, resolve)

FINGERS = (1, 2, 3, 4, 5)
TIP_SITES = {1: "THtip_r", 2: "IFtip_r", 3: "MFtip_r", 4: "RFtip_r", 5: "LFtip_r"}
TIP_BODIES = {1: "distal_thumb_r", 2: "distph2_r", 3: "distph3_r", 4: "distph4_r", 5: "distph5_r"}
FINGER_BODIES = {
    1: ("proximal_thumb_r", "distal_thumb_r"),
    2: ("2proxph_r", "midph2_r", "distph2_r"),
    3: ("3proxph_r", "midph3_r", "distph3_r"),
    4: ("4proxph_r", "midph4_r", "distph4_r"),
    5: ("5proxph_r", "midph5_r", "distph5_r"),
}
# Mass (kg) and principal moments of inertia (kg m2) about the centre of mass of the proximal, middle
# and distal segment of an index finger with its flesh: about the axis of bending, across it, and along
# the segment. Wu et al. 2008, doi:10.1016/j.jbiomech.2007.09.025, table 1, calculated there from measured
# dimensions. Used for fingers 2 to 5. MyoSim puts every centre of mass on the joint and gives each segment
# 1e-4 kg m2 and each joint as much again: seven times too much for a straight finger at the knuckle.
FINGER_SEGMENTS = ((0.0155, (2.83e-6, 2.86e-6, 6.48e-7)), (0.00679, (4.51e-7, 4.84e-7, 2.32e-7)),
                   (0.00391, (1.70e-7, 1.90e-7, 1.04e-7)))
FINGER_ARMATURE = 5e-6      # kg m2, an assumption: only steadies the numerics
# The upper arm is lifted sideways by this angle (rad). With the elbow fixed, the
# forearm then needs less pronation for a level palm. Past about 1.1 rad of
# pronation MyoHand's pronator teres turns into a supinator, so stay below that.
SHOULDER_ABDUCTION = 0.45
# A curved hand, palm down.
POSTURE = {
    "pro_sup_r": 1.0, "flexion_r": 0.0, "deviation_r": 0.0,
    "cmc_flexion_r": 0.0, "cmc_abduction_r": 0.0, "mp_flexion_r": 0.0, "ip_flexion_r": -0.2,
    **{f"mcp{f}_flexion_r": 0.2 for f in (2, 3, 4, 5)},
    **{f"mcp{f}_abduction_r": 0.0 for f in (2, 3, 4, 5)},
    **{f"pm{f}_flexion_r": 0.5 for f in (2, 3, 4, 5)},
    **{f"md{f}_flexion_r": 0.3 for f in (2, 3, 4, 5)},
}
# Distance from the key front to the finger tips in the start posture.
STRIKE_FROM_FRONT = 0.05
KEY_CLEARANCE = 0.004
# Fields of the compiled model that a running simulation changes.
CHANGING_FIELDS = ("dof_armature", "dof_M0", "dof_invweight0", "body_invweight0")
STRENGTH_GROUPS = ("FDS", "FDP", "EDC")


def _joint_settings(name, p):
    """Damping and passive stiffness of a hand joint."""
    if name == "pro_sup_r":
        return p["forearm_damping"], 0.0
    if name in ("flexion_r", "deviation_r"):
        return p["wrist_damping"], 0.0
    if name.startswith("mcp"):
        return p["finger_mcp_damping"], p["finger_mcp_stiffness"]
    if name.startswith("pm"):
        return p["finger_pip_damping"], p["finger_ip_stiffness"]
    if name.startswith("md"):
        return p["finger_dip_damping"], p["finger_ip_stiffness"]
    return p["thumb_damping"], p["thumb_stiffness"]


def _compile(spec):
    with warnings.catch_warnings():
        # MyoSim attaches its parts without a name prefix.
        warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
        return spec.compile()


@lru_cache(maxsize=1)
def _myohand():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return myo_sim.load_spec("myohand_r")


def _resize(spec, size):
    """Make the arm `size` times as long, wide and thick, keeping its shape.

    Muscle and tendon lengths and moment arms grow with size. Muscle force grows with the muscle's
    cross-section, size**2, so joint torques grow with size**3, and passive joint stiffness and
    damping do too (_hand_spec). Masses grow with size**3, moments of inertia with size**5.
    """
    for mesh in spec.meshes:
        mesh.scale = mesh.scale * size
    for body in spec.bodies:
        if body.name == "world":
            continue
        body.pos = body.pos * size
        body.ipos = body.ipos * size
        if body.explicitinertial:
            body.mass, body.inertia = body.mass * size ** 3, body.inertia * size ** 5
            body.fullinertia = body.fullinertia * size ** 5         # not a number where unused
    for geom in spec.geoms:
        geom.pos, geom.size, geom.fromto = geom.pos * size, geom.size * size, geom.fromto * size
        if math.isfinite(geom.mass):
            geom.mass = geom.mass * size ** 3
    for site in spec.sites:
        site.pos, site.size = site.pos * size, site.size * size
    for joint in spec.joints:
        joint.pos, joint.armature = joint.pos * size, joint.armature * size ** 5
    for muscle in spec.actuators:
        muscle.lengthrange = muscle.lengthrange * size
        for name in ("gainprm", "biasprm"):
            values = np.array(getattr(muscle, name))
            values[2] *= size ** 2          # peak force
            setattr(muscle, name, values)


def set_finger_inertia(model, side="r", size=1.0, armature=FINGER_ARMATURE, stretch=None):
    """Give fingers 2 to 5 of a compiled model the masses above, half-way along each segment.

    stretch: {finger: length relative to the index finger's}, for segments that grow with it in every
    direction; by default all four fingers are as heavy as the index finger. Call mj_setConst afterwards.
    """
    m = model
    for finger in (2, 3, 4, 5):
        k = size * (stretch or {}).get(finger, 1.0)
        bodies = [m.body(name.removesuffix("r") + side).id for name in FINGER_BODIES[finger]]
        tip = m.site(TIP_SITES[finger].removesuffix("r") + side).pos
        for body, end, (mass, inertia) in zip(bodies, (m.body_pos[bodies[1]], m.body_pos[bodies[2]], tip), FINGER_SEGMENTS):
            joints = range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body])
            bend = next(m.jnt_axis[j] for j in joints if "flexion" in m.joint(j).name)
            along = end / np.linalg.norm(end)
            across = np.cross(along, bend)
            across /= np.linalg.norm(across)
            axes = np.column_stack([np.cross(across, along), across, along])
            m.body_mass[body], m.body_inertia[body] = mass * k ** 3, np.array(inertia) * k ** 5
            m.body_ipos[body] = end / 2
            mujoco.mju_mat2Quat(m.body_iquat[body], axes.ravel())
            for joint in joints:
                m.dof_armature[m.jnt_dofadr[joint]] = armature * size ** 5


def _hand_spec(p, size=1.0):
    spec = _myohand().copy()
    if size != 1:
        _resize(spec, size)
    for pair in list(spec.pairs):
        spec.delete(pair)
    touching = {body for bodies in FINGER_BODIES.values() for body in bodies}
    for geom in list(spec.geoms):
        # Only finger segments touch keys. Finger-finger contact is left out.
        collides = geom.parent.name in touching and geom.contype
        geom.contype, geom.conaffinity = (1 if collides else 0), 0
        if collides:
            geom.friction = [p["tip_friction"], 0.005, 0.0001]
            geom.solref = [p["tip_contact_time"], 1.0]
            geom.margin = 0.0
    spec.body("Full Body").quat = [math.cos(SHOULDER_ABDUCTION / 2), 0, math.sin(SHOULDER_ABDUCTION / 2), 0]
    for joint in spec.joints:
        damping, stiffness = _joint_settings(joint.name, p)
        joint.damping = [damping * size ** 3, 0, 0]
        joint.stiffness = [stiffness * size ** 3, 0, 0]
        # Passive springs rest in the start posture: an assumption.
        joint.springref = math.degrees(POSTURE[joint.name]) if spec.compiler.degree else POSTURE[joint.name]
        joint.solref_limit = [0.005, 1.0]
    return spec


def lowest_tip(model, data, finger):
    """Lowest point (x, y, z) of the finger's last segment in this posture."""
    best = None
    body = model.body(TIP_BODIES[finger]).id
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != body or not model.geom_contype[geom]:
            continue
        size, rot = model.geom_size[geom], data.geom_xmat[geom].reshape(3, 3)
        down = -rot[2]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local = np.array([0, 0, np.sign(down[2]) * size[1]]) + size[0] * down
        else:
            local = size * down / np.linalg.norm(down)
        point = data.geom_xpos[geom] + rot @ local
        if best is None or point[2] < best[2]:
            best = point
    return best


class PianoHand(KeyMechanics):
    """Deterministic simulator. One call of step() advances one time step."""

    def __init__(self, overrides=None, *, timestep=0.001, keys=(0,), aim=(2, 3), size=1.0):
        """keys: white-key offsets (0 = the played key); aim: fingers whose mean
        sideways position is centred on key 0; size: of hand and arm, 1 = as in MyoSim."""
        if not 1e-5 <= timestep <= 0.002:
            raise ValueError("timestep outside 0.00001-0.002 s")
        if 0 not in keys or len(set(keys)) != len(keys):
            raise ValueError("keys must be distinct and contain 0")
        if not 0.7 <= size <= 1.3:
            raise ValueError("size outside 0.7-1.3")
        self.p = p = resolve(overrides)
        self.keys, self.aim, self.timestep, self.size = tuple(keys), tuple(aim), timestep, float(size)

        probe = _compile(_hand_spec(p, size))
        data = mujoco.MjData(probe)
        for name, value in POSTURE.items():
            data.joint(name).qpos[0] = value
        mujoco.mj_forward(probe, data)
        tips = np.array([lowest_tip(probe, data, f) for f in self.aim])

        spec = _hand_spec(p, size)
        x, front = tips[:, 0].mean(), tips[:, 1].mean() + STRIKE_FROM_FRONT
        for i, offset in enumerate(self.keys):
            # Right hand seen from the player (looking along -y): higher keys at -x.
            self._add_key(spec, f"key{i}", x - offset * self.keyboard.pitch, front, tips[:, 2].min() - KEY_CLEARANCE)
        spec.option.timestep = timestep
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        self.model = m = _compile(spec)
        self.data = mujoco.MjData(m)
        set_finger_inertia(m, size=size)
        mujoco.mj_setConst(m, self.data)

        self.muscles = [m.actuator(i).name for i in range(m.nu)]
        if any(m.actuator_dyntype[i] != mujoco.mjtDyn.mjDYN_MUSCLE for i in range(m.nu)):
            raise RuntimeError("a hand actuator is not a muscle")
        self._bind_keys()
        self.hand_dofs = np.setdiff1d(np.arange(m.nv), self.key_dofs)
        self.finger_of_geom = {
            g: finger for finger, bodies in FINGER_BODIES.items() for b in bodies
            for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id}
        self.coupling = self._coupling()
        self.reset()

    def _coupling(self):
        """Excitation reaching each muscle from each command (rows: muscles)."""
        matrix = np.eye(len(self.muscles))
        for group in STRENGTH_GROUPS:
            index = {f: self.muscles.index(f"{group}{f}_r") for f in (2, 3, 4, 5)}
            for f in (2, 3, 4):
                matrix[index[f], index[f + 1]] = matrix[index[f + 1], index[f]] = self.p["enslaving"]
        return matrix

    # -- state ---------------------------------------------------------------

    def reset(self, seed=0, noise=0.0, posture=None, activation=0.0):
        """Start with the key up. noise: SD in rad of a seeded change of each joint."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        angles = dict(POSTURE, **(posture or {}))
        rng = np.random.default_rng(seed)
        for name, value in angles.items():
            low, high = m.joint(name).range
            d.joint(name).qpos[0] = np.clip(value + noise * rng.standard_normal(), low, high)
        d.act[:] = activation
        self._reset_keys()
        mujoco.mj_forward(m, d)
        self.work = dict.fromkeys(
            ("muscle_positive", "muscle_negative", "damping", "constraint", "hammer"), 0.0)
        self.activation_integral = 0.0
        self.peaks = dict.fromkeys(("tip_force", "penetration", "limit_overshoot"), 0.0)
        self._energy0 = d.energy.sum()
        return self.state()

    def state(self):
        d = self.data
        return {
            "time": d.time, "qpos": d.qpos[self.hand_dofs].copy(), "qvel": d.qvel[self.hand_dofs].copy(),
            "act": d.act.copy(), "key_depth": self.key_depth(), "key_velocity": self.key_velocity(),
            "key_ready": self.coupled.copy(),
        }

    def snapshot(self):
        kind = mujoco.mjtState.mjSTATE_INTEGRATION
        buffer = np.empty(mujoco.mj_stateSize(self.model, kind))
        mujoco.mj_getState(self.model, self.data, buffer, kind)
        return (buffer, self.coupled.copy(), self.down.copy(), list(self.events), dict(self.work),
                self.activation_integral, dict(self.peaks), self._energy0)

    def restore(self, saved):
        buffer, coupled, down, events, work, activation, peaks, energy0 = saved
        self.coupled, self.down, self.events = coupled.copy(), down.copy(), list(events)
        self.work, self.activation_integral, self.peaks = dict(work), activation, dict(peaks)
        self._energy0 = energy0
        self._set_key_inertia()
        mujoco.mj_setState(self.model, self.data, buffer, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    # -- dynamics ------------------------------------------------------------

    def step(self, excitation):
        """Advance one time step with 39 excitations in [0, 1]; return new events."""
        m, d, dt = self.model, self.data, self.timestep
        excitation = np.asarray(excitation, float)
        if excitation.shape != (m.nu,) or not np.isfinite(excitation).all():
            raise ValueError(f"expected {m.nu} finite excitations")
        d.ctrl[:] = np.clip(self.coupling @ np.clip(excitation, 0, 1), 0, 1)

        depth, velocity = self.key_depth(), self.key_velocity()
        self.activation_integral += d.act.sum() * dt
        before = d.qvel.copy()
        mujoco.mj_step(m, d)
        mean = (before + d.qvel) / 2
        # mj_step leaves the forces of the start of the step in the data.
        # A pulling force is negative and shortening is a negative velocity.
        power = d.actuator_force * d.actuator_velocity
        self.work["muscle_positive"] += power[power > 0].sum() * dt
        self.work["muscle_negative"] += power[power < 0].sum() * dt
        self.work["damping"] += d.qfrc_damper @ mean * dt
        self.work["constraint"] += d.qfrc_constraint @ mean * dt
        self._record_contacts()
        new = self._key_events(depth, velocity)
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()) or d.warning.number.any():
            raise FloatingPointError("the simulation became unstable")
        return new

    def refresh(self):
        """Bring tip positions, contacts, forces and energies up to the present time."""
        mujoco.mj_forward(self.model, self.data)

    def _record_contacts(self):
        m, d, force = self.model, self.data, np.zeros(6)
        for i in range(d.ncon):
            mujoco.mj_contactForce(m, d, i, force)
            self.peaks["tip_force"] = max(self.peaks["tip_force"], force[0])
            self.peaks["penetration"] = max(self.peaks["penetration"], -d.contact[i].dist)
        limited = np.concatenate([m.jnt_range[:, 0] - d.qpos, d.qpos - m.jnt_range[:, 1]])
        self.peaks["limit_overshoot"] = max(self.peaks["limit_overshoot"], limited.max())

    def contacts(self):
        """[(finger, key, normal force in N, depth of penetration in m)] now."""
        self.refresh()
        found, force = [], np.zeros(6)
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            geoms = list(contact.geom)
            key = next(self.key_geoms.index(g) for g in geoms if g in self.key_geoms)
            finger = next(self.finger_of_geom[g] for g in geoms if g in self.finger_of_geom)
            mujoco.mj_contactForce(self.model, self.data, i, force)
            found.append((finger, key, float(force[0]), float(-contact.dist)))
        return found

    # -- checks and records --------------------------------------------------

    def diagnostics(self):
        self.refresh()
        change = float(self.data.energy.sum() - self._energy0)
        return {
            **{f"work_{k}_J": float(v) for k, v in self.work.items()},
            "energy_change_J": change,
            "energy_residual_J": change - float(sum(self.work.values())),
            "activation_integral_s": float(self.activation_integral),
            "peak_tip_force_N": float(self.peaks["tip_force"]),
            "peak_penetration_m": float(self.peaks["penetration"]),
            "peak_limit_overshoot": float(self.peaks["limit_overshoot"]),
        }

    def replay(self, excitations, hold=1, **start):
        """Reset, then apply each row for `hold` steps. Return key depth per row."""
        self.reset(**start)
        depths = []
        for row in np.asarray(excitations, float):
            for _ in range(hold):
                self.step(row)
            depths.append(self.key_depth())
        return np.array(depths)

    def provenance(self):
        """What a stored result needs to be traced back to this model."""
        m, digest = self.model, hashlib.sha256()
        for name in sorted(n for n in dir(m) if not n.startswith("_")):
            value = getattr(m, name)
            if isinstance(value, np.ndarray) and name not in CHANGING_FIELDS:
                digest.update(name.encode() + np.ascontiguousarray(value).tobytes())
        assets = hashlib.sha256()
        for path in sorted((Path(myo_sim.__file__).parent / "models" / "arm" / "assets").glob("*.xml")):
            assets.update(path.name.encode() + path.read_bytes())
        o = m.opt
        return {
            "mujoco": mujoco.__version__, "myo_sim_arm_xml_sha256": assets.hexdigest(),
            "compiled_model_sha256": digest.hexdigest(), "parameters": self.p,
            "keys": list(self.keys), "aim": list(self.aim), "size": self.size, "timestep_s": self.timestep,
            "integrator": mujoco.mjtIntegrator(o.integrator).name, "solver": mujoco.mjtSolver(o.solver).name,
            "iterations": int(o.iterations), "tolerance": float(o.tolerance),
        }
