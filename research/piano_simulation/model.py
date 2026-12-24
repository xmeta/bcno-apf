"""One muscle-driven right hand and one or more piano keys in MuJoCo (issue #227).

The hand is MyoSim's MyoHand (23 joints, 39 muscles, elbow fixed in space).
Only muscle excitations move it: no joint has a motor. SI units throughout.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import warnings

import mujoco
import myo_sim
import numpy as np

HERE = Path(__file__).resolve().parent
PARAMETERS = json.loads((HERE / "parameters.json").read_text(encoding="utf-8"))
DEFAULTS = {name: entry["value"] for name, entry in PARAMETERS.items() if name != "comment"}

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
WHITE_KEY_WIDTH = 0.0225
WHITE_KEY_PITCH = 0.0235
VISIBLE_KEY_LENGTH = 0.15
# Distance from the key front to the finger tips in the start posture.
STRIKE_FROM_FRONT = 0.05
KEY_CLEARANCE = 0.004
# Fields of the compiled model that a running simulation changes.
CHANGING_FIELDS = ("dof_armature", "dof_M0", "dof_invweight0", "body_invweight0")
STRENGTH_GROUPS = ("FDS", "FDP", "EDC")


@dataclass(frozen=True)
class Event:
    kind: str       # "onset" (let-off passed downwards), "rearm" or "release"
    time: float     # s, interpolated inside the step
    key: int
    velocity: float  # m/s at the key front, positive downwards


def resolve(overrides=None):
    """Return all parameters, refusing unknown names and impossible values."""
    values = dict(DEFAULTS)
    for name, value in (overrides or {}).items():
        if name not in values:
            raise ValueError(f"unknown parameter: {name}")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"expected a finite nonnegative number for {name}")
        values[name] = float(value)
    if not 0 < values["rearm_depth"] < values["letoff_depth"] < values["key_travel"]:
        raise ValueError("expected 0 < rearm_depth < letoff_depth < key_travel")
    if not 0 < values["key_mass_after_letoff"] <= values["key_mass"]:
        raise ValueError("expected 0 < key_mass_after_letoff <= key_mass")
    if values["balance_rise"] <= 0 or values["key_length"] <= values["key_travel"]:
        raise ValueError("expected balance_rise > 0 and key_length > key_travel")
    return values


ROBOPIANIST_KEY = {
    # RoboPianist's white key at commit 0d9736c, expressed at the key front:
    # inertia (0.04 * 0.15**2 / 3 + 0.001) / 0.15**2, spring 2 N m/rad at a
    # 1 degree offset minus gravity, no hammer, no Coulomb friction.
    "key_length": 0.15, "key_mass": 0.0578, "key_mass_after_letoff": 0.0578,
    "balance_force": 0.036, "balance_rise": 0.888, "key_friction": 0.0, "key_damping": 2.22,
}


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


def _hand_spec(p):
    spec = _myohand().copy()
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
        joint.damping = [damping, 0, 0]
        joint.stiffness = [stiffness, 0, 0]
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


class PianoHand:
    """Deterministic simulator. One call of step() advances one time step."""

    def __init__(self, overrides=None, *, timestep=0.001, keys=(0,), aim=(2, 3)):
        """keys: white-key offsets (0 = the played key); aim: fingers whose mean
        sideways position is centred on key 0."""
        if not 1e-5 <= timestep <= 0.002:
            raise ValueError("timestep outside 0.00001-0.002 s")
        if 0 not in keys or len(set(keys)) != len(keys):
            raise ValueError("keys must be distinct and contain 0")
        self.p = p = resolve(overrides)
        self.keys, self.aim, self.timestep = tuple(keys), tuple(aim), timestep

        probe = _compile(_hand_spec(p))
        data = mujoco.MjData(probe)
        for name, value in POSTURE.items():
            data.joint(name).qpos[0] = value
        mujoco.mj_forward(probe, data)
        tips = np.array([lowest_tip(probe, data, f) for f in self.aim])

        spec = _hand_spec(p)
        self._add_keys(spec, tips[:, 0].mean(), tips[:, 1].mean(), tips[:, 2].min())
        spec.option.timestep = timestep
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        self.model = m = _compile(spec)
        self.data = mujoco.MjData(m)

        self.muscles = [m.actuator(i).name for i in range(m.nu)]
        if any(m.actuator_dyntype[i] != mujoco.mjtDyn.mjDYN_MUSCLE for i in range(m.nu)):
            raise RuntimeError("a hand actuator is not a muscle")
        self.key_dofs = np.array([m.joint(f"key{i}").dofadr[0] for i in range(len(self.keys))])
        self.hand_dofs = np.setdiff1d(np.arange(m.nv), self.key_dofs)
        self.key_geoms = [m.geom(f"key{i}").id for i in range(len(self.keys))]
        self.finger_of_geom = {
            g: finger for finger, bodies in FINGER_BODIES.items() for b in bodies
            for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id}
        self.coupling = self._coupling()
        self._armature = p["key_length"] ** 2 * np.array([p["key_mass_after_letoff"], p["key_mass"]])
        self._key_body_inertia = m.dof_M0[self.key_dofs] - m.dof_armature[self.key_dofs]
        self._invweight = (m.dof_invweight0[self.key_dofs].copy(),
                           m.body_invweight0[m.dof_bodyid[self.key_dofs]].copy())
        self.reset()

    def _add_keys(self, spec, x, y, z):
        p = self.p
        top, front = z - KEY_CLEARANCE, y + STRIKE_FROM_FRONT
        limit = math.asin(p["key_travel"] / p["key_length"])
        torque = p["balance_force"] * p["key_length"]
        stiffness = p["balance_rise"] * p["key_length"] / limit
        for i, offset in enumerate(self.keys):
            # Right hand seen from the player (looking along -y): higher keys at -x.
            body = spec.worldbody.add_body(
                name=f"key{i}", pos=[x - offset * WHITE_KEY_PITCH, front - p["key_length"], top])
            joint = body.add_joint(name=f"key{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0])
            joint.range = [0, math.degrees(limit)] if spec.compiler.degree else [0, limit]
            joint.limited = True
            joint.solref_limit = [0.003, 1.0]
            joint.damping = [p["key_damping"] * p["key_length"] ** 2, 0, 0]
            joint.frictionloss = p["key_friction"] * p["key_length"]
            joint.stiffness = [stiffness, 0, 0]
            joint.springref = -torque / stiffness
            joint.armature = p["key_mass"] * p["key_length"] ** 2
            # All key inertia is in the armature; the body itself is almost massless
            # and balanced on the pivot, so gravity acts through balance_force only.
            body.explicitinertial = True
            body.mass, body.ipos, body.inertia = 1e-6, [0, 0, 0], [1e-9] * 3
            half = min(VISIBLE_KEY_LENGTH, p["key_length"]) / 2
            body.add_geom(
                name=f"key{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[WHITE_KEY_WIDTH / 2, half, 0.01],
                pos=[0, p["key_length"] - half, -0.01], contype=0, conaffinity=1, mass=0,
                friction=[p["tip_friction"], 0.005, 0.0001], solref=[p["tip_contact_time"], 1.0])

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
        self.coupled = np.ones(len(self.keys), bool)   # hammer still moves with the key
        self.down = np.zeros(len(self.keys), bool)     # sounding: let-off passed, not yet back up
        self._set_key_inertia()
        mujoco.mj_forward(m, d)
        self.events = []
        self.work = dict.fromkeys(
            ("muscle_positive", "muscle_negative", "damping", "constraint", "hammer"), 0.0)
        self.activation_integral = 0.0
        self.peaks = dict.fromkeys(("tip_force", "penetration", "limit_overshoot"), 0.0)
        self._energy0 = d.energy.sum()
        return self.state()

    def _set_key_inertia(self):
        m, dofs = self.model, self.key_dofs
        inertia = self._armature[self.coupled.astype(int)]
        m.dof_armature[dofs] = inertia
        # A lone hinge is a "simple" joint: MuJoCo then reads its inertia from
        # dof_M0 and ignores later changes of dof_armature.
        m.dof_M0[dofs] = inertia + self._key_body_inertia
        # Inverse inertias that scale the softness of the key's constraints.
        ratio = self._armature[1] / inertia
        m.dof_invweight0[dofs] = self._invweight[0] * ratio
        m.body_invweight0[m.dof_bodyid[dofs]] = self._invweight[1] * ratio[:, None]

    def state(self):
        d = self.data
        return {
            "time": d.time, "qpos": d.qpos[self.hand_dofs].copy(), "qvel": d.qvel[self.hand_dofs].copy(),
            "act": d.act.copy(), "key_depth": self.key_depth(), "key_velocity": self.key_velocity(),
            "key_ready": self.coupled.copy(),
        }

    def key_depth(self):
        return self.p["key_length"] * np.sin(self.data.qpos[self.key_dofs])

    def key_velocity(self):
        return self.p["key_length"] * np.cos(self.data.qpos[self.key_dofs]) * self.data.qvel[self.key_dofs]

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

    def _key_events(self, depth, velocity):
        p, d, new = self.p, self.data, []
        depth_after, velocity_after = self.key_depth(), self.key_velocity()
        start = d.time - self.timestep
        for i in range(len(self.keys)):
            def crossing(level):
                share = (level - depth[i]) / (depth_after[i] - depth[i])
                return float(start + share * self.timestep), float(velocity[i] + share * (velocity_after[i] - velocity[i]))
            if self.coupled[i] and depth[i] < p["letoff_depth"] <= depth_after[i]:
                time, speed = crossing(p["letoff_depth"])
                new.append(Event("onset", time, i, speed))
                # The hammer flies on with its share of the kinetic energy.
                self._change_inertia(i, False)
                self.down[i] = True
            elif not self.coupled[i] and depth[i] > p["rearm_depth"] >= depth_after[i]:
                time, speed = crossing(p["rearm_depth"])
                new.append(Event("rearm", time, i, speed))
                new.append(Event("release", time, i, speed))
                self._change_inertia(i, True)
                self.down[i] = False
        self.events += new
        return new

    def _change_inertia(self, i, coupled):
        """Let go of the hammer or pick it up, at the end of the step of the crossing.

        First-order approximation: the event's time and speed are interpolated to
        the crossing, but inertia and speed change only here, up to one time step
        later and with the speed of the end of the step. Only the key's own speed
        jumps; a finger on the key feels it through the contact of the next step.
        """
        dof, d = self.key_dofs[i], self.data
        old, new = self._armature[int(self.coupled[i])], self._armature[int(coupled)]
        speed = d.qvel[dof]
        # Let-off: same speed. Re-arming: the key picks up a hammer at rest.
        speed_after = speed * old / new if coupled else speed
        self.work["hammer"] += (new * speed_after ** 2 - old * speed ** 2) / 2
        d.qvel[dof] = speed_after
        self.coupled[i] = coupled
        self._set_key_inertia()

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
            "keys": list(self.keys), "aim": list(self.aim), "timestep_s": self.timestep,
            "integrator": mujoco.mjtIntegrator(o.integrator).name, "solver": mujoco.mjtSolver(o.solver).name,
            "iterations": int(o.iterations), "tolerance": float(o.tolerance),
        }


def events_as_dicts(events):
    return [asdict(event) for event in events]
