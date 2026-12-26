"""Piano keys for a MuJoCo model: parameters, mechanics and note events. SI units."""
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from keyboard import Box, KeyboardGeometry

HERE = Path(__file__).resolve().parent
PARAMETERS = json.loads((HERE / "parameters.json").read_text(encoding="utf-8"))
DEFAULTS = {name: entry["value"] for name, entry in PARAMETERS.items() if name != "comment"}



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


class KeyMechanics:
    """Keys for a simulator with `model`, `data`, `p`, `keys`, `timestep` and `work["hammer"]`.

    Force, mass, damping and travel in `p` hold at the front edge of a key, white or black.
    """

    keyboard = KeyboardGeometry()

    def balance_force(self, note=None):
        """N at the key front that carry the resting key, without friction.

        With a MIDI note it follows from the downweight, which changes evenly along the keyboard.
        """
        p, shape = self.p, self.keyboard
        if note is None:
            return p["balance_force"]
        along = (note - shape.lowest) / max(1, shape.highest - shape.lowest)
        down = p["downweight_lowest"] + along * (p["downweight_highest"] - p["downweight_lowest"])
        force = down - p["key_friction"] - p["balance_rise"] * p["letoff_depth"] / p["key_travel"]
        if force <= p["key_friction"]:
            raise ValueError(f"key {note} would stay down: too much friction for its downweight")
        return force

    def _add_key(self, spec, name, x, front, top, note=None):
        """Add a key; x: its middle, front: y of the white keys' front edge, top: their height.

        With a MIDI note the key gets its place's shape. Without, it is a white key as wide at the
        back as at the front, as if no black keys were near.
        """
        p, shape = self.p, self.keyboard
        length = p["key_length"] - (0 if note is None else shape.front(note))
        if note is not None and p["key_length"] < shape.white_length:
            raise ValueError("the pivot must lie behind the visible part of the keys")
        if length <= p["key_travel"]:
            raise ValueError(f"key {note}: the lever must be longer than the key travel")
        limit = math.asin(p["key_travel"] / length)
        torque = self.balance_force(note) * length
        stiffness = p["balance_rise"] * length / limit
        body = spec.worldbody.add_body(
            name=name, pos=[x, front - p["key_length"], top])
        joint = body.add_joint(name=name, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0])
        joint.range = [0, math.degrees(limit)] if spec.compiler.degree else [0, limit]
        joint.limited = True
        joint.solref_limit = [0.003, 1.0]
        joint.damping = [p["key_damping"] * length ** 2, 0, 0]
        joint.frictionloss = p["key_friction"] * length
        joint.stiffness = [stiffness, 0, 0]
        joint.springref = -torque / stiffness
        joint.armature = p["key_mass"] * length ** 2
        # All key inertia is in the armature; the body itself is almost massless
        # and balanced on the pivot, so gravity acts through balance_force only.
        body.explicitinertial = True
        body.mass, body.ipos, body.inertia = 1e-6, [0, 0, 0], [1e-9] * 3
        if note is None:
            visible = min(shape.white_length, length)
            parts = [Box(-shape.white_width / 2, shape.white_width / 2, 0.0, visible, 0.0, 0.0)]
        else:
            middle = shape.middle(note)
            parts = [replace(part, left=part.left - middle, right=part.right - middle) for part in shape.parts(note)]
        for part_number, part in enumerate(parts):
            # Seen from the bench, looking along -y, higher notes lie towards -x.
            slope = math.atan2(part.front_height - part.back_height, part.back - part.front)
            half, thick = (part.back - part.front) / 2, 0.01
            middle = p["key_length"] - (part.front + part.back) / 2
            height = (part.front_height + part.back_height) / 2
            body.add_geom(
                name=name + ("" if part_number == 0 else "tail"), type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[(part.right - part.left) / 2, half / math.cos(slope), thick],
                pos=[-(part.left + part.right) / 2, middle + thick * math.sin(slope), height - thick * math.cos(slope)],
                quat=[math.cos(slope / 2), math.sin(slope / 2), 0, 0], contype=0, conaffinity=1, mass=0,
                friction=[p["tip_friction"], 0.005, 0.0001], solref=[p["tip_contact_time"], 1.0])

    def _bind_keys(self):
        """Look up the compiled keys "key0", "key1", ..."""
        m, p, count = self.model, self.p, len(self.keys)
        joints = [m.joint(f"key{i}") for i in range(count)]
        self.key_dofs = np.array([j.dofadr[0] for j in joints])
        self.key_qpos = np.array([j.qposadr[0] for j in joints])
        self.key_geoms = [m.geom(f"key{i}").id for i in range(count)]
        # Pivot to front edge of each key: the range of the joint ends at the full travel.
        self.key_levers = p["key_travel"] / np.sin([j.range[1] for j in joints])
        # Rows: hammer gone, hammer on the key.
        self._armature = np.outer([p["key_mass_after_letoff"], p["key_mass"]], self.key_levers ** 2)
        self._key_body_inertia = m.dof_M0[self.key_dofs] - m.dof_armature[self.key_dofs]
        self._invweight = (m.dof_invweight0[self.key_dofs].copy(),
                           m.body_invweight0[m.dof_bodyid[self.key_dofs]].copy())

    def _reset_keys(self):
        self.coupled = np.ones(len(self.keys), bool)   # hammer still moves with the key
        self.down = np.zeros(len(self.keys), bool)     # sounding: let-off passed, not yet back up
        self.events = []
        self._set_key_inertia()

    def _set_key_inertia(self):
        m, dofs = self.model, self.key_dofs
        inertia = self._armature[self.coupled.astype(int), np.arange(len(dofs))]
        m.dof_armature[dofs] = inertia
        # A lone hinge is a "simple" joint: MuJoCo then reads its inertia from
        # dof_M0 and ignores later changes of dof_armature.
        m.dof_M0[dofs] = inertia + self._key_body_inertia
        # Inverse inertias that scale the softness of the key's constraints.
        ratio = self._armature[1] / inertia
        m.dof_invweight0[dofs] = self._invweight[0] * ratio
        m.body_invweight0[m.dof_bodyid[dofs]] = self._invweight[1] * ratio[:, None]

    def key_depth(self):
        return self.key_levers * np.sin(self.data.qpos[self.key_qpos])

    def key_velocity(self):
        return self.key_levers * np.cos(self.data.qpos[self.key_qpos]) * self.data.qvel[self.key_dofs]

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
        old, new = self._armature[int(self.coupled[i]), i], self._armature[int(coupled), i]
        speed = d.qvel[dof]
        # Let-off: same speed. Re-arming: the key picks up a hammer at rest.
        speed_after = speed * old / new if coupled else speed
        self.work["hammer"] += (new * speed_after ** 2 - old * speed ** 2) / 2
        d.qvel[dof] = speed_after
        self.coupled[i] = coupled
        self._set_key_inertia()


def events_as_dicts(events):
    return [asdict(event) for event in events]
