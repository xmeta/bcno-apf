"""The damper pedal of a grand piano for a MuJoCo model (#227). SI units."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco

ENTRIES = json.loads((Path(__file__).resolve().parent / "pedal.json").read_text(encoding="utf-8"))
DEFAULTS = {name: entry["value"] for name, entry in ENTRIES.items() if name != "comment"}


NOSE = 0.008     # m, radius of the rounded front end, which the sole of the shoe meets
REACH = 0.045    # m, half the width of that end


@dataclass(frozen=True)
class Press:
    """Dampers off the strings from `down` to `up` (s); the foot takes `move` s for the whole way."""
    down: float
    up: float
    move: float = 0.15


class DamperPedal:
    """One lever with a spring, a stop at each end and two events: "dampers up", "dampers down"."""

    NAME = "pedal"

    def __init__(self, **overrides):
        if unknown := set(overrides) - set(DEFAULTS):
            raise ValueError(f"unknown pedal parameter: {', '.join(sorted(unknown))}")
        self.p = p = {**DEFAULTS, **overrides}
        if not all(math.isfinite(v) and v >= 0 for v in p.values()):
            raise ValueError("pedal parameters must be finite and not negative")
        if not 0 < p["lift_depth"] < p["travel"] < min(p["height"], p["lever"] - p["load_inset"]):
            raise ValueError("expected 0 < lift_depth < travel < height, and a lever longer than that")
        if not p["friction"] < p["force_at_rest"] < p["force_at_bottom"]:
            raise ValueError("expected friction < force_at_rest < force_at_bottom, or the pedal stays down")
        if min(p["mass"], p["width"]) <= 0:
            raise ValueError("mass and width must be positive")
        self.arm = p["lever"] - p["load_inset"]
        self.nose_arm = p["lever"] - NOSE               # pivot to the middle of the rounded end
        self.events = []

    def add(self, spec, front):
        """front: y of the white keys' front edge. The player faces -y, so right is -x."""
        p, limit = self.p, math.asin(self.p["travel"] / self.arm)
        self.front = front - p["setback"]
        stiffness = (p["force_at_bottom"] - p["force_at_rest"]) * self.arm / limit
        body = spec.worldbody.add_body(name=self.NAME, pos=[-p["aside"], front - p["setback"] - p["lever"], p["height"]])
        joint = body.add_joint(name=self.NAME, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[-1, 0, 0])
        unit = math.degrees(1) if spec.compiler.degree else 1.0     # of the angles in `spec`
        joint.range = [0, limit * unit]
        joint.limited = True
        joint.solref_limit = [0.005, 1.0]
        joint.stiffness = [stiffness, 0, 0]
        joint.springref = -p["force_at_rest"] * self.arm / stiffness * unit
        joint.damping = [p["damping"] * self.arm ** 2, 0, 0]
        joint.frictionloss = p["friction"] * self.arm
        joint.solimp_friction = [0.999, 0.9999, 0.001, 0.5, 2]     # with MuJoCo's default the pedal creeps
        joint.armature = p["mass"] * self.arm ** 2      # all inertia; the spring includes the weight
        body.explicitinertial = True
        body.mass, body.ipos, body.inertia = 1e-6, [0, 0, 0], [1e-9] * 3
        # The model's foot is two rods with a gap as wide as a pedal, where a shoe has a sole. So the end
        # that the foot meets is wider than the pedal that is drawn.
        look = dict(contype=0, mass=0, friction=[0.6, 0.005, 0.0001])
        half = p["lever"] / 4
        body.add_geom(name=self.NAME, type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[NOSE, REACH, 0], conaffinity=1,
                      pos=[0, p["lever"] - NOSE, -NOSE], quat=[math.sqrt(0.5), 0, math.sqrt(0.5), 0],
                      rgba=[0, 0, 0, 0], **look)
        body.add_geom(name=self.NAME + "_drawn", type=mujoco.mjtGeom.mjGEOM_BOX, conaffinity=0,
                      size=[p["width"] / 2, half, NOSE / 2], pos=[0, p["lever"] - half, -NOSE / 2],
                      rgba=[0.8, 0.65, 0.25, 1], **look)

    def bind(self, model):
        joint = model.joint(self.NAME)
        self.at, self.dof = joint.qposadr[0], joint.dofadr[0]

    def depth(self, data):
        return self.arm * math.sin(data.qpos[self.at])

    def set_depth(self, q, depth, beyond_rest=False):
        """Turn the lever within its stops; `beyond_rest` ignores the upper one, for planning only."""
        lowest = -self.p["travel"] if beyond_rest else 0.0
        q[self.at] = math.asin(min(max(depth, lowest), self.p["travel"]) / self.arm)

    def note(self, before, data, timestep):
        """Record an event if the dampers left or met the strings in the step from depth `before`."""
        level, now = self.p["lift_depth"], self.depth(data)
        if (before < level) != (now < level):
            time = data.time - timestep * (now - level) / (now - before)
            self.events.append(("dampers up" if now >= level else "dampers down", float(time)))

    def force(self, depth, speed, gain):
        """N against the foot at a depth, a speed and an acceleration, all positive downwards; arrays allowed."""
        p = self.p
        spring = p["force_at_rest"] + (p["force_at_bottom"] - p["force_at_rest"]) * depth / p["travel"]
        # Friction turns round smoothly here, since a plan has no use for jumps.
        return spring + p["friction"] * (speed / (abs(speed) + 0.01)) + p["damping"] * speed + p["mass"] * gain
