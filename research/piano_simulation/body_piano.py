"""The seated whole body plays keys with both hands (#227). SI units, floor at z = 0."""
from dataclasses import dataclass
import re

import mujoco
import numpy as np

from body import Holder, SeatedBody, whole
from control import Stroke, smooth
from keyboard import KeyboardGeometry
from keys import KeyMechanics, resolve
from model import _joint_settings

HAND_JOINTS = ("mcp", "pm", "md", "cmc", "mp_", "ip_")
WRIST_JOINTS = ("pro_sup", "flexion", "deviation")
ARM_JOINTS = ("elbow_flexion", "elv_angle", "shoulder_elv", "shoulder_rot")


def plain(name):
    """Joint name without its side."""
    return name.removesuffix("_r").removesuffix("_l")


@dataclass(frozen=True)
class Place:
    """A key and the finger that plays it."""
    side: str            # "r" or "l"
    finger: int          # 2 to 5
    note: int            # MIDI number of the key


class BodyPiano(SeatedBody, KeyMechanics):
    """Whole body, bench and part of a keyboard. One call of step() advances one time step.

    The body sits at the middle of the keyboard. For each hand there are all keys from its lowest to
    its highest place and NEAR semitones beyond, so a finger can hit a wrong key. `keys` lists the
    MIDI notes; events and key_depth() count along that list.
    """

    NEAR = 4
    CLEAR = 0.025                                # m, idle fingertips above the playing ones
    INTO_WHITE, INTO_BLACK = 0.030, 0.020        # m from a key's front edge to where a tip goes down

    def __init__(self, places=(Place("r", 3, 79), Place("l", 3, 50)), overrides=None, *,
                 key_height=0.73, key_front=-0.374, keyboard=None, **body):
        """key_height: floor to the resting top of the white keys (73 cm, set by the project owner).
        key_front: y of their edges nearest the player.
        """
        if any(p.side not in ("r", "l") or p.finger not in (2, 3, 4, 5) for p in places):
            raise ValueError("a place needs side r or l and a finger from 2 to 5")
        self.keyboard = keyboard or KeyboardGeometry()
        self.places, self.p, keys = tuple(places), resolve(overrides), set()
        for side in {p.side for p in places}:
            notes = [p.note for p in places if p.side == side]
            if not self.keyboard.lowest <= min(notes) <= max(notes) <= self.keyboard.highest:
                raise ValueError("a place is not on the keyboard")
            keys |= set(range(max(self.keyboard.lowest, min(notes) - self.NEAR),
                              min(self.keyboard.highest, max(notes) + self.NEAR) + 1))
        self.keys = tuple(sorted(keys))
        self.key_height, self.key_front = key_height, key_front
        super().__init__(**body)
        self.timestep = self.model.opt.timestep
        self._bind_keys()
        self.work = {"hammer": 0.0}
        self._reset_keys()

    def _extend(self, spec):
        for i, note in enumerate(self.keys):
            self._add_key(spec, f"key{i}", self.key_x(note), self.key_front, self.key_height, note)
        # The measured finger and wrist values of the single hand, on both sides.
        for joint in spec.joints:
            name = plain(joint.name)
            if name.startswith(HAND_JOINTS) or name in WRIST_JOINTS:
                damping, stiffness = _joint_settings(name + "_r", self.p)
                joint.damping, joint.stiffness = [damping, 0, 0], [stiffness, 0, 0]
                joint.solref_limit = [0.005, 1.0]
        for geom in spec.geoms:
            if geom.contype and re.match(r"5?(dist|midph)", geom.parent.name):
                geom.friction = [self.p["tip_friction"], 0.005, 0.0001]
                geom.solref = [self.p["tip_contact_time"], 1.0]

    def key_x(self, note):
        """x of the middle of a key: higher notes lie to the player's right, towards -x."""
        return self.keyboard.width / 2 - self.keyboard.middle(note)

    def spot(self, i):
        """Where the finger of place i touches its resting key."""
        note, black = self.places[i].note, self.keyboard.is_black(self.places[i].note)
        into = self.keyboard.front(note) + (self.INTO_BLACK if black else self.INTO_WHITE)
        return np.array([self.key_x(note), self.key_front - into, self.key_height + self.keyboard.height(note, into)])

    def start(self, q, activation):
        """Rest in posture q with the keys up."""
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.act[:] = q, activation
        self.work = {"hammer": 0.0}
        self._reset_keys()
        mujoco.mj_forward(self.model, d)

    def ready(self, reach=0.46, height=None, **posture):
        """Sit with the tips over the keys and settle. Returns joint positions and activations.

        Both hands are as far from the middle as the first place, which suits a middle finger there.
        Thumbs and fingers that play nothing are held CLEAR above the others, or they would press keys too.
        """
        above = Performer.LIFT if height is None else height
        posture.setdefault("spread", abs(self.spot(0)[0]))
        q, miss = self.sit(key=self.key_height + above, reach=reach, **posture)
        if miss > 0.005:
            raise ValueError(f"the posture misses its contacts by {1000 * miss:.0f} mm")
        q = self._raise_idle(q, self.key_height + above)
        self.start(q, self.balance(q)["activation"])
        return Holder(self, q).settle()

    def gains(self):
        """How hard each free coordinate is pulled to its plan (1/s², 1/s): hands most, trunk and legs least."""
        names = [plain(n) for n in self.names]
        stiff = np.array([2500.0 if n.startswith(HAND_JOINTS) or n in WRIST_JOINTS
                          else 900.0 if n in ARM_JOINTS else 100.0 for n in names])
        return stiff, np.where(stiff == 100, 20.0, 1.6 * np.sqrt(stiff))

    def _raise_idle(self, q, height):
        """Stretch idle fingers and thumbs until their tips are CLEAR above `height`, if they can."""
        d, q = self.data, q.copy()
        for side in {p.side for p in self.places}:
            for finger in {1, 2, 3, 4, 5} - {p.finger for p in self.places if p.side == side}:
                thumb = "cmc_abduction" if side == "r" else "cmc_abduction_l"
                joint = self.model.joint(thumb if finger == 1 else f"mcp{finger}_flexion_{side}")
                low, high = joint.range[0] + 0.05, q[joint.qposadr[0]]
                for _ in range(20):
                    q[joint.qposadr[0]] = (low + high) / 2
                    d.qpos[:] = q
                    mujoco.mj_kinematics(self.model, d)
                    if self.tip_of(side, finger)[2] > height + self.CLEAR:
                        low = (low + high) / 2
                    else:
                        high = (low + high) / 2
        return q

    def step(self, excitation):
        """Advance one time step with 416 excitations; return new events."""
        depth, velocity = self.key_depth(), self.key_velocity()
        self.data.ctrl[:] = np.clip(excitation, 0, 1)
        mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or self.data.warning.number.any():
            raise FloatingPointError("the simulation became unstable")
        return self._key_events(depth, velocity)

    def tip(self, i, data=None):
        """Lowest point of the finger of place i."""
        return self.tip_of(self.places[i].side, self.places[i].finger, data)

    def tip_of(self, side, finger, data=None):
        name = {1: "distal_thumb_coll_2", 5: "5distph_coll_2"}.get(finger, f"distph{finger}_coll_2")
        return self.lowest(f"{name}_{side}", data)

    def tip_slopes(self, i, data):
        """d(tip of place i)/d(all joint speeds), 3 rows."""
        place, J = self.places[i], np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, J, None, self.tip(i, data),
                      self.model.body(f"distph{place.finger}_{place.side}").id)
        return J


# How far each joint gives way when a fingertip has to move. Everything else stays.
FROM_THE_FINGER = {"mcp": 1.0, "pm": 1.0, "flexion": 0.2, "elbow_flexion": 0.1,
                   "elv_angle": 0.05, "shoulder_elv": 0.05, "shoulder_rot": 0.05}
# For wide movements the arm does the work and the hand keeps its slope.
FROM_THE_ARM = {"flexion": 0.3, "deviation": 0.3, "pro_sup": 0.5,
                "elbow_flexion": 1.0, "elv_angle": 1.0, "shoulder_elv": 1.0, "shoulder_rot": 1.0}
TRUNK = ("flex_extension", "lat_bending", "axial_rotation")


class OutOfReach(ArithmeticError):
    """No posture puts a fingertip where the plan wants it. `share`: how much of the plan went well."""

    def __init__(self, share):
        super().__init__(f"a fingertip cannot follow its plan after {100 * share:.0f}% of it")
        self.share = share


class Performer(Holder):
    """Plays strokes with muscle excitations, starting from a posture with the tips over the keys.

    `ready` comes from BodyPiano.ready(). The finger of the first place on each side starts over
    its key; a finger with several places travels between them.
    """

    LIFT = 0.008         # tip above the resting key between strokes
    PRESS = 2.0          # N, planned push on the key bed
    OFF = 0.012          # m, how far from the middle of the touching area a finger may start
    APPROACH = 0.15      # s, time to get there
    ARCH = 0.03          # extra height halfway through a move between keys, m per 0.3 m, at most

    def __init__(self, body, ready, strokes, seconds, interval=0.002, trunk=None, arm=None):
        """strokes: {place index: [Stroke]}; only onset, speed, hold and up are used.

        trunk: rows of (flexion, side bend, turn) to add to the posture, one per time in
        `timetable(seconds, interval)`. arm: changes to FROM_THE_ARM.
        """
        q, self.activation = ready
        super().__init__(body, q, interval=interval)
        self.kp, self.kd = body.gains()
        self.trunk = trunk
        # Places that share a finger, in the order of `places`.
        self.fingers = {}
        for i, place in enumerate(body.places):
            self.fingers.setdefault((place.side, place.finger), []).append(i)
        self.first = [group[0] for group in self.fingers.values()]
        self.stroke, self.travel = (np.array([self._give(n, movers, self.fingers) for n in body.names])
                                    for movers in (FROM_THE_FINGER, {**FROM_THE_ARM, **(arm or {})}))
        self.times = self.timetable(seconds, interval)
        if set(strokes) - set(range(len(body.places))):
            raise ValueError("strokes for a place that does not exist")
        plans = [self.plan({i: strokes.get(i, []) for i in group}, self.times) for group in self.fingers.values()]
        self.shift, self.above, self.height = (np.stack(part, 1) for part in zip(*plans))
        self.path = self._path()
        m = body.model
        speed = np.zeros((len(self.path), m.nv))
        for i in range(1, len(self.path) - 1):
            mujoco.mj_differentiatePos(m, speed[i], 2 * interval, self.path[i - 1], self.path[i + 1])
        self.speed = speed[:, body.free]
        self.acceleration = np.gradient(self.speed, interval, axis=0)
        # The key bed stops the finger, not the muscles.
        bed = self.height <= self.height.min(0) + 1e-9
        for row in np.flatnonzero((bed[1:] & ~bed[:-1] & (self.height.min(0) < 0)).any(1)):
            self.acceleration[max(0, row - 1):row + 4] = 0

    @staticmethod
    def timetable(seconds, interval=0.002):
        return np.arange(whole(seconds, interval, "seconds") + 2) * interval

    @staticmethod
    def _give(joint, movers, fingers):
        name, side = plain(joint), joint[-1]
        if name.startswith(HAND_JOINTS + WRIST_JOINTS + ARM_JOINTS) and side not in "rl":
            side = "r"                               # a few right-hand joints have no suffix
        if name.startswith(("mcp", "pm")):
            finger = int(name.removeprefix("mcp").removeprefix("pm")[0])
            if (side, finger) not in fingers or "abduction" in name:
                return 0.0
            name = "mcp" if name.startswith("mcp") else "pm"
        elif name in WRIST_JOINTS + ARM_JOINTS and side not in [s for s, _ in fingers]:
            return 0.0
        return movers.get(name, 0.0)

    def plan(self, strokes, times):
        """One tip over time: shift from its first key (x, y, z), height while travelling, and
        height with the strokes.

        Heights are above the resting top of the key, so negative while the key is down.
        """
        p, home = self.body.p, self.body.spot(min(strokes))
        shift, above = np.zeros((len(times), 3)), np.full(len(times), self.LIFT)
        dip = np.zeros(len(times))
        bed = p["key_travel"] + 0.0005
        here, left, rested = np.zeros(3), 0.0, 0.0   # where the tip is, since when it may leave, when it is up
        for s, place in sorted(((s, i) for i, group in strokes.items() for s in group), key=lambda r: r[0].onset):
            if not (np.isfinite([s.onset, s.speed, s.hold, s.up]).all() and s.speed > 0 and s.up > 0 and s.hold >= 0):
                raise ValueError("a stroke needs a positive speed and up, and a hold of at least 0")
            way = self.LIFT + p["letoff_depth"]
            half = 1.875 * way / s.speed             # let-off is passed at the peak speed
            begin, there = s.onset - half, self.body.spot(place) - home
            if begin < rested - 1e-9:
                raise ValueError(f"the stroke at {s.onset} s would begin before the finger is up again")
            if (there != here).any():
                share = (times - left) / (begin - left)
                shift = np.where((times > left)[:, None], here + (there - here) * smooth(share)[:, None], shift)
                rise = min(self.ARCH, self.ARCH * abs(there[0] - here[0]) / 0.3)
                above = above + rise * 64 * (np.clip(share, 0, 1) * (1 - np.clip(share, 0, 1))) ** 3
            down = np.maximum(-bed - self.LIFT, -2 * way * smooth((times - begin) / (2 * half)))
            up = -(bed + self.LIFT) * (1 - smooth((times - s.onset - s.hold) / s.up))
            dip = np.where(times > s.onset + s.hold, up, np.where(times > begin, down, dip))
            here, left, rested = there, s.onset + s.hold + s.up / 2, s.onset + s.hold + s.up
        return shift, above, above + dip

    def _path(self):
        """Joint positions that put every tip where it is planned.

        First the arm carries the hand, keeping its slope; then the finger makes the stroke.
        """
        b, m, q = self.body, self.body.model, self.q.copy()
        bends = [m.joint(name).qposadr[0] for name in TRUNK]
        rest, path = q[bends].copy(), []
        self._look(q)
        spots = np.array([b.spot(i) for i in self.first])
        away = np.array([b.tip(i, self.scratch) for i in self.first]) - spots
        for i, (aside, along, _) in zip(self.first, away):
            if abs(aside) > b.keyboard.black_width / 2 or abs(along) > self.OFF:
                raise ValueError(f"at the start, the finger of place {i} is not over its key")
        # The settled posture is some millimetres off; the hand goes to the right spot first.
        away[:, 2] -= self.LIFT
        fade = 1 - smooth(self.times / self.APPROACH)
        travels = self.trunk is not None or np.ptp(self.shift) > 0
        hands = [m.body(f"lunate_{b.places[i].side}").id for i in self.first]
        slope = [self.scratch.xmat[h].reshape(3, 3).T[:, 2] for h in hands]     # the vertical, seen by the hand
        if not travels:
            hands = slope = ()
        for row in range(len(self.times)):
            under = spots + self.shift[row] + fade[row] * away
            goal = under + np.outer(self.above[row], [0, 0, 1])
            if self.trunk is not None:
                q[bends] = rest + self.trunk[row]
                b.expand(q)
            if travels or fade[row] > 0:
                q = self._reach(q, goal, self.travel, hands, slope)
            goal = under + np.outer(self.height[row], [0, 0, 1])
            path.append(None if q is None else self._reach(q, goal, self.stroke))
            if path[-1] is None:
                raise OutOfReach(row / len(self.times))
        return np.array(path)

    def _look(self, q):
        self.scratch.qpos[:] = q
        mujoco.mj_kinematics(self.body.model, self.scratch)
        mujoco.mj_comPos(self.body.model, self.scratch)

    def _reach(self, q, goal, give, hands=(), slope=(), tolerance=1e-5):
        """The nearest posture to q with the tips at `goal` and, if given, the hands level; or None."""
        b, m, d, q = self.body, self.body.model, self.scratch, q.copy()
        turn, arm = np.zeros((3, m.nv)), 0.1         # 0.1 m times rad: how much a tilt counts
        for _ in range(40):
            self._look(q)
            G = b.tangent(q)
            miss = [goal[k] - b.tip(i, d) for k, i in enumerate(self.first)]
            J = [b.tip_slopes(i, d) @ G for i in self.first]
            for hand, vertical in zip(hands, slope):
                mujoco.mj_jacBody(m, d, None, turn, hand)
                J.append(arm * (turn @ G)[:2])
                miss.append(arm * np.cross(d.xmat[hand].reshape(3, 3) @ vertical, [0, 0, 1.0])[:2])
            J, miss = np.vstack(J), np.concatenate(miss)
            if np.abs(miss).max() < tolerance:
                return q
            change = give * (J.T @ np.linalg.solve(J * give @ J.T + 1e-9 * np.eye(len(J)), miss))
            full = np.zeros(m.nv)
            full[b.free] = np.clip(change, -0.1, 0.1)
            mujoco.mj_integratePos(m, q, full, 1.0)
            b.expand(q)
        return None

    def push(self, i):
        """Torques from the keys that are expected at row i of the plan."""
        b, total = self.body, np.zeros(self.body.model.nv)
        for k, height in zip(self.first, self.height[i]):
            if height < 0:
                force = b.balance_force(b.places[k].note) + b.p["key_friction"]
                if height < -b.p["key_travel"] + 1e-4:
                    force = self.PRESS
                total += force * b.tip_slopes(k, self.scratch)[2]
        return total

    def play(self):
        """Run the plan from rest. Returns a row per interval: time, key depths, sum of squared activations."""
        b, rows = self.body, []
        b.start(self.q, self.activation)
        self.excitations = []
        for i in range(1, len(self.times) - 1):
            self._look(b.data.qpos)
            u = self.excitation(self.path[i], self.speed[i], self.acceleration[i], self.push(i))[0]
            self.excitations.append(u)
            for _ in range(self.steps):
                b.step(u)
            rows.append((b.data.time, *b.key_depth(), (b.data.act ** 2).sum()))
        return np.array(rows)
