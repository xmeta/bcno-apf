"""The seated whole body plays keys with both hands (#227). SI units, floor at z = 0."""
from dataclasses import dataclass
import re

import mujoco
import numpy as np

from body import SINK, Holder, SeatedBody, whole
from control import Stroke, moment_arms, smooth
from keyboard import KeyboardGeometry
from keys import KeyMechanics, resolve
from model import POSTURE, _joint_settings
from pedal import DamperPedal, Press

HAND_JOINTS = ("mcp", "pm", "md", "cmc", "mp_", "ip_")
WRIST_JOINTS = ("pro_sup", "flexion", "deviation")
ARM_JOINTS = ("elbow_flexion", "elv_angle", "shoulder_elv", "shoulder_rot")
RIGHT_LEG = ("hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r", "subtalar_angle_r")
SOLE = ("foot_col1_r", "foot_col3_r")            # the long capsules under the right foot


def plain(name):
    """Joint name without its side."""
    return name.removesuffix("_r").removesuffix("_l")


@dataclass(frozen=True)
class Place:
    """A key and the finger that plays it."""
    side: str            # "r" or "l"
    finger: int          # 1 (thumb) to 5
    note: int            # MIDI number of the key


def finger_shapes(piano):
    """({shape: MIDI note of its key}, {shape: finger of the right hand}) of a BodyPiano's model."""
    m, keys, fingers = piano.model, {}, {}
    for shape in range(m.ngeom):
        body = m.body(m.geom_bodyid[shape]).name
        if body.startswith("key"):
            keys[shape] = piano.keys[int(body[3:].split("_")[0])]
        elif body.endswith("thumb_r"):
            fingers[shape] = 1
        elif found := re.fullmatch(r"(?:(\d)proxph|(?:mid|dist)ph(\d))_r", body):
            fingers[shape] = int(found[1] or found[2])
    return keys, fingers


def right_arm(model):
    """Which speeds of the model belong to the right arm, wrist and hand."""
    # "flexion" starts the wrist's name and "flex_extension" the back's, so no trunk joint is among them.
    names = [model.joint(j).name for j in model.dof_jntid]
    return np.array([not n.endswith("_l") and plain(n).startswith((*HAND_JOINTS, *WRIST_JOINTS, *ARM_JOINTS)) for n in names])


def own_muscles(model):
    """Which muscles have their longest lever at a joint of the right arm or hand in the model's zero posture.

    The posture is always the same, so the muscles are too, whatever is played.
    """
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    arm, strength = right_arm(model), np.abs(moment_arms(model, data))
    return strength[:, arm].max(1) > strength[:, ~arm].max(1)


class FootOffPedal(ArithmeticError):
    """The foot lies so that no point of its sole is over the pedal."""


class BodyPiano(SeatedBody, KeyMechanics):
    """Whole body, bench and part of a keyboard. One call of step() advances one time step.

    The body sits at the middle of the keyboard. For each hand there are all keys from its lowest to
    its highest place and NEAR semitones beyond, so a finger can hit a wrong key. `keys` lists the
    MIDI notes; events and key_depth() count along that list.
    """

    NEAR = 4
    # m, idle fingertips above the playing ones. Further up, no muscles hold the light little finger still.
    CLEAR = 0.008
    INTO_WHITE, INTO_BLACK = 0.030, 0.020        # m from a key's front edge to where a tip goes down
    INTO_WITH_THUMB = {1: 0.020, 2: 0.035, 3: 0.040, 4: 0.037, 5: 0.030}   # white keys, hand whose thumb plays

    BALL = 0.005                                 # m, ball of the foot beyond the end of the pedal

    def __init__(self, places=(Place("r", 3, 79), Place("l", 3, 50)), overrides=None, *,
                 key_height=0.73, key_front=-0.374, keyboard=None, pedal=None, **body):
        """key_height: floor to the resting top of the white keys (73 cm, set by the project owner).
        key_front: y of their edges nearest the player. pedal: a DamperPedal under the right foot.
        """
        if any(p.side not in ("r", "l") or p.finger not in (1, 2, 3, 4, 5) for p in places):
            raise ValueError("a place needs side r or l and a finger from 1 to 5")
        self.keyboard = keyboard or KeyboardGeometry()
        self.places, self.p, keys = tuple(places), resolve(overrides), set()
        # m, how far right of its key's middle, and how much further into the keys than usual, each place goes down.
        self.aside, self.deeper = np.zeros(len(self.places)), np.zeros(len(self.places))
        for side in {p.side for p in places}:
            notes = [p.note for p in places if p.side == side]
            if not self.keyboard.lowest <= min(notes) <= max(notes) <= self.keyboard.highest:
                raise ValueError("a place is not on the keyboard")
            keys |= set(range(max(self.keyboard.lowest, min(notes) - self.NEAR),
                              min(self.keyboard.highest, max(notes) + self.NEAR) + 1))
        self.keys = tuple(sorted(keys))
        self.key_height, self.key_front = key_height, key_front
        self.pedal = pedal
        super().__init__(**body)
        self.timestep, self.scratch = self.model.opt.timestep, mujoco.MjData(self.model)
        self._bind_keys()
        if pedal:
            pedal.bind(self.model)
        # Free coordinates with a range, as positions in `free`.
        self.limited = np.flatnonzero(self.model.jnt_limited[self.model.dof_jntid[self.free]])
        self.digits = {side: self._digits(side) for side in {p.side for p in places}}
        self.work = {"hammer": 0.0}
        self._reset_keys()

    def _digits(self, side):
        """The colliding shapes of a thumb, and those of each other finger."""
        found = {f: [] for f in range(1, 6)}
        for shape in np.flatnonzero(self.model.geom_contype | self.model.geom_conaffinity):
            body = self.model.body(self.model.geom_bodyid[shape]).name
            if body.endswith(f"thumb_{side}"):
                found[1].append(shape)
            elif part := re.fullmatch(rf"(?:(\d)proxph|(?:mid|dist)ph(\d))_{side}", body):
                found[int(part[1] or part[2])].append(shape)
        return found.pop(1), list(found.values())

    def _extend(self, spec):
        if self.pedal:
            self.pedal.add(spec, self.key_front)
        for i, note in enumerate(self.keys):
            self._add_key(spec, f"key{i}", self.key_x(note), self.key_front, self.key_height, note)
        # The finger and wrist values of the single hand, on both sides.
        for joint in spec.joints:
            name = plain(joint.name)
            if name.startswith(HAND_JOINTS) or name in WRIST_JOINTS:
                damping, stiffness = _joint_settings(name + "_r", self.p)
                joint.damping, joint.stiffness = [damping, 0, 0], [stiffness, 0, 0]
                joint.solref_limit = [0.005, 1.0]
                if name.startswith(HAND_JOINTS):
                    # A relaxed hand is a little bent.
                    rest = POSTURE[name + "_r"]
                    joint.springref = np.degrees(rest) if spec.compiler.degree else rest
        for geom in spec.geoms:
            if geom.contype and re.match(r"5?(dist|midph)", geom.parent.name):
                geom.friction = [self.p["tip_friction"], 0.005, 0.0001]
                geom.solref = [self.p["tip_contact_time"], 1.0]

    def key_x(self, note):
        """x of the middle of a key: higher notes lie to the player's right, towards -x."""
        return self.keyboard.width / 2 - self.keyboard.middle(note)

    def spot(self, i):
        """Where the finger of place i touches its resting key."""
        place = self.places[i]
        note, into = place.note, self.INTO_BLACK
        if not self.keyboard.is_black(note):
            # The thumb is short: where it plays, the longer fingers reach further into the keys.
            thumb = any(p.side == place.side and p.finger == 1 for p in self.places)
            into = self.INTO_WITH_THUMB[place.finger] if thumb else self.INTO_WHITE
        into += self.keyboard.front(note) + self.deeper[i]
        return np.array([self.key_x(note) - self.aside[i], self.key_front - into, self.key_height + self.keyboard.height(note, into)])

    def start(self, q, activation):
        """Rest in posture q with the keys up."""
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[:], d.act[:] = q, activation
        self.work = {"hammer": 0.0}
        self._reset_keys()
        if self.pedal:
            self.pedal.events = []
        mujoco.mj_forward(self.model, d)

    def ready(self, reach=0.46, height=None, level=True, aim=False, begin=None, **posture):
        """Sit with every playing finger over its first key and settle.

        level: the hands keep the tilt they have when each finger has a white key of its own. Without it
        they may roll and pitch, which spreads the tips further. aim: put the tips back over their keys
        while the body settles. A hand that is spread wide drifts off them otherwise. begin: joint positions to
        start from, instead of sitting down with the usual hand.

        Returns joint positions and activations. Thumbs and fingers that play nothing are held
        CLEAR above the others, or they would press keys too.
        """
        above = Performer.LIFT if height is None else height
        first = self.first_places()
        # Where the middle finger would be if each finger had a white key of its own.
        middle = [abs(self.spot(i)[0]) - (self.places[i].finger - 3) * self.keyboard.pitch for i in first]
        posture.setdefault("spread", float(np.mean(middle)))
        q, miss = (begin, 0.0) if begin is not None else self.sit(key=self.key_height + above, reach=reach, **posture)
        if miss > 0.005:
            raise ValueError(f"the posture misses its contacts by {1000 * miss:.0f} mm")
        goal = np.array([self.spot(i) for i in first]) + [0, 0, above]
        if len(first) > len({self.places[i].side for i in first}) or any(self.places[i].finger != 3 for i in first):
            q = self.reach(q, first, goal, self.give(TO_THE_KEYS), level=level)
            if q is None:
                raise ValueError("the fingers do not reach their first keys together")
        q = self._raise_idle(q, goal[:, 2].max())
        if self.pedal:
            q = self.tread(q, Performer.OVER_PEDAL)
            if q is None:
                raise ValueError("the right foot does not reach the pedal")
        self.start(q, self.balance(q)["activation"])
        holder = (Aimer if aim else Holder)(self, q, interval=0.002, effort=Performer.EFFORT)
        holder.kp, holder.kd = self.gains()          # as while playing
        return holder.settle()

    def first_places(self):
        """The first place of each playing finger."""
        found = {}
        for i, place in enumerate(self.places):
            found.setdefault((place.side, place.finger), i)
        return list(found.values())

    def give(self, movers):
        """How far each free coordinate gives way when the playing fingers move; see FROM_THE_FINGER."""
        fingers = {(p.side, p.finger) for p in self.places}
        return np.array([self._give(n, movers, fingers) for n in self.names])

    @staticmethod
    def _give(joint, movers, fingers):
        name, side = plain(joint), joint[-1]
        if name.startswith(HAND_JOINTS + WRIST_JOINTS + ARM_JOINTS) and side not in "rl":
            side = "r"                               # a few right-hand joints have no suffix
        playing = [f for s, f in fingers if s == side]
        if name.startswith(("mcp", "pm")):
            start = "mcp" if name.startswith("mcp") else "pm"
            if int(name.removeprefix(start)[0]) not in playing:
                return 0.0
            # Fingers of one hand must spread to meet their keys; a lone finger is carried there.
            name = start if "abduction" not in name else "spread" if len(playing) > 1 else ""
        elif name.startswith(("cmc", "mp_", "ip_")):
            return movers.get("thumb", 0.0) if 1 in playing else 0.0
        elif name in WRIST_JOINTS + ARM_JOINTS and not playing:
            return 0.0
        return movers.get(name, 0.0)

    def reach(self, q, places, goal, give, level=False, vertical=None, tolerance=1e-8, axes=slice(None), apart=None, over=None, floors=None):
        """The nearest posture to q with the tips of `places` at `goal`, or None.

        level: the hands keep the tilt they have in q, or the one in `vertical`: for each side,
        the direction of gravity as the hand sees it. axes: which of x, y, z must match.
        apart: least distance (m) between a playing hand's thumb and its other fingers; negative: how deep they may overlap.
        over: least height (m) of the tips of its idle fingers. `give` must let them move.
        floors: for each of `places` the least height (m) of its tip, which may then be anywhere above, or nan if it has to be at its goal.
        """
        m, d, q = self.model, self.scratch, q.copy()
        ranges = self.joint_ranges(q)
        loose = np.zeros(len(places), bool) if floors is None else ~np.isnan(floors)
        turn, arm = np.zeros((3, m.nv)), 0.1         # 0.1 m times rad: how much a tilt counts
        if level and vertical is None:
            self.look(q)
            vertical = self.hand_verticals(places)
        for _ in range(60):
            self.look(q)
            G = self.tangent(q)
            miss = [(goal[k] - self.tip(i, d))[axes] for k, i in enumerate(places) if not loose[k]]
            J = [self.tip_slopes(i, d)[axes] @ G for k, i in enumerate(places) if not loose[k]]
            for side, down in (vertical or {}).items():
                hand = m.body(f"lunate_{side}").id
                mujoco.mj_jacBody(m, d, None, turn, hand)
                J.append(arm * (turn @ G)[:2])
                miss.append(arm * np.cross(d.xmat[hand].reshape(3, 3) @ down, [0, 0, 1.0])[:2])
            closer = [] if apart is None else self.crowded(places, d, apart)
            closer += [] if over is None else self.sunk(places, d, over)
            for k in np.flatnonzero(loose):
                if (short := floors[k] - self.tip(places[k], d)[2]) > -1e-3:
                    closer.append((short, self.tip_slopes(places[k], d)[2]))
            # With every finger free nothing has to match, and only the least heights and the room are left.
            if np.abs(np.concatenate([np.zeros(0), *miss])).max(initial=0) < tolerance and all(short < 1e-5 for short, _ in closer):
                return q
            for short, slope in closer:
                J.append((slope @ G)[None])
                miss.append([short])
            J, miss = np.vstack(J), np.concatenate(miss)
            self._approach(q, J, miss, give, ranges)
        return None

    def crowded(self, places, data, apart):
        """Where the thumb of a playing hand is nearer than `apart` to a finger: (m that are missing, d(distance)/d(joint speeds)) each."""
        m, rows, ends, slopes = self.model, [], np.zeros(6), np.zeros((2, 3, self.model.nv))
        for thumb, others in (self.digits[side] for side in {self.places[i].side for i in places}):
            for finger in others:
                nearest = (apart, None, None)
                for one in thumb:
                    for other in finger:
                        distance = mujoco.mj_geomDistance(m, data, one, other, max(apart, 0) + 1e-3, ends)
                        if distance < nearest[0]:
                            nearest = distance, (one, other), ends.reshape(2, 3).copy()
                distance, pair, points = nearest
                if pair is None:
                    continue
                for J, shape, point in zip(slopes, pair, points):
                    mujoco.mj_jac(m, data, J, None, point, m.geom_bodyid[shape])
                rows.append((apart - distance, self._away(data, pair, points, distance) @ (slopes[1] - slopes[0])))
        return rows

    def _away(self, data, pair, points, distance, step=1e-6):
        """The direction in which the second of two shapes moves straight away from the first, also where they just touch."""
        if abs(distance) > 1e-5:
            return (points[1] - points[0]) / distance
        # The nearest points are the same or nearly so. How the distance changes when the second shape moves tells the direction.
        place, away = data.geom_xpos[pair[1]], np.zeros(3)
        for axis in range(3):
            here = place[axis]
            for sign in (1, -1):
                place[axis] = here + sign * step
                away[axis] += sign * mujoco.mj_geomDistance(self.model, data, *pair, 1.0, None) / (2 * step)
            place[axis] = here
        size = np.linalg.norm(away)
        if not 0.5 < size < 2:
            raise ArithmeticError("the direction between a thumb and a finger that touch is not known")
        return away / size

    def sunk(self, places, data, over):
        """Which idle fingers of the playing hands are lower than `over`: (m that are missing, d(height)/d(joint speeds)) each."""
        playing, rows = {(p.side, p.finger) for p in self.places}, []
        for side in {self.places[i].side for i in places}:
            for finger in range(1, 6):
                if (side, finger) not in playing and (short := over - self.tip_of(side, finger, data)[2]) > -1e-3:
                    rows.append((short, self.slopes_of(side, finger, data)[2]))
        return rows

    def _approach(self, q, J, miss, give, ranges):
        """Change q by one step that removes `miss`, where J is d(what is missed)/d(free coordinates)."""
        low, high, limited = ranges
        # Joints that would leave their range stay at its end, and the others do the rest.
        now, free = q[limited], give.copy()
        for _ in range(5):
            change = free * (J.T @ np.linalg.solve(J * free @ J.T + 1e-9 * np.eye(len(J)), miss))
            change = np.clip(change, -0.1, 0.1)
            turned = change[self.limited]
            kept = np.clip(turned, low - now, high - now)
            out = np.abs(kept - turned) > 1e-9
            if not out.any():
                break
            free[self.limited[out]] = 0
        change[self.limited] = kept
        full = np.zeros(self.model.nv)
        full[self.free] = change
        mujoco.mj_integratePos(self.model, q, full, 1.0)
        self.expand(q)

    def sole_forces(self, data, force):
        """(N on the foot, point, direction) per capsule, if it alone balances `force` at the load point."""
        hinge, axis = data.body(DamperPedal.NAME).xpos, np.array([-1.0, 0, 0])
        rows = []
        for _, point, up in self.sole(data):
            turn = axis @ np.cross(point - hinge, -up)          # of the pedal, per N that the foot pushes
            if not turn > 0.1 * self.pedal.nose_arm:
                raise FootOffPedal("the foot cannot push the pedal down from here")
            rows.append((force * self.pedal.arm / turn, point, up))
        return rows

    def heel(self, data):
        """Points under the back ends of the two long capsules of the right foot: (point, direction) each."""
        rows = []
        for name in SOLE:
            g = self.model.geom(name)
            along = data.geom_xmat[g.id].reshape(3, 3)[:, 2] * g.size[1]
            end = data.geom_xpos[g.id] + (along if along[1] > 0 else -along)
            rows.append((end - [0, 0, g.size[0]], np.array([0, 0, 1.0])))
        return rows

    def sole(self, data):
        """Where the two capsules come nearest to the pedal's end: (gap, point on the foot, direction of the gap)."""
        nose, rows = self.model.geom(DamperPedal.NAME), []
        across, middle = data.geom_xmat[nose.id].reshape(3, 3)[:, 2], data.geom_xpos[nose.id]
        for name in SOLE:
            g = self.model.geom(name)
            along, centre = data.geom_xmat[g.id].reshape(3, 3)[:, 2], data.geom_xpos[g.id]
            slant, apart = along @ across, centre - middle
            if 1 - slant ** 2 < 0.01:
                raise FootOffPedal("the foot lies along the pedal's end")
            # Nearest points of the two axes, which end where the round caps begin (Ericson 2005, 5.1.9).
            on_foot = np.clip((slant * (apart @ across) - apart @ along) / (1 - slant ** 2), -g.size[1], g.size[1])
            on_nose = apart @ across + slant * on_foot
            if abs(on_nose) > nose.size[1]:
                on_nose = np.clip(on_nose, -nose.size[1], nose.size[1])
                on_foot = np.clip(slant * on_nose - apart @ along, -g.size[1], g.size[1])
            axis = centre + on_foot * along
            up = axis - middle - on_nose * across
            # Below the pedal, where the search for a posture starts, the distance counts as negative.
            distance = np.linalg.norm(up) * (1 if up[2] > 0 else -1)
            if abs(distance) < 1e-6:
                raise FootOffPedal("the axes of the foot and of the pedal's end cross")
            up /= distance
            rows.append((distance - g.size[0] - nose.size[0], axis - g.size[0] * up, up))
        return rows

    def on_pedal(self, data):
        """Whether both capsules are over the pedal, and neither beside its ends nor against its edge."""
        nose = self.model.geom(DamperPedal.NAME)
        across = data.geom_xmat[nose.id].reshape(3, 3)[:, 2]
        return all(abs((point - data.geom_xpos[nose.id]) @ across) < nose.size[1] and up[2] > 0.5
                   and gap > -nose.size[0] for gap, point, up in self.sole(data))

    def foot_slope(self, data, point, direction):
        """d(point of the right foot along direction)/d(all joint speeds)."""
        J = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, J, None, point, self.model.body("calcn_r").id)
        return direction @ J

    def tread(self, q, above, tolerance=1e-6):
        """The nearest posture to q with the right heel on the floor and the sole over or on the pedal, or
        None. Only the right leg moves. The pedal lies under the middle of the foot, whose ball is BALL
        beyond the end.

        above: minus the depth of the pedal's load point, where all depths and forces hold. The sole rests
        on the end of the lever, which moves further. For positive values it goes where the lever would
        be if it could turn up beyond its rest, so the foot keeps its speed when it meets the pedal.
        """
        d, q, ranges = self.scratch, q.copy(), self.joint_ranges(q)
        give = np.array([1.0 if n in RIGHT_LEG else 0.0 for n in self.names])
        self.pedal.set_depth(q, -above, beyond_rest=True)
        side, forward = np.eye(3)[:2]
        for _ in range(100):
            self.look(q)
            try:
                G, heel, sole = self.tangent(q), self.heel(d), self.sole(d)
            except FootOffPedal:
                return None
            ball = np.mean([self.ball(d, name) for name in SOLE], 0)
            middle = np.mean([point for _, point, _ in sole], 0)
            miss = np.array([-SINK - heel[0][0][2], -SINK - heel[1][0][2],
                             -np.mean([gap for gap, _, _ in sole]),
                             -self.pedal.p["aside"] - middle[0], self.pedal.front - self.BALL - ball[1]])
            if np.abs(miss).max() < tolerance:
                over = self.on_pedal(d)
                self.pedal.set_depth(q, -above)
                return q if over else None
            J = np.array([self.foot_slope(d, *heel[0]), self.foot_slope(d, *heel[1]),
                          np.mean([self.foot_slope(d, point, up) for _, point, up in sole], 0),
                          self.foot_slope(d, middle, side), self.foot_slope(d, ball, forward)]) @ G
            self._approach(q, J, miss, give, ranges)
        return None

    def ball(self, data, name):
        """Front end of a capsule of the foot."""
        g = self.model.geom(name)
        along = data.geom_xmat[g.id].reshape(3, 3)[:, 2] * g.size[1]
        return data.geom_xpos[g.id] - (along if along[1] > 0 else -along)

    def joint_ranges(self, q):
        """(lowest, highest, addresses in q) of the `limited` free coordinates; a joint that is beyond
        its range in q may stay there but go no further."""
        m, joints = self.model, self.model.dof_jntid[np.asarray(self.free)[self.limited]]
        at = m.jnt_qposadr[joints]
        return np.minimum(m.jnt_range[joints, 0], q[at]), np.maximum(m.jnt_range[joints, 1], q[at]), at

    def hand_verticals(self, places):
        """The vertical as each playing hand sees it in the posture last looked at."""
        return {side: self.scratch.body(f"lunate_{side}").xmat.reshape(3, 3).T[:, 2].copy()
                for side in {self.places[i].side for i in places}}

    def look(self, q):
        """Put `scratch` into posture q."""
        self.scratch.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.scratch)
        mujoco.mj_comPos(self.model, self.scratch)

    def gains(self):
        """How hard each free coordinate is pulled to its plan (1/s², 1/s): hands most, trunk and legs least."""
        names = [plain(n) for n in self.names]
        stiff = np.array([2500.0 if n.startswith(HAND_JOINTS) or n in WRIST_JOINTS
                          else 900.0 if n in ARM_JOINTS else 100.0 for n in names])
        if self.pedal:
            stiff[[n in RIGHT_LEG for n in self.names]] = 2500.0
        return stiff, np.where(stiff == 100, 20.0, 1.6 * np.sqrt(stiff))

    def _raise_idle(self, q, height):
        """Stretch idle fingers and thumbs until their tips are CLEAR above `height` and above any black key below, if they can."""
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
                    x, y, z = self.tip_of(side, finger)
                    if z > max(height, self._black_top(x, y)) + self.CLEAR:
                        low = (low + high) / 2
                    else:
                        high = (low + high) / 2
        return q

    def _black_top(self, x, y, beside=0.010):
        """Height of the resting black key under a tip at (x, y), or less than `beside` (m) from it; 0 where there is none."""
        k, into = self.keyboard, self.key_front - y
        heights = [k.height(n, max(into, k.front(n))) for n in self.keys if k.is_black(n)
                   and abs(x - self.key_x(n)) < k.black_width / 2 + beside and into > k.front(n) - beside]
        return self.key_height + max(heights) if heights else 0.0

    def step(self, excitation):
        """Advance one time step with 416 excitations; return new events."""
        depth, velocity = self.key_depth(), self.key_velocity()
        pedal = self.pedal.depth(self.data) if self.pedal else 0.0
        self.data.ctrl[:] = np.clip(excitation, 0, 1)
        self.advance()
        if not np.isfinite(self.data.qpos).all() or self.data.warning.number.any():
            raise FloatingPointError("the simulation became unstable")
        if self.pedal:
            self.pedal.note(pedal, self.data, self.timestep)
        return self._key_events(depth, velocity)

    def tip(self, i, data=None):
        """Lowest point of the finger of place i."""
        return self.tip_of(self.places[i].side, self.places[i].finger, data)

    def tip_of(self, side, finger, data=None):
        return self.lowest(self._tip_shape(side, finger), data)

    @staticmethod
    def _tip_shape(side, finger):
        return {1: "distal_thumb_coll_2", 5: "5distph_coll_2"}.get(finger, f"distph{finger}_coll_2") + f"_{side}"

    def tip_slopes(self, i, data):
        """d(tip of place i)/d(all joint speeds), 3 rows."""
        return self.slopes_of(self.places[i].side, self.places[i].finger, data)

    def slopes_of(self, side, finger, data):
        J = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, J, None, self.tip_of(side, finger, data),
                      self.model.geom(self._tip_shape(side, finger)).bodyid[0])
        return J


# How far each joint gives way when a fingertip has to move. Everything else stays.
# The arm hardly follows a stroke: it would carry the other fingers along, which then have to work
# against it.
# The muscles that lift a finger also straighten it, so the middle joint moves more readily than the knuckle.
FROM_THE_FINGER = {"mcp": 1.0, "pm": 3.0, "spread": 0.3, "thumb": 1.0, "flexion": 0.1, "elbow_flexion": 0.01,
                   "elv_angle": 0.005, "shoulder_elv": 0.005, "shoulder_rot": 0.005}
# For wide movements the arm does the work and the hand keeps its slope.
FROM_THE_ARM = {"flexion": 0.3, "deviation": 0.3, "pro_sup": 0.5,
                "elbow_flexion": 1.0, "elv_angle": 1.0, "shoulder_elv": 1.0, "shoulder_rot": 1.0,
                "mcp": 0.3, "pm": 0.3, "spread": 0.3, "thumb": 0.3}
# Before playing: spread the hand over its keys.
TO_THE_KEYS = {**FROM_THE_ARM, "mcp": 1.0, "pm": 1.0, "spread": 1.0, "thumb": 1.0}
TRUNK = ("flex_extension", "lat_bending", "axial_rotation")


class OutOfReach(ArithmeticError):
    """No posture puts a fingertip or the foot where the plan wants it. `share`: how much of the plan went well."""

    def __init__(self, share):
        super().__init__(f"a fingertip or the foot cannot follow its plan after {100 * share:.0f}% of it")
        self.share = share


class Performer(Holder):
    """Plays strokes with muscle excitations, starting from a posture with the tips over the keys.

    `ready` comes from BodyPiano.ready(). The finger of the first place on each side starts over
    its key; a finger with several places travels between them.
    """

    LIFT = 0.008         # tip above the resting key between strokes
    TIPS = 0.3           # kg^0.5, how much fingertip accelerations count, see Holder.excitation
    PRESS = 0.5          # N, planned push on the key bed
    OFF = 0.012          # m, how far from the middle of the touching area a finger may start
    APPROACH = 0.15      # s, time to get there
    OVER_PEDAL = 0.003   # m, sole above the resting pedal, as a depth at its load point
    PRESS_PEDAL = 10.0   # N, planned push on the pedal's stop
    EFFORT = 0.3         # price of muscle activity. With less, all muscles work for what light fingers cannot do
    LEAD = 0.008         # s, how far ahead of time the plan is followed, as muscles build up force slowly
    KEY = 0.3            # share of the key's inertia that counts when a finger on the key is off its plan
    ARCH = 0.03          # extra height halfway through a move between keys, m per 0.3 m, at most

    def __init__(self, body, ready, strokes, seconds, interval=0.002, trunk=None, arm=None, pedal=(), guide=None, travels=None, apart=None, through=None):
        """strokes: {place index: [Stroke]}; only onset, speed, hold and up are used.

        trunk: rows of (flexion, side bend, turn) to add to the posture, one per time in
        `timetable(seconds, interval)`, which runs LEAD beyond the end. arm: changes to FROM_THE_ARM. pedal: [Press].
        guide: called with this object once the tips are planned; gives a posture per time that the body stays near to,
        instead of the one before. travels: {place index: (s, s)} when its finger sets off for it, at the earliest, and is there.
        A place with a travel but no stroke is only gone to. apart: see `reach`.
        through: {place index: share}. A finger comes to rest on its key before it takes it along. At these places one that has just
        come to its key is still on its way down by then, for this share of the time from there to the let-off.
        """
        q, self.activation = ready
        super().__init__(body, q, interval=interval, effort=self.EFFORT)
        self.travels, self.through = travels or {}, through or {}
        if not all(0 <= share <= 1 for share in self.through.values()):
            raise ValueError("through takes shares")
        self.lead, self.row = round(self.LEAD / interval), 0
        self.kp, self.kd = body.gains()
        self.trunk = trunk
        if pedal and not body.pedal:
            raise ValueError("the piano has no pedal")
        # Places that share a finger, in the order of `places`.
        groups = {}
        for i, place in enumerate(body.places):
            groups.setdefault((place.side, place.finger), []).append(i)
        self.first = body.first_places()
        self.apart = apart
        self.stroke, self.travel = body.give(FROM_THE_FINGER), body.give({**FROM_THE_ARM, **(arm or {})})
        self.times = self.timetable(seconds, interval)
        if set(strokes) - set(range(len(body.places))):
            raise ValueError("strokes for a place that does not exist")
        plans = [self.plan({i: strokes.get(i, []) for i in group}, self.times) for group in groups.values()]
        self.shift, self.above, self.height, self.weight = (np.stack(part, 1) for part in zip(*plans))
        self.force = self.key_forces()
        self.guide = guide(self) if guide else None
        self.path = self._path() if self.guide is None else self.guide
        self.foot, self.foot_force = self.pedal_plan(pedal)
        if self.foot is not None:
            self._add_leg()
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
        return np.arange(whole(seconds, interval, "seconds") + round(Performer.LEAD / interval) + 2) * interval

    def plan(self, strokes, times):
        """One tip over time: shift from its first key (x, y, z), height while travelling, height
        with the strokes, and the force (N) that carries the key it plays or played last.

        Heights are above the resting top of the key, so negative while the key is down.
        """
        p, home = self.body.p, self.body.spot(min(strokes))
        shift, above = np.zeros((len(times), 3)), np.full(len(times), self.LIFT)
        dip = np.zeros(len(times))
        weight = np.full(len(times), self.body.balance_force(self.body.places[min(strokes)].note))
        bed = p["key_travel"] + 0.0005
        here, left, rested = np.zeros(3), 0.0, 0.0   # where the tip is, since when it may leave, when it is up
        silent = [(self.travels[i][0], None, i) for i, group in strokes.items() if not group and i in self.travels]
        for _, s, place in sorted([(s.onset, s, i) for i, group in strokes.items() for s in group] + silent, key=lambda r: r[0]):
            there = self.body.spot(place) - home
            if s is None:
                leave, end = max(self.travels[place][0], left), self.travels[place][1]
                if not leave < end:
                    raise ValueError(f"no time to travel to place {place}")
                shift, above = self._move(shift, above, here, there, leave, end)
                here, left, rested = there, end, max(rested, end)
                continue
            if not (np.isfinite([s.onset, s.speed, s.hold, s.up]).all() and s.speed > 0 and s.up > 0 and s.hold >= 0):
                raise ValueError("a stroke needs a positive speed and up, and a hold of at least 0")
            # The finger first comes down on the key, then takes it along: with the hammer on it
            # a key is heavier than a finger, and one that is hit in flight stops the finger.
            way = p["letoff_depth"]
            half = 1.875 * way / s.speed             # let-off is passed at the peak speed
            touch = s.onset - half
            begin = touch - 1.875 * self.LIFT / s.speed
            if begin < rested - 1e-9:
                raise ValueError(f"the stroke at {s.onset} s would begin before the finger is up again")
            moved = (there != here).any()
            if moved:
                leave, there_at = self.travels.get(place, (left, begin))
                leave, there_at = max(leave, left), min(there_at, begin)
                if not leave < there_at:
                    raise ValueError(f"no time to travel to place {place}")
                shift, above = self._move(shift, above, here, there, leave, there_at)
            down = -self.LIFT * smooth((times - begin) / (touch + self.through.get(place, 0.0) * moved * half - begin)) - 2 * way * smooth((times - touch) / (2 * half))
            down = np.maximum(-bed - self.LIFT, down)
            up = -(bed + self.LIFT) * (1 - smooth((times - s.onset - s.hold) / s.up))
            dip = np.where(times > s.onset + s.hold, up, np.where(times > begin, down, dip))
            weight[times > begin] = self.body.balance_force(self.body.places[place].note)
            here, left, rested = there, s.onset + s.hold + s.up / 2, s.onset + s.hold + s.up
        return shift, above, above + dip, weight

    def _move(self, shift, above, here, there, leave, end):
        """The shift and the height of a tip that also goes from here to there between two times."""
        share = (self.times - leave) / (end - leave)
        rise = min(self.ARCH, self.ARCH * abs(there[0] - here[0]) / 0.3) * 64 * (np.clip(share, 0, 1) * (1 - np.clip(share, 0, 1))) ** 3
        return np.where((self.times > leave)[:, None], here + (there - here) * smooth(share)[:, None], shift), above + rise

    def _path(self):
        """Joint positions that put every tip where it is planned.

        First the arm carries the hand, keeping its slope; then the finger makes the stroke.
        """
        b, m, q = self.body, self.body.model, self.q.copy()
        bends = [m.joint(name).qposadr[0] for name in TRUNK]
        rest, path = q[bends].copy(), []
        b.look(q)
        spots = np.array([b.spot(i) for i in self.first])
        away = np.array([b.tip(i, b.scratch) for i in self.first]) - spots
        for i, (aside, along, _) in zip(self.first, away):
            if abs(aside) > b.keyboard.black_width / 2 or abs(along) > self.OFF:
                raise ValueError(f"at the start, the finger of place {i} is not over its key")
        # The settled posture is some millimetres off; the hand goes to the right spot first.
        away[:, 2] -= self.LIFT
        fade = 1 - smooth(self.times / self.APPROACH)
        travels = self.trunk is not None or np.ptp(self.shift) > 0
        vertical = b.hand_verticals(self.first) if travels else None
        for row in range(len(self.times)):
            under = spots + self.shift[row] + fade[row] * away
            goal = under + np.outer(self.above[row], [0, 0, 1])
            if self.trunk is not None:
                q[bends] = rest + self.trunk[row]
                b.expand(q)
            if travels or fade[row] > 0:
                q = b.reach(q, self.first, goal, self.travel, vertical=vertical, apart=self.apart)
            goal = under + np.outer(self.height[row], [0, 0, 1])
            path.append(None if q is None else b.reach(q, self.first, goal, self.stroke, axes=slice(2, 3), apart=self.apart))
            if path[-1] is None:
                raise OutOfReach(row / len(self.times))
        return np.array(path)

    def points(self, data):
        """The fingertips of the playing hands: they matter more than any single joint."""
        b = self.body
        G, sides = b.tangent(data.qpos), {b.places[i].side for i in self.first}
        return self.TIPS * np.vstack([b.slopes_of(side, f, data) @ G for side in sorted(sides) for f in (1, 2, 3, 4, 5)])

    def carried(self, data, G, feedback):
        """A finger on a key moves the key too. The plan's own share is in `push` already."""
        b, total = self.body, np.zeros(len(feedback))
        for k, force in zip(self.first, self.force[self.row]):
            if force > 0:
                down = b.tip_slopes(k, data)[2] @ G
                total += self.KEY * b.p["key_mass"] * down * (down @ feedback)
        return total

    def push(self, i):
        """Torques from the keys that are expected at row i of the plan."""
        b, total = self.body, np.zeros(self.body.model.nv)
        for k, force in zip(self.first, self.force[i]):
            if force > 0:
                total += force * b.tip_slopes(k, b.scratch)[2]
        if self.foot is not None and self.foot_force[i] > 0:
            total += np.mean([force * b.foot_slope(b.scratch, point, up)
                              for force, point, up in b.sole_forces(b.scratch, self.foot_force[i])], 0)
        return total

    def pedal_plan(self, presses):
        """Minus the depth of the pedal's load point (above zero: see `tread`) and the force there, over time."""
        pedal, t = self.body.pedal, self.times
        if pedal is None:
            return None, None
        top, bottom = self.OVER_PEDAL, -pedal.p["travel"] - 0.0005
        shares = np.linspace(0, 1, 1001)
        # Share of the time for the whole way at which the dampers leave the strings.
        leave = float(np.interp((top + pedal.p["lift_depth"]) / (top - bottom), smooth(shares), shares))
        height, free = np.full(len(t), top), 0.0
        for press in sorted(presses, key=lambda p: p.down):
            if not (np.isfinite([press.down, press.up, press.move]).all() and press.move > 0):
                raise ValueError("a press needs finite times and a positive move")
            down, up = press.down - leave * press.move, press.up - (1 - leave) * press.move
            if down < free - 1e-9 or up < down + press.move - 1e-9:
                raise ValueError(f"no time for the foot to press at {press.down} s")
            # The event at `up` must be simulated. The foot may still be on its way up when time ends.
            end = t[-2 - self.lead]
            if press.up > end:
                raise ValueError(f"the simulation ends at {end:.2f} s, before the pedal comes up at {press.up} s")
            height += (bottom - top) * (smooth((t - down) / press.move) - smooth((t - up) / press.move))
            free = up + press.move
        speed = -np.gradient(height, self.interval)
        force = pedal.force(-height, speed, np.gradient(speed, self.interval))
        force = np.where(height <= bottom + 1e-4, force + self.PRESS_PEDAL, force)
        return height, np.where(height < 0, np.maximum(force, 0), 0)

    def _add_leg(self):
        """Put the right leg's part of the plan into the path."""
        b, m = self.body, self.body.model
        at = [m.joint(name).qposadr[0] for name in RIGHT_LEG]
        # The settled foot is a little off; it goes to the right spot first.
        b.look(self.q)
        start, q = self.q[at].copy(), self.q.copy()
        known = {}
        legs = []
        for height in self.foot:
            if (key := round(float(height), 6)) not in known:
                q = b.tread(q, height)
                if q is None:
                    raise OutOfReach(len(legs) / len(self.foot))
                known[key] = q[at].copy()
            legs.append(known[key])
        fade = 1 - smooth(self.times / self.APPROACH)
        legs = np.array(legs)
        self.path[:, at] = legs + fade[:, None] * (start - legs[0])
        for row in self.path:
            b.expand(row)

    def key_forces(self):
        """N that each key pushes back with, a row per time: weight, friction, damping and inertia.

        An approximate guess for the controller, not the key's dynamics: it follows the plan, not the
        key, and smears the loss of the hammer at the let-off over neighbouring rows.
        """
        p = self.body.p
        speed = -np.gradient(self.height, self.interval, axis=0)
        gain = np.gradient(speed, self.interval, axis=0)
        mass = np.where(-self.height < p["letoff_depth"], p["key_mass"], p["key_mass_after_letoff"])
        rise = p["balance_rise"] * np.clip(-self.height / p["key_travel"], 0, 1)
        force = self.weight + rise + p["key_friction"] * np.sign(speed) + p["key_damping"] * speed + mass * gain
        force = np.where(self.height < -p["key_travel"] + 1e-4, self.PRESS, force)
        return np.where(self.height < 0, np.maximum(force, 0), 0)

    def play(self):
        """Run the plan from rest. Returns a row per interval: time, key depths, sum of squared activations."""
        b, rows = self.body, []
        b.start(self.q, self.activation)
        self.excitations = []
        for i in range(1 + self.lead, len(self.times) - 1):
            self.row = i
            b.look(b.data.qpos)
            u = self.excitation(self.path[i], self.speed[i], self.acceleration[i], self.push(i))[0]
            self.excitations.append(u)
            for _ in range(self.steps):
                b.step(u)
            rows.append((b.data.time, *b.key_depth(), (b.data.act ** 2).sum()))
        return np.array(rows)


class Aimer(Holder):
    """Settles with the playing fingertips over their first keys."""

    TIPS, points = Performer.TIPS, Performer.points

    def __init__(self, body, q, **settings):
        self.first = body.first_places()
        super().__init__(body, q, **settings)
        self.goal = np.array([body.spot(i) for i in self.first]) + [0, 0, Performer.LIFT]

    def settle(self, rounds=4, seconds=0.25):
        b = self.body
        for _ in range(rounds):
            self.hold(seconds, record=seconds)
            now = b.data.qpos.copy()
            aimed = b.reach(now, self.first, self.goal, b.give(TO_THE_KEYS))
            self.q = now if aimed is None else aimed
        self.com = b.data.subtree_com[0].copy()
        return now, b.data.act.copy()
