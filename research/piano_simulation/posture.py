"""Hands that press their keys without pressing the keys beside them, found from the geometry alone (#228)."""
import mujoco
import numpy as np

from body_piano import FROM_THE_FINGER, TO_THE_KEYS, Performer, finger_shapes, own_muscles, right_arm

TRIES = 3000
HELD = 100                          # of the hands with room, how many are tried for the effort of holding them
FAR = 0.03                          # m, distances beyond this are not told apart
ENOUGH = 0.002                      # m: more room than this is not better
LOAD = 2.0                          # N on each playing tip when the effort of a hand is judged, about what a stroke needs
EVEN = 1e-3                         # share of the squared activations beside the squared torques (N m) that stay unbalanced
APART = 0.3                         # rad: two starts differ by more than this in some joint of the arm or hand
ASIDE = {False: 0.006, True: 0.002}     # m from the middle of a white and a black key
# Ranges to draw from. rad: how far the hand is pitched and rolled, and the joints from which the thumb and the little finger
# start. m: where the hand is along the keyboard, and how much further into the keys than usual the tips go down.
PITCH, ROLL, ALONG = (-0.6, 0.2), (-0.1, 0.7), (-0.04, 0.04)
JOINTS = {"cmc_flexion": (0.0, 0.6), "cmc_abduction": (0.3, 0.75), "pm5_flexion_r": (0.2, 1.2), "mcp5_flexion_r": (-0.2, -0.2)}
DEEPER = (-0.015, 0.010)


def room(piano, fingers, keys):
    """Least distance (m) in `scratch` between the playing fingers and keys that are not played, up to FAR."""
    data, model = piano.scratch, piano.model
    return min((mujoco.mj_geomDistance(model, data, finger, key, FAR, None) for finger in fingers for key in keys), default=FAR)


def clear_starts(piano, count, tries=TRIES, seed=0):
    """Up to `count` ways to start: {"begin": joint positions, "aside", "deeper", "room"}, for a right hand that plays all its places at once.

    Draws hands at random and presses their keys to the bottom. Of the HELD hands with the most room, or enough of it, the first
    start is the one whose muscles press the keys with the least effort; the next ones are the easiest that differ from those
    before.
    """
    m, rng = piano.model, np.random.default_rng(seed)
    first, notes = piano.first_places(), {p.note for p in piano.places}
    key_of, finger_of = finger_shapes(piano)
    collides = (m.geom_contype | m.geom_conaffinity) != 0
    playing = [g for g, finger in finger_of.items() if collides[g] and finger in {p.finger for p in piano.places}]
    others = [g for g, note in key_of.items() if collides[g] and note not in notes]
    address = {name: m.joint(name).qposadr[0] for name in JOINTS}
    middle = np.mean([abs(piano.spot(i)[0]) - (piano.places[i].finger - 3) * piano.keyboard.pitch for i in first])
    lift, spread, press = Performer.LIFT, piano.give(TO_THE_KEYS), piano.give(FROM_THE_FINGER)
    thumb = np.array([piano.places[i].finger == 1 for i in first])
    most = np.array([ASIDE[piano.keyboard.is_black(piano.places[i].note)] for i in first])
    seats, found = {}, []
    arm = m.jnt_qposadr[m.dof_jntid[piano.free[spread > 0]]]
    base = np.array([piano.spot(i) for i in first]) + [0, 0, lift]
    for along in (0.0, *ALONG):
        q, _ = piano.sit(key=piano.key_height + lift, reach=0.46, spread=float(middle + along))
        piano.look(q)
        seats[along] = q, piano.scratch.body("lunate_r").xmat.reshape(3, 3).copy()
    for _ in range(tries):
        q, turned = seats[(0.0, *ALONG)[rng.integers(3)]]
        q, pitch, roll = q.copy(), rng.uniform(*PITCH), rng.uniform(*ROLL)
        for name, span in JOINTS.items():
            q[address[name]] = rng.uniform(*span)
        aside, deeper = most * rng.uniform(-1, 1, len(first)), np.where(thumb, rng.uniform(*DEEPER), rng.uniform(*DEEPER))
        goal = base - np.column_stack([aside, deeper, np.zeros(len(first))])
        down = turned.T @ [np.sin(roll) * np.cos(pitch), -np.sin(pitch), np.cos(roll) * np.cos(pitch)]
        above = piano.reach(q, first, goal, spread, vertical={"r": down}, tolerance=1e-5)
        if above is None:
            continue
        pressed = piano.reach(above, first, goal - [0, 0, lift + piano.p["key_travel"]], press, tolerance=1e-5)
        if pressed is None:
            continue
        piano.look(pressed)
        found.append({"begin": above, "aside": aside.tolist(), "deeper": deeper.tolist(), "pressed": pressed, "room": room(piano, playing, others)})
    roomy = sorted(found, key=lambda f: -min(f["room"], ENOUGH))[:HELD]         # equals stay in the order they were drawn
    for start in roomy:
        start["effort"] = pressing(piano, start.pop("pressed"))
    chosen = []
    for start in sorted(roomy, key=lambda f: f["effort"]):
        if len(chosen) < count and all(np.abs(start["begin"][arm] - c["begin"][arm]).max() > APART for c in chosen):
            chosen.append(start)
    return chosen


def pressing(piano, q):
    """What it costs the right arm and hand to hold posture q with LOAD on every playing tip."""
    piano.look(q)
    press = {}
    for i in piano.first_places():
        shape = piano.model.geom(piano._tip_shape(piano.places[i].side, piano.places[i].finger))
        press[piano.model.body(shape.bodyid[0]).name] = piano.tip(i, piano.scratch), (0.0, 0.0, LOAD)
    held = piano.balance(q, press=press, effort=EVEN)
    arm = np.isin(piano.names, [piano.model.joint(j).name for j in piano.model.dof_jntid[right_arm(piano.model)]])
    left = held["residual_Nm"][arm[3:]]
    return float((held["activation"][own_muscles(piano.model)] ** 2).sum() + (left ** 2).sum() / EVEN)
