"""Joint angles of the 21 SKY-Piano hand markers, their usual range, and a hand kept inside it.

    python evaluation/hand_limits.py CACHE limits.json      # ranges from the training recordings

A predicted hand is a set of points. Nothing in the points stops a finger from bending
backwards or a bone from changing length, which looks dislocated. `angles` reads each finger
as a base and three bones: how far the first bone points down and sideways from the palm, and how
far each further bone bends. The range of every angle and the lengths come from observed
markers of pianists playing (file of motion_model.py's cache). `outside` tells which
frames leave the range by more than SLACK. `project` builds the hand again from clamped angles
and fixed lengths, and lets fingers that hold a key reach it again within the same ranges.

These are ranges seen while a few pianists played (`players` in the file: only recordings with all 21
markers count, 3 people of the training part), not medical limits, and markers sit on the skin.
A pose inside them can still be uncomfortable; one outside them is not proven impossible.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SLACK = np.radians(5)
TIPS = (4, 8, 12, 16, 20)
LOW, HIGH = .1, 99.9  # percentiles
NAMES = ("down", "side", "bend", "tip bend")
PALM = (0, 1, 5, 9, 13, 17)


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def palm(hand, side):
    """Axes of the palm: forward, towards the little finger, and out of the back of the hand.

    hand is (..., 21, 3); side is 0 for the left hand and 1 for the right one.
    """
    knuckles = hand[..., (5, 9, 13, 17), :]
    forward = unit(knuckles.mean(-2) - hand[..., 0, :])
    across = knuckles[..., 3, :] - knuckles[..., 0, :]
    across = unit(across - (across*forward).sum(-1, keepdims=True)*forward)
    back = np.cross(forward, across)*(-1 if side else 1)
    return np.stack([forward, across, back], -2)


def chains(hand):
    return hand[..., 1:, :].reshape(*hand.shape[:-2], 5, 4, 3)


def hinge(first, axes, finger):
    """Axis about which the further bones bend. The thumb bends across the palm, the others down."""
    forward, across, back = (axes[..., i, :] for i in range(3))
    about = back if finger == 0 else across
    about = unit(about - (about*first).sum(-1, keepdims=True)*first)
    # Positive bending turns the bone down (fingers) or towards the little finger (thumb).
    turned = np.cross(about, first)
    goal = across if finger == 0 else -back
    return about*np.where((turned*goal).sum(-1, keepdims=True) < 0, -1, 1)


def angles(hand, side):
    """Angles (..., 5, 4) in radians, see NAMES, and bone lengths (..., 5, 3)."""
    axes, chain = palm(hand, side), chains(hand)
    bones = np.diff(chain, axis=-2)
    result = []
    for f in range(5):
        d = unit(bones[..., f, :, :])
        first = d[..., 0, :]
        forward, across, back = ((first*axes[..., i, :]).sum(-1) for i in range(3))
        about = hinge(first, axes, f)
        bend = [np.arctan2((np.cross(d[..., k, :], d[..., k + 1, :])*about).sum(-1),
                           (d[..., k, :]*d[..., k + 1, :]).sum(-1)) for k in (0, 1)]
        result.append(np.stack([np.arctan2(-back, forward),
                                np.arcsin(across.clip(-1, 1)), *bend], -1))
    return np.stack(result, -2), np.linalg.norm(bones, axis=-1)


def turn(v, about, angle):
    c, s = np.cos(angle)[..., None], np.sin(angle)[..., None]
    return v*c + np.cross(about, v)*s


def build(base, axes, angle, length, finger):
    """The four points of one finger from its angles (..., 4)."""
    down, side, bend, tip = np.moveaxis(angle, -1, 0)
    forward, across, back = (axes[..., i, :] for i in range(3))
    first = unit((np.cos(down)*np.cos(side))[..., None]*forward + np.sin(side)[..., None]*across
                 - (np.sin(down)*np.cos(side))[..., None]*back)
    about = hinge(first, axes, finger)
    second = turn(first, about, bend)
    third = turn(second, about, tip)
    steps = np.stack([np.zeros_like(first), first*length[..., 0, None], second*length[..., 1, None],
                      third*length[..., 2, None]], -2)
    return base[..., None, :] + np.cumsum(steps, -2)


def spans(hand):
    """Distances from the wrist to the five bases, and between neighbouring bases."""
    points = hand[..., PALM, :]
    return np.concatenate([np.linalg.norm(points[..., 1:, :] - points[..., :1, :], axis=-1),
                           np.linalg.norm(np.diff(points[..., 1:, :], axis=-2), axis=-1)], -1)


def fitted(points, template):
    """The template turned and moved onto the points, both (..., n, 3): the palm as one solid."""
    middle, own = points.mean(-2, keepdims=True), template.mean(-2, keepdims=True)
    u, _, v = np.linalg.svd(np.swapaxes(template - own, -1, -2)@(points - middle))
    flip = np.ones(points.shape[:-2] + (3,))
    flip[..., 2] = np.sign(np.linalg.det(u@v))
    return (template - own)@((u*flip[..., None, :])@v) + middle


def lengths(hand, limits, side):
    """Bone lengths (time, 5, 3) and palm spans (time, 9) against those of the usual hand."""
    return (angles(hand, side)[1]/np.array(limits["length"])[side],
            spans(hand)/spans(np.array(limits["palm"][side])))


def size(hand, side, limits):
    """How much larger than the usual hand this one is: one number for a sequence."""
    ratio = [np.median(v, 0).ravel() for v in lengths(hand, limits, side)]
    return float(np.clip(np.median(np.concatenate(ratio)), .75, 1.33))


def outside(hand, side, limits):
    """Per frame, the five fingers and the palm: whether something is not as in a whole hand.

    hand is one sequence of one person, (time, 21, 3). A finger is outside if an angle leaves its
    range, or if a bone is not as long as it is in the rest of the sequence (15%; palm 25%). Hands
    differ in size, so against the usual hand only proportions far off (50%) count.
    """
    angle, _ = angles(hand, side)
    low, high = (np.array(limits[k])[side] for k in ("low", "high"))
    fingers = ((angle < low - SLACK) | (angle > high + SLACK)).any(-1)
    found = []
    for ratio, much in zip(lengths(hand, limits, side), (.15, .25)):
        own = np.median(ratio, 0)
        found.append((np.abs(ratio/own - 1) > much) | (np.abs(own/size(hand, side, limits) - 1) > .5))
    return np.concatenate([fingers | found[0].any(-1), found[1].any(-1)[..., None]], -1)


def project(hand, side, limits, goal=None, scale=None, rounds=12):
    """The nearest hand inside the ranges, with the bone lengths of the limits times scale.

    Without scale the hand keeps the size it has in the sequence.

    goal is (time, 5, 3) with the place a fingertip must hold, nan where it is free; by default
    every fingertip keeps the place it has, as far as the ranges allow.
    Returns the hand and the distance (time, 5) left to each goal.
    """
    hand = hand.astype(float).copy()
    if scale is None:
        scale = size(hand, side, limits)
    if goal is None:
        goal = hand[:, TIPS, :].copy()
    low, high, usual = (np.array(limits[k])[side] for k in ("low", "high", "length"))
    usual = usual*scale
    angle, _ = angles(hand, side)
    hand[:, PALM] = fitted(hand[:, PALM], np.array(limits["palm"][side])[list(PALM)]*scale)
    angle = np.clip(angle, low, high)
    axes, chain = palm(hand, side), chains(hand)
    left = np.full(hand.shape[:-2] + (5,), np.nan)
    for f in range(5):
        base, a = chain[..., f, 0, :], angle[..., f, :]
        length = np.broadcast_to(usual[f], a.shape[:-1] + (3,))
        want = goal[:, f]
        busy = np.isfinite(want).all(-1)
        if busy.any():
            ax, b, w, n = axes[busy], base[busy], want[busy], length[busy]
            now, start = a[busy], a[busy]
            for _ in range(rounds):  # damped Gauss-Newton with numerical slopes
                tip = build(b, ax, now, n, f)[:, 3]
                slope = np.stack([(build(b, ax, now + 1e-4*np.eye(4)[k], n, f)[:, 3] - tip)/1e-4
                                  for k in range(4)], -1)
                square = slope.transpose(0, 2, 1)@slope + 60*np.eye(4)
                step = np.linalg.solve(square, (slope.transpose(0, 2, 1)@(w - tip)[..., None]
                                                + 6*(start - now)[..., None]))[..., 0]
                now = np.clip(now + step.clip(-.3, .3), low[f], high[f])
            a = a.copy()
            a[busy] = now
        points = build(base, axes, a, length, f)
        hand[..., 1 + 4*f:5 + 4*f, :] = points
        left[:, f] = np.linalg.norm(points[:, 3] - goal[:, f], axis=-1)
    return hand, left


def learn(paths):
    """Ranges from converted SKY-Piano recordings; the caller chooses those for training."""
    found, bones, palms, players = [[], []], [[], []], [[], []], set()
    for path in paths:
        with np.load(path) as z:
            about, y = json.loads(str(z["about"])), z["y"]
        for side in (0, 1):
            hand = y[:, side*21:side*21 + 21]
            hand = hand[np.isfinite(hand).all((1, 2))]
            if len(hand) > 30:
                a, n = angles(hand, side)
                found[side].append(a)
                bones[side].append(np.median(n, 0))
                players.add(about.get("player"))
                # The usual palm of this recording, seen from its own wrist and axes. The axes of the
                # right hand are left-handed, so one is turned back to keep a palm that can exist.
                shape = np.zeros((21, 3))
                shape[list(PALM)] = ((hand[:, PALM] - hand[:, :1])@np.swapaxes(palm(hand, side), 1, 2)).mean(0)
                shape[:, 2] *= -1 if side else 1
                palms[side].append(shape)
    if not all(found):
        raise ValueError("no training recording with whole hands")
    joined = [np.concatenate(v) for v in found]
    return dict(low=[np.percentile(v, LOW, 0).tolist() for v in joined],
                high=[np.percentile(v, HIGH, 0).tolist() for v in joined],
                length=[np.median(v, 0).tolist() for v in bones],
                palm=[np.median(v, 0).tolist() for v in palms],
                frames=[len(v) for v in joined], players=len(players))


def main():
    import motion_model
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    options = p.parse_args()
    limits = learn([path for path, about in motion_model.recordings(options.cache)
                    if (about["kind"], about["split"]) == ("sky", "train")])
    options.out.write_text(json.dumps(limits, indent=1))
    for side, name in enumerate(("left", "right")):
        print(name, limits["frames"][side], "frames,", limits["players"], "players")
        for f in range(5):
            print(f"  finger {f + 1}: " + ", ".join(
                f"{n} {np.degrees(limits['low'][side][f][i]):.0f} to {np.degrees(limits['high'][side][f][i]):.0f}"
                for i, n in enumerate(NAMES)))


if __name__ == "__main__":
    main()
