"""How near the thumb is to the other fingers: MuJoCo's search against learned distance fields (#377).

    python -B field.py plans DIR        plan every hand of `passing.py`, and keep the postures (6 minutes on 4 cores)
    python -B field.py shares           how much of the time of a plan goes into distances
    python -B field.py compare DIR      fit the fields to some of the hands, and measure them on others (45 minutes, needs torch). Keeps the networks in DIR

All methods get the same postures and answer the same question: for each finger the signed distance to the thumb, and how it
changes with the joints. Fields only look for room. Whether a performance counts is still judged by the shapes themselves.

The learned ones are small ones of our own after published ideas, not the authors' programs or weights:
  links     one polynomial per link and none for the joints, after Li et al. 2023 (RDF, arXiv 2307.00533)
  joints    a network from joint angles and a point to the distance of each link, after Koptev et al. 2023 (Neural JSDF)
  chain     the same with one head per link, each fed by the one before, after Chen et al. 2023 (RNDF, arXiv 2309.16085)
  pair      a network from the joint angles straight to the four distances, without points
"""
import hashlib
import inspect
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

import passing
from body_piano import BodyPiano, Place

CAPSULE, ELLIPSOID = int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
HELD_OUT = "G A B C D E F G"        # a passage that no field sees while it is fitted, by any hand
UNSEEN = (6, 7)                     # hands that no field sees, in any passage
LOOSE = 0.1                         # rad, by which postures of the plans are shaken for the fitting
WIDER = 0.05                        # share by which the joint ranges are widened for the random postures of the fitting
ROOM = 0.02                         # m around a link that its polynomials cover
SLOPES = 200                        # postures of each set on which slopes are measured
DEEP = 0.004                        # m of overlap beyond which "how deep" is no longer one number for all methods


# --- exact distances -----------------------------------------------------------------------------------------------------------

def segments(p, u, a, q, v, b):
    """Least distance between the segments p ± a u and q ± b v (unit vectors), and the places on both. All arrays of equal length."""
    w, uv = p - q, np.sum(u * v, -1)
    pu, qv = np.sum(w * u, -1), np.sum(w * v, -1)
    best = np.full(len(p), np.inf)
    s, t = np.zeros((2, len(p)))
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = (uv * qv - pu) / (1 - uv ** 2)
    for start in (np.clip(np.nan_to_num(inside), -a, a), -a, a):        # within both, or at an end of the first
        other = np.clip(qv + start * uv, -b, b)
        one = np.clip(other * uv - pu, -a, a)
        far = np.linalg.norm(w + one[:, None] * u - other[:, None] * v, axis=1)
        better = far < best
        best, s, t = np.where(better, far, best), np.where(better, one, s), np.where(better, other, t)
    return best, s, t


def to_ellipsoid(x, axes, rounds=80):
    """Signed distance from points x, seen by the ellipsoid, to its surface, and the nearest point there (Eberly's root)."""
    sign, y = np.where(x < 0, -1.0, 1.0), np.maximum(np.abs(x), 1e-12)          # just off the planes the nearest point is unique
    squares = np.broadcast_to(np.asarray(axes, float) ** 2, y.shape)
    low = -squares.min(-1) + 1e-12 * squares.min(-1)
    high = np.linalg.norm(np.sqrt(squares) * y, axis=-1)
    for _ in range(rounds):
        middle = (low + high) / 2
        above = np.sum(squares * (y / (middle[:, None] + squares)) ** 2, -1) > 1
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    near = squares * y / (((low + high) / 2)[:, None] + squares)
    inside = np.sum(y ** 2 / squares, -1) < 1
    return np.where(inside, -1, 1) * np.linalg.norm(near - y, axis=-1), sign * near


def capsule_ellipsoid(p, u, a, radius, centre, turn, axes, rounds=70):
    """Signed distance. A segment's distance to a convex shape has one lowest place, which is found by cutting in thirds."""
    def off(s):
        return to_ellipsoid(np.einsum("nji,nj->ni", turn, p + s[:, None] * u - centre), axes)[0]
    low, high = -a.copy(), a.copy()
    for _ in range(rounds):
        third = (high - low) / 3
        left = off(low + third) < off(high - third)
        low, high = np.where(left, low, low + third), np.where(left, high - third, high)
    return off((low + high) / 2) - radius


def ellipsoids(c1, R1, s1, c2, R2, s2, starts=200, rounds=40):
    """Signed distance of two ellipsoids: the widest gap between two parallel planes, over all their directions."""
    k = np.arange(starts) + 0.5                                                 # directions spread evenly
    z, turn = 1 - 2 * k / starts, np.pi * (1 + 5 ** 0.5) * k
    every = np.c_[np.sqrt(1 - z ** 2) * np.cos(turn), np.sqrt(1 - z ** 2) * np.sin(turn), z]
    A, B = (np.einsum("nij,j,nkj->nik", R, np.asarray(s) ** 2, R) for R, s in ((R1, s1), (R2, s2)))
    gap = lambda n: (np.sum((c2 - c1) * n, -1) - np.sqrt(np.einsum("ni,nij,nj->n", n, A, n)) - np.sqrt(np.einsum("ni,nij,nj->n", n, B, n)))
    first = np.stack([gap(np.broadcast_to(n, c1.shape)) for n in every])
    best = np.full(len(c1), -np.inf)
    for place in np.argsort(-first, axis=0)[:4]:
        n, pace = every[place], np.ones(len(c1))
        now = gap(n)
        for _ in range(rounds):
            hA, hB = (np.sqrt(np.einsum("ni,nij,nj->n", n, M, n))[:, None] for M in (A, B))
            An, Bn = np.einsum("nij,nj->ni", A, n), np.einsum("nij,nj->ni", B, n)
            slope = c2 - c1 - An / hA - Bn / hB
            bend = -(A / hA[..., None] - An[:, :, None] * An[:, None] / hA[..., None] ** 3 + B / hB[..., None] - Bn[:, :, None] * Bn[:, None] / hB[..., None] ** 3)
            flat = np.eye(3) - n[:, :, None] * n[:, None]
            H = flat @ bend @ flat - np.sum(slope * n, -1)[:, None, None] * flat
            values, vectors = np.linalg.eigh(H - n[:, :, None] * n[:, None])
            along = np.einsum("nji,nj->ni", vectors, np.einsum("nij,nj->ni", flat, slope))
            step = np.einsum("nij,nj->ni", vectors, along / np.maximum(np.abs(values), 1e-6))
            new = n + pace[:, None] * step
            new /= np.linalg.norm(new, axis=1, keepdims=True)
            then = gap(new)
            better = then >= now
            n, now, pace = np.where(better[:, None], new, n), np.where(better, then, now), np.where(better, np.minimum(2 * pace, 1), pace / 4)
        best = np.maximum(best, now)
    return best


class Hand:
    """The colliding shapes of the right thumb and fingers, and the four joints that move each against the palm."""

    def __init__(self, piano=None):
        self.piano = piano or BodyPiano((Place("r", 1, 72),))
        m = self.model = self.piano.model
        self.thumb, self.fingers = self.piano.digits["r"]
        self.data, self.palm = mujoco.MjData(m), m.body("lunate_r").id
        self.joints = [self._joints(shapes) for shapes in (self.thumb, *self.fingers)]
        self.all = np.concatenate(self.joints)                                  # thumb first, 20 in all
        self.at = m.jnt_qposadr[self.all]
        self.ranges = m.jnt_range[self.all]
        self.shapes = [*self.thumb, *sum(self.fingers, [])]

    def _joints(self, shapes):
        m, body, found = self.model, self.model.geom_bodyid[shapes[-1]], []
        while body != self.palm:
            found += range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body])
            body = m.body_parentid[body]
            if not body:
                raise ValueError("a finger does not hang on the palm")
        if len(found) != 4 or not (m.jnt_type[found] == mujoco.mjtJoint.mjJNT_HINGE).all():
            raise ValueError("expected four hinges to each finger")
        return np.array(found)

    def look(self, angles):
        """Places and turns of all shapes, seen from the palm: (postures, shapes, 3) and (postures, shapes, 3, 3)."""
        m, d = self.model, self.data
        places, turns = np.empty((len(angles), len(self.shapes), 3)), np.empty((len(angles), len(self.shapes), 3, 3))
        for k, q in enumerate(angles):
            d.qpos[self.at] = q
            mujoco.mj_kinematics(m, d)
            palm, middle = d.xmat[self.palm].reshape(3, 3), d.xpos[self.palm]
            places[k] = (d.geom_xpos[self.shapes] - middle) @ palm
            turns[k] = palm.T @ d.geom_xmat[self.shapes].reshape(-1, 3, 3)
        return places, turns

    def exact(self, angles):
        """Signed distance of the thumb to each finger, without MuJoCo's search: (postures, 4)."""
        places, turns = self.look(angles)
        where = {g: i for i, g in enumerate(self.shapes)}
        return np.stack([np.min([self._pair(places, turns, where[a], where[b]) for a in self.thumb for b in finger], axis=0)
                         for finger in self.fingers], axis=1)

    def _pair(self, places, turns, i, j):
        m, n = self.model, len(places)
        kinds, sizes = m.geom_type[self.shapes], m.geom_size[self.shapes]
        if kinds[i] == ELLIPSOID and kinds[j] == CAPSULE:
            i, j = j, i
        if kinds[i] == ELLIPSOID:
            return ellipsoids(places[:, i], turns[:, i], sizes[i], places[:, j], turns[:, j], sizes[j])
        long = np.full(n, sizes[i][1])
        if kinds[j] == CAPSULE:
            return segments(places[:, i], turns[:, i, :, 2], long, places[:, j], turns[:, j, :, 2], np.full(n, sizes[j][1]))[0] - sizes[i][0] - sizes[j][0]
        return capsule_ellipsoid(places[:, i], turns[:, i, :, 2], long, sizes[i][0], places[:, j], turns[:, j], sizes[j])

    def searched(self, angles):
        """The same by `mj_geomDistance`, as the plans use it."""
        m, d, out = self.model, self.data, np.empty((len(angles), 4))
        for k, q in enumerate(angles):
            d.qpos[self.at] = q
            mujoco.mj_kinematics(m, d)
            out[k] = [min(mujoco.mj_geomDistance(m, d, a, b, 0.2, None) for a in self.thumb for b in finger) for finger in self.fingers]
        return out


def slopes(measure, angles, step=1e-4):
    """d(distance)/d(angles) by differences: (postures, 4, 20)."""
    n, count = angles.shape
    moved = np.repeat(angles[None], 2 * count, 0)
    for j in range(count):
        moved[2 * j, :, j] += step
        moved[2 * j + 1, :, j] -= step
    found = measure(moved.reshape(-1, count)).reshape(2 * count, n, 4)
    return np.moveaxis((found[::2] - found[1::2]) / (2 * step), 0, 2)


# --- the postures --------------------------------------------------------------------------------------------------------------

def plan(case, draw, folder):
    """The plan of one hand of `passing.py` before and after `passing.guide`, every 10 ms, and what `guide` took."""
    class Planned(Exception):
        pass

    (name, ioi), kept, guide = passing.CASES[case], {}, passing.guide
    notes, rng = passing.PASSAGES[name], np.random.default_rng([draw, round(1000 * ioi)])
    shift = rng.uniform(-passing.SHIFT, passing.SHIFT, (2, len(passing.passage(notes)[0]))) * (draw > 0)

    def stop(performer, *args, **more):
        performer.guide, apart, performer.apart = None, performer.apart, None
        kept["first"], performer.apart = np.array(performer._path())[::passing.EVERY], apart
        began = time.process_time()
        kept["plan"] = np.array(guide(performer, *args, **more))[::passing.EVERY]
        at = Hand(performer.body).at
        kept.update({key: kept[key][:, at] for key in ("first", "plan")}, seconds=time.process_time() - began)
        raise Planned

    passing.guide = stop
    try:
        passing.play(notes, shift, ioi=ioi, asked=passing.first_asked(passing.wanted(len(notes), ioi)))
    except Planned:
        pass
    finally:
        passing.guide = guide
    np.savez_compressed(Path(folder) / f"{case:02}_{draw}.npz", revision=passing.REVISION, **kept)
    print(name, ioi, draw, round(kept["seconds"], 1), flush=True)


def plans(folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
        for wait in [pool.submit(plan, case, draw, folder) for draw in range(passing.DRAWS) for case in range(len(passing.CASES))
                     if not (Path(folder) / f"{case:02}_{draw}.npz").exists()]:
            wait.result()


def postures(folder):
    """What the plans hold: joint angles before and after `guide`, for the hands to fit and for those to measure on."""
    found = {"fit": [], "before": [], "after": []}
    for path in sorted(Path(folder).glob("??_?.npz")):
        case, draw = map(int, re.fullmatch(r"(\d+)_(\d+)", path.stem).groups())
        with np.load(path) as f:
            if str(f["revision"]) != passing.REVISION:
                raise ValueError(f"{path} was made by another version")
            if draw in UNSEEN or passing.CASES[case][0] == HELD_OUT:
                found["before"].append(f["first"])
                found["after"].append(f["plan"])
            else:
                found["fit"] += [f["first"], f["plan"]]
    return {name: np.concatenate(rows) for name, rows in found.items()}


def drawn(hand, plans, count, rng):
    """Postures to fit to: half of them near the plans, half anywhere in the joint ranges."""
    low, high = hand.ranges.T
    wide = WIDER * (high - low)
    near = plans[rng.integers(len(plans), size=count // 2)] + rng.normal(0, LOOSE, (count // 2, 20))
    return np.r_[near, rng.uniform(low - wide, high + wide, (count - count // 2, 20))]


# --- fields --------------------------------------------------------------------------------------------------------------------

def surface(hand, along=15, around=120):
    """Points for the thumb: (shape, its own coordinates, m to take off). A capsule is the line within it and its radius."""
    out = []
    for i, g in enumerate(hand.thumb):
        size = hand.model.geom_size[g]
        if hand.model.geom_type[g] == CAPSULE:
            line = np.linspace(-size[1], size[1], along)
            out.append((i, np.c_[0 * line, 0 * line, line], size[0]))
        else:
            k = np.arange(around) + 0.5
            z, turn = 1 - 2 * k / around, np.pi * (1 + 5 ** 0.5) * k
            out.append((i, np.c_[np.sqrt(1 - z ** 2) * np.cos(turn), np.sqrt(1 - z ** 2) * np.sin(turn), z] * size, 0.0))
    return out


def to_link(hand, g, x):
    """Exact signed distance from points x, seen by shape g, to it."""
    size = hand.model.geom_size[g]
    if hand.model.geom_type[g] == ELLIPSOID:
        return to_ellipsoid(x, size)[0]
    return np.linalg.norm(x - np.clip(x[:, 2:], -size[1], size[1]) * [0, 0, 1], axis=1) - size[0]


def bernstein(t, order):
    """The polynomials of a degree at t in 0..1: (points, order + 1)."""
    from scipy.special import comb
    k = np.arange(order + 1)
    return comb(order, k) * t[:, None] ** k * (1 - t[:, None]) ** (order - k)


class Links:
    """A distance field of each finger link: products of polynomials in its own box, least squares."""

    def __init__(self, hand, order, rng, count=40_000):
        self.hand, self.order, self.weights, self.half = hand, order, {}, {}
        for g in sum(hand.fingers, []):
            size, kind = hand.model.geom_size[g], hand.model.geom_type[g]
            half = (np.array([size[0], size[0], size[0] + size[1]]) if kind == CAPSULE else size) + ROOM
            x = rng.uniform(-half, half, (count, 3))
            A = self._products(x / half)
            self.half[g] = half
            self.weights[g] = np.linalg.solve(A.T @ A + 1e-9 * count * np.eye(A.shape[1]), A.T @ to_link(hand, g, x))

    def _products(self, x):
        a, b, c = (bernstein((side + 1) / 2, self.order) for side in x.T)
        return np.einsum("ni,nj,nk->nijk", a, b, c, optimize=True).reshape(len(x), -1)

    def __call__(self, g, x):
        """Outside the box: the value at its edge and the way there, as Li et al. do."""
        half = self.half[g]
        edge = np.clip(x, -half, half)
        a, b, c = (bernstein((side + 1) / 2, self.order) for side in (edge / half).T)
        weights = self.weights[g].reshape((self.order + 1,) * 3)
        value = np.einsum("nk,nk->n", np.einsum("nj,njk->nk", b, np.einsum("ni,ijk->njk", a, weights, optimize=True), optimize=True), c)
        return value + np.linalg.norm(x - edge, axis=1)


def by_points(hand, field, angles):
    """Distances of the thumb by its points in the field of each finger link."""
    places, turns = hand.look(angles)
    out, count = np.full((len(angles), 4), np.inf), len(hand.thumb)
    for i, own, less in surface(hand):
        x = places[:, i, None] + own @ np.swapaxes(turns[:, i], 1, 2)
        for f, finger in enumerate(hand.fingers):
            for g in finger:
                j = hand.shapes.index(g)
                seen = (x - places[:, j, None]) @ turns[:, j]
                out[:, f] = np.minimum(out[:, f], field(g, seen.reshape(-1, 3)).reshape(len(angles), -1).min(1) - less)
    return out


def network(kind, wide, torch):
    """joints: 7 numbers to 4 links. chain: the same, link by link. pair: 8 numbers to one distance."""
    nn = torch.nn
    layers = lambda size, count: [x for i in range(count) for x in (nn.Linear(size if i == 0 else wide, wide), nn.SiLU())]
    if kind == "pair":
        return nn.Sequential(*layers(8, 4), nn.Linear(wide, 1))
    if kind == "joints":
        return nn.Sequential(*layers(7, 4), nn.Linear(wide, 4))

    class Chain(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(*layers(7, 2))
            self.links = nn.ModuleList(nn.Sequential(*layers(wide if i == 0 else 2 * wide, 1)) for i in range(4))
            self.ends = nn.ModuleList(nn.Linear(wide, 1) for _ in range(4))

        def forward(self, x):
            seen, before, out = self.trunk(x), None, []
            for link, end in zip(self.links, self.ends):
                before = link(seen if before is None else torch.cat([seen, before], 1))
                out.append(end(before))
            return torch.cat(out, 1)

    return Chain()


POINT, FAR = 0.05, 0.03             # m, by which places and distances are divided for the networks


def fit(kind, finger, plans, seconds, wide, seed=0):
    """One network for one finger, for `seconds` of one core. Returns its weights and how many steps it took."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng, hand = np.random.default_rng([seed, finger]), Hand()
    low, high = hand.ranges.T
    own = np.r_[0:4, 4 + 4 * finger:8 + 4 * finger]
    scaled = lambda angles: torch.tensor((2 * (angles - low) / (high - low) - 1)[:, own], dtype=torch.float32)
    net, size, angles = network(kind, wide, torch), 4096, drawn(hand, plans, 400_000 if kind == "pair" else 40_000, rng)
    if kind == "pair":
        inputs, wanted = scaled(angles), torch.tensor(hand.searched(angles)[:, finger], dtype=torch.float32)[:, None]
    else:
        places, turns = hand.look(angles)
        links = [hand.shapes.index(g) for g in hand.fingers[finger]]
        inputs = scaled(angles)[:, 4:]
        # Points: a quarter where the thumb is, the rest close around the links.
        count = 40                                                      # for each posture
        x, i = np.empty((len(angles), count, 3)), len(hand.thumb)
        for c in range(count):
            if c % 4 == 0:
                g = c // 4 % i
                x[:, c] = places[:, g] + np.einsum("nij,nj->ni", turns[:, g], rng.uniform(-1, 1, (len(angles), 3)) * [0.008, 0.008, 0.02])
            else:
                g = links[c % 4 if c % 8 < 4 else 0]
                half = hand.model.geom_size[hand.shapes[g]]
                box = (np.array([half[0], half[0], half[0] + half[1]]) if half[2] == 0 else half) + 0.01
                x[:, c] = places[:, g] + np.einsum("nij,nj->ni", turns[:, g], rng.uniform(-box, box, (len(angles), 3)))
        wanted = np.stack([to_link(hand, hand.shapes[g], ((x - places[:, g, None]) @ turns[:, g]).reshape(-1, 3)).reshape(len(angles), count) for g in links], 2)
        x, wanted = (torch.tensor(v, dtype=torch.float32) for v in (x / POINT, wanted))
    best, began, steps = torch.optim.Adam(net.parameters(), 2e-3), time.process_time(), 0
    while (share := (time.process_time() - began) / seconds) < 1:
        best.param_groups[0]["lr"] = 1e-3 * (1 + np.cos(np.pi * share)) + 1e-6
        rows = torch.randint(len(inputs), (size,))
        if kind == "pair":
            given, goal = inputs[rows], wanted[rows]
        else:
            c = torch.randint(x.shape[1], (size,))
            given, goal = torch.cat([inputs[rows], x[rows, c]], 1), wanted[rows, c]
        # Near the surface counts most.
        loss = (((net(given) - goal / FAR) * FAR / (0.003 + goal.abs())) ** 2).mean()
        best.zero_grad()
        loss.backward()
        best.step()
        steps += 1
    return {k: v.numpy() for k, v in net.state_dict().items()}, steps


class Networks:
    def __init__(self, hand, kind, weights, wide):
        import torch
        self.torch, self.hand, self.kind, self.nets = torch, hand, kind, []
        for w in weights:
            net = network(kind, wide, torch).double()
            net.load_state_dict({k: torch.tensor(v) for k, v in w.items()})
            self.nets.append(net.eval())
        self.size = sum(v.size for w in weights for v in w.values())

    def __call__(self, angles, single=False):
        torch, hand = self.torch, self.hand
        kind = torch.float32 if single else torch.float64
        low, high = hand.ranges.T
        scaled = torch.tensor(2 * (angles - low) / (high - low) - 1, dtype=kind)
        with torch.no_grad():
            if self.kind == "pair":
                return FAR * np.stack([net(scaled[:, np.r_[0:4, 4 + 4 * f:8 + 4 * f]])[:, 0].numpy() for f, net in enumerate(self.nets)], 1)
            places, turns = hand.look(angles)
            points = [(places[:, i, None] + own @ np.swapaxes(turns[:, i], 1, 2), less) for i, own, less in surface(hand)]
            less = torch.tensor(np.concatenate([np.full(x.shape[1], r) for x, r in points]), dtype=kind)
            x = torch.tensor(np.concatenate([x for x, _ in points], 1) / POINT, dtype=kind)
            out = []
            for f, net in enumerate(self.nets):
                own = scaled[:, None, 4 + 4 * f:8 + 4 * f].expand(-1, x.shape[1], -1)
                near = net(torch.cat([own, x], 2).reshape(-1, 7)).reshape(len(angles), x.shape[1], 4).amin(2)
                out.append((FAR * near - less).amin(1).numpy())
            return np.stack(out, 1)


# --- the comparison ------------------------------------------------------------------------------------------------------------

def by_parts(measure, angles, size=300):
    return np.concatenate([measure(angles[a:a + size]) for a in range(0, len(angles), size)])


def sampled_first(angles, count, rng):
    """The same postures, each once, with a random `count` of them in front. Slopes are measured on those only."""
    order = rng.permutation(len(angles))
    return np.r_[angles[order[:count]], angles[np.sort(order[count:])]]


def judged(found, true, turned=None, wanted=None):
    """Errors in mm. missed: touches that are taken for room. invented: room that is taken for a touch.

    Raises if anything is not a finite number: nan is neither below nor above zero, so such a field would seem to miss nothing."""
    for name, one, other in (("distances", found, true), ("slopes", turned, wanted)):
        if one is None and other is None:
            continue
        if one is None or other is None or np.shape(one) != np.shape(other):
            raise ValueError(f"{name}: expected one for each true one")
        if not (np.isfinite(one).all() and np.isfinite(other).all()):
            raise ValueError(f"{name}: not all are finite")
    kept = (true > -DEEP) & (true < 0.02)
    near = np.abs(true) < 0.005
    off = 1000 * np.abs(found - true)
    spread = lambda x: [float(f"{v:.3g}") for v in (*np.percentile(x, [50, 95, 99]), x.max())] if len(x) else None
    row = {"pairs": int(kept.sum()), "error_mm": spread(off[kept]), "near_pairs": int(near.sum()), "near_error_mm": spread(off[near]),
           "touching": int((true < 0).sum()), "missed": int(((true < 0) & (found >= 0)).sum()), "apart": int((true >= 0).sum()),
           "invented": int(((true >= 0) & (found < 0)).sum()),
           "taken_for_planned_room": int(((true < passing.APART - passing.TIGHT) & (found >= passing.APART)).sum())}
    if turned is not None:
        size = np.linalg.norm(wanted, axis=2)
        use = kept[: len(wanted)] & (size > 1e-6)
        row["slope_error_share"] = spread((np.linalg.norm(turned - wanted, axis=2) / np.maximum(size, 1e-9))[use])
    return row


KINDS, SEED = ("joints", "chain", "pair"), 0


def digest(arrays):
    """SHA-256 of named arrays: names, types, shapes and contents."""
    whole = hashlib.sha256()
    for name in sorted(arrays):
        x = np.ascontiguousarray(arrays[name])
        whole.update(f"{name} {x.dtype.str} {x.shape}\n".encode())
        whole.update(x.tobytes())
    return whole.hexdigest()


def conditions(plans, seconds, wide):
    """All that the networks depend on, but for the speed of the computer: they are fitted for a time, not for a number of steps."""
    import torch
    code = "".join(inspect.getsource(part) for part in (fit, network, drawn, Hand, to_link, to_ellipsoid))
    numbers = {name: globals()[name] for name in ("LOOSE", "WIDER", "POINT", "FAR", "CAPSULE", "ELLIPSOID")}
    return {"postures_sha256": digest({"fit": plans}), "code_sha256": hashlib.sha256((code + json.dumps(numbers)).encode()).hexdigest(),
            "model_revision": passing.REVISION, "kinds": list(KINDS), "seed": SEED, "seconds": seconds, "width": wide,
            "torch": torch.__version__, "numpy": np.__version__, "mujoco": mujoco.__version__}


def fitted(folder, plans, seconds, wide):
    """The networks, from DIR if they are there: ({kind: [weights of each finger]}, {kind: [steps]}, how they were made).

    Refuses networks that were made in another way than they would be now, or that changed since."""
    path, now = Path(folder) / f"networks_{seconds}_{wide}.npz", conditions(plans, seconds, wide)
    if not path.exists():
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", os.cpu_count()))) as pool:
            jobs = {(kind, f): pool.submit(fit, kind, f, plans, seconds, wide, SEED) for kind in KINDS for f in range(4)}
            done = {key: job.result() for key, job in jobs.items()}
        arrays = {f"{kind}/{f}/{name}": np.asarray(x) for (kind, f), (weights, steps) in done.items() for name, x in {**weights, "steps": steps}.items()}
        np.savez(path, made=json.dumps({**now, "weights_sha256": digest(arrays)}), **arrays)
    with np.load(path) as saved:
        made = json.loads(str(saved["made"])) if "made" in saved.files else {}
        arrays = {name: saved[name] for name in saved.files if name != "made"}
    if other := sorted(name for name in now if made.get(name) != now[name]):
        raise ValueError(f"{path} was made with other {', '.join(other)}. Move it away to fit anew")
    if made.get("weights_sha256") != digest(arrays):
        raise ValueError(f"{path}: the weights are not those that were kept")
    each = {kind: [{name.split("/")[2]: x for name, x in arrays.items() if name.startswith(f"{kind}/{f}/")} for f in range(4)] for kind in KINDS}
    steps = {kind: [int(w.pop("steps")) for w in rows] for kind, rows in each.items()}
    return each, steps, made


def write(result, out):
    """One line for each set of postures of each method."""
    text = json.dumps({**result, "methods": "HERE"}, indent=1)
    methods = ",\n".join(f'  {json.dumps(name)}: {{\n' + ",\n".join(f"   {json.dumps(k)}: {json.dumps(v)}" for k, v in row.items()) + "\n  }"
                         for name, row in result["methods"].items())
    Path(out).write_text(text.replace('"HERE"', "{\n" + methods + "\n }") + "\n", encoding="utf-8")


def compare(folder, out="reference/field.json", seconds=600, wide=128):
    seconds, wide = int(seconds), int(wide)
    hand, sets, rng = Hand(), postures(folder), np.random.default_rng(1)
    low, high = hand.ranges.T
    tests = {"plans": sets["after"][::3], "before": sets["before"][::3], "anywhere": rng.uniform(low, high, (3000, 20))}
    weights, steps, stamp = fitted(folder, sets["fit"], seconds, wide)
    networks = {kind: (Networks(hand, kind, weights[kind], wide), steps[kind]) for kind in KINDS}
    import torch
    torch.set_num_threads(1)
    links = {order: Links(hand, order - 1, rng) for order in (8, 12)}
    exact = lambda g, x: to_link(hand, g, x)
    methods = {"search": (hand.searched, 0),
               "exact links, points": (lambda q: by_points(hand, exact, q), 0),
               **{f"links {n}": (lambda q, field=field: by_points(hand, field, q), 16 * n ** 3) for n, field in links.items()},
               **{kind: (net, net.size) for kind, (net, _) in networks.items()}}
    methods = {name: (partial(by_parts, measure), numbers) for name, (measure, numbers) in methods.items()}
    tests = {name: sampled_first(q, SLOPES, rng) for name, q in tests.items()}
    few = {name: q[:SLOPES] for name, q in tests.items()}
    true = {name: hand.exact(q) for name, q in tests.items()}
    steep = {name: slopes(hand.searched, q) for name, q in few.items()}       # `exact` gives the same (see the test) and takes 300 times as long
    rows = {}
    for method, (measure, numbers) in methods.items():
        batch, took = tests["plans"][:300], []
        for _ in range(5):
            began = time.perf_counter()
            measure(batch)
            took.append((time.perf_counter() - began) / len(batch) * 1e6)
        rows[method] = {"numbers": numbers, "us_per_posture": round(min(took), 1),
                        **{name: judged(measure(q), true[name], slopes(measure, few[name]), steep[name]) for name, q in tests.items()}}
        print(method, json.dumps(rows[method]), flush=True)
    result = {"revision": passing.REVISION, "fitting": stamp, "steps": steps,
              "fitted_on": len(sets["fit"]), "tested_on": {name: len(q) for name, q in tests.items()}, "methods": rows}
    write(result, out)


def shares(case=6):
    """What part of the time of `passing.guide` goes into distances, for one hand: s of each, and how often it is called.

    `crowded` holds the distances asked for by the plan and all that is done with them, and the other two are the check at the end."""
    spent, real, guide = {}, mujoco.mj_geomDistance, passing.guide

    def watched(name, f):
        spent[name] = [0.0, 0]

        def run(*args, **more):
            began = time.perf_counter()
            try:
                return f(*args, **more)
            finally:
                spent[name][0] += time.perf_counter() - began
                spent[name][1] += 1
        return run

    crowded, nearest = BodyPiano.crowded, passing.nearest
    performer = {}

    def keep(p, *args, **more):
        performer.update(p=p, args=args, more=more)
        raise StopIteration

    (name, ioi), passing.guide = passing.CASES[case], keep
    notes = passing.PASSAGES[name]
    try:
        passing.play(notes, ioi=ioi, asked=passing.first_asked(passing.wanted(len(notes), ioi)))
    except StopIteration:
        pass
    finally:
        passing.guide = guide
    try:
        mujoco.mj_geomDistance, BodyPiano.crowded, passing.nearest = (watched("mj_geomDistance", real), watched("crowded", crowded), watched("nearest", nearest))
        watched("guide", guide)(performer["p"], *performer["args"], **performer["more"])
    finally:
        mujoco.mj_geomDistance, BodyPiano.crowded, passing.nearest = real, crowded, nearest
    print(json.dumps({"passage": name, "ioi": ioi, **{k: [round(v[0], 2), v[1]] for k, v in spent.items()}}))


if __name__ == "__main__":
    {"plans": plans, "compare": compare, "shares": shares}[sys.argv[1]](*sys.argv[2:])
