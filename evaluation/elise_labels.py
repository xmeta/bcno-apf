"""Infer which finger pressed each key from FürElise fingertip positions.

Reads the compact private copy: `tips` (frames, hands, fingers, xyz) in 0.1 mm,
`valid` (frames, hands) and `keys`, the pressed keys as packed bits. The labels
are inferred from motion. They are not human annotations.
"""
import numpy as np

from elise_contact import assign

KEYS = 88
WINDOW = 3  # frames from the onset over which the median is taken, while the key is down
REACH = 200  # 0.1 mm: beyond this a finger cannot be the one on the key
ABSTAIN = 200
DIP = 150  # 0.1 mm a tip may sink below the resting surface at no cost
LIMIT = 100000  # 0.1 mm: 10 m, far outside any keyboard


def check(tips, valid, down, bounds):
    """Refuse malformed input instead of inferring labels from it."""
    frames = len(tips)
    if not frames or not frames == len(valid) == len(down):
        raise ValueError("motion and keys are empty or differ in length")
    if tips.shape != (frames, 2, 5, 3) or tips.dtype != np.int16:
        raise ValueError("invalid fingertips")
    if valid.shape != (frames, 2) or valid.dtype != bool:
        raise ValueError("invalid validity mask")
    if down.shape != (frames, KEYS) or down.dtype != bool:
        raise ValueError("invalid pressed keys")
    if bounds.shape != (KEYS, 5) or not (np.abs(bounds) <= LIMIT).all():
        raise ValueError("invalid key bounds")
    x0, x1, y0, y1, _ = bounds.T
    if not ((x0 < x1) & (y0 < y1)).all() or not (np.diff(y0 + y1) > 0).all():
        raise ValueError("key bounds are degenerate or out of order")


def onsets(down):
    """(frame, key) of every press, in time order.

    A key already down in the first frame has no visible onset and is left out.
    Nor can a key struck again within one frame be seen here.
    """
    return np.argwhere(down[1:] & ~down[:-1]) + (1, 0)


def distances(tips, valid, bounds, down, frame, key, window=WINDOW):
    """Distance in 0.1 mm of all ten fingertips from the key, or None.

    The median over `window` frames from this one; frames after the key is up do
    not count. A pressed key sinks, so a tip may lie up to DIP below
    the resting surface.
    """
    end = frame + 1
    while end < min(frame + window, len(down)) and down[end, key]:
        end += 1
    x0, x1, y0, y1, top = bounds[key]
    x, y, z = np.moveaxis(tips[frame:end].astype(float), -1, 0)
    away = np.sqrt(
        np.maximum(np.maximum(x0 - x, x - x1), 0) ** 2
        + np.maximum(np.maximum(y0 - y, y - y1), 0) ** 2
        + np.maximum(np.maximum(z - top, top - DIP - z), 0) ** 2
    )
    row = []
    for hand in range(2):
        seen = valid[frame:end, hand]
        for finger in range(5):
            cost = int(round(float(np.median(away[seen, hand, finger])))) if seen.any() else None
            row.append(cost if cost is not None and cost <= REACH else None)
    return row


def label(tips, valid, down, bounds):
    """One dict per press: frame, key, finger (0-9, left thumb first) or None,
    its distance, and the gap: how much worse the best other answer is. The gap
    compares costs. It is not a probability.

    Keys struck in the same frame get different fingers. A finger stays on its
    key while the key is down and the finger is seen within REACH of it, or is
    not seen, and takes no other key. Once it is seen farther away it is free:
    the player has changed fingers or slid off, and who took the key over is not
    inferred. `unknown` counts the other keys that are down with no known finger:
    each may occupy a finger that this label was free to use.
    Keys struck in the same frame and left unlabelled are not in that count.
    """
    bounds = np.asarray(bounds, float)
    check(tips, valid, down, bounds)
    presses = {}
    for frame, key in onsets(down).tolist():
        presses.setdefault(frame, []).append(key)
    held = {}  # key: finger
    found = []
    previous = 0
    for frame, keys in presses.items():
        for key, finger in list(held.items()):
            if not down[previous:frame + 1, key].all():
                del held[key]
            elif valid[frame, finger // 5]:
                if distances(tips, valid, bounds, down, frame, key, 1)[finger] is None:
                    del held[key]
        taken = set(held.values())
        unknown = int(down[frame].sum()) - len(keys) - len(held)
        rows = [
            [None if f in taken else cost for f, cost in enumerate(
                distances(tips, valid, bounds, down, frame, key))]
            for key in keys
        ]
        total, path = assign(rows, ABSTAIN)
        for at, (key, finger) in enumerate(zip(keys, path)):
            gap = None
            if finger is not None:
                without = [list(row) for row in rows]
                without[at][finger] = None
                gap = assign(without, ABSTAIN)[0] - total
                held[key] = finger
            found.append({
                "frame": frame, "key": key, "finger": finger,
                "distance": None if finger is None else rows[at][finger],
                "gap": gap, "unknown": unknown,
            })
        previous = frame
    return found


def load(path):
    """Tips, validity and pressed keys of one compact file."""
    with np.load(path, allow_pickle=False) as data:
        packed = data["keys"]
        if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != KEYS // 8:
            raise ValueError("invalid packed keys")
        # numpy.packbits order: the lowest key is the highest bit of the first byte.
        return data["tips"], data["valid"], np.unpackbits(packed, axis=1).astype(bool)
