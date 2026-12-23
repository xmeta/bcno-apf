"""Infer which finger pressed each key from FürElise fingertip positions.

Reads the compact private copy: `tips` (frames, hands, fingers, xyz) in 0.1 mm,
`valid` (frames, hands) and `keys`, the pressed keys as packed bits. The labels
are inferred from motion. They are not human annotations.
"""
import numpy as np

from elise_contact import assign

FPS = 60000 / 1001
FRAMES = (0, 1, 2)  # offsets from the onset, over which the median is taken
REACH = 200  # 0.1 mm: beyond this a finger cannot be the one on the key
ABSTAIN = 200


def onsets(down):
    """(frame, key) of every press, in time order. `down` is (frames, 88)."""
    before = np.vstack([np.zeros((1, down.shape[1]), bool), down[:-1]])
    return np.argwhere(down & ~before)


def distances(tips, valid, bounds, frame, keys):
    """Distance in 0.1 mm of all ten fingertips from each key, or None.

    A pressed key sinks, so a tip below the resting surface counts as touching it.
    """
    frames = [frame + d for d in FRAMES if frame + d < len(tips)]
    rows = []
    for key in keys:
        x0, x1, y0, y1, top = bounds[key]
        point = tips[frames].astype(float)
        x, y, z = point[..., 0], point[..., 1], point[..., 2]
        away = np.sqrt(
            np.maximum(np.maximum(x0 - x, x - x1), 0) ** 2
            + np.maximum(np.maximum(y0 - y, y - y1), 0) ** 2
            + np.maximum(z - top, 0) ** 2
        )
        row = []
        for hand in range(2):
            seen = valid[frames, hand]
            for finger in range(5):
                if not seen.any():
                    row.append(None)
                    continue
                cost = int(round(float(np.median(away[seen, hand, finger]))))
                row.append(cost if cost <= REACH else None)
        rows.append(row)
    return rows


def label(tips, valid, down, bounds):
    """One dict per press: frame, key, finger (0-9, left thumb first) or None,
    its distance, and the margin: how much worse the best other answer is.

    Every key that is down takes part, so a finger holding one key cannot also
    be given another.
    """
    if not len(tips) == len(valid) == len(down):
        raise ValueError("motion and keys differ in length")
    found = []
    for frame, key in onsets(down):
        keys = np.flatnonzero(down[frame])
        rows = distances(tips, valid, bounds, frame, keys)
        at = int(np.searchsorted(keys, key))
        total, path = assign(rows, ABSTAIN)
        finger = path[at]
        margin = None
        if finger is not None:
            without = [list(row) for row in rows]
            without[at][finger] = None
            margin = assign(without, ABSTAIN)[0] - total
        found.append({
            "frame": int(frame), "key": int(key), "finger": finger,
            "distance": None if finger is None else rows[at][finger],
            "margin": margin,
        })
    return found


def load(path):
    with np.load(path, allow_pickle=False) as data:
        down = np.unpackbits(data["keys"], axis=1)[:, :88].astype(bool)
        return data["tips"], data["valid"], down
