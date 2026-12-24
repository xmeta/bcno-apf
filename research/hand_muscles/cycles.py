"""Average muscle and key signals over the cycles of a repeated finger pattern.

The same functions serve recordings of pianists and a simulated hand, so both sides are
measured alike. Signals are sampled at 1 kHz; key depth is 0 at rest and 1 fully down.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

RATE = 1000.0          # Hz
BINS = 60              # points per cycle
STRUCK, RAISED = 0.5, 0.25   # a stroke passes STRUCK downwards after the key was above RAISED


@dataclass(frozen=True)
class Stroke:
    time: float    # ms, when the key passes half its depth
    finger: int
    speed: float   # full depths per second, mean from a quarter to three quarters of the depth


def envelope(activation):
    """Smooth a simulated activation as PianoKPM's recordings were smoothed.

    The paper names a fifth-order 12 Hz low-pass. The roll-off of the published signals fits one
    forward pass, which delays slow signals by about 43 ms; so the same pass is applied here.
    """
    values = np.asarray(activation, float)
    sections = butter(5, 12, fs=RATE, output="sos")
    return sosfilt(sections, values - values[0], axis=0) + values[0]


def crossing(depth, level, before):
    """Last time (ms) up to sample `before` at which the depth rises through the level."""
    i = before
    while i > 0 and depth[i - 1] >= level:
        i -= 1
    if i == 0:
        return None
    return i - 1 + (level - depth[i - 1]) / (depth[i] - depth[i - 1])


def strokes(depth, finger):
    """Strokes on one key. A bounce that stays below RAISED does not count again."""
    found, ready = [], depth[0] <= RAISED
    for i in range(1, len(depth)):
        if depth[i] <= RAISED:
            ready = True
        elif ready and depth[i] >= STRUCK:
            ready = False
            last = i
            while last < len(depth) - 1 and depth[last] < 0.75 and depth[last + 1] > depth[last]:
                last += 1
            start = crossing(depth, 0.25, i)
            end = crossing(depth, 0.75, last) if depth[last] >= 0.75 else None
            speed = 500.0 / (end - start) if start is not None and end is not None else np.nan
            found.append(Stroke(crossing(depth, STRUCK, i), finger, speed))
    return found


def cycles(played, pattern):
    """Runs of strokes that follow the pattern of fingers, each ending on the next first stroke."""
    whole, fingers = [], [s.finger for s in played]
    wanted, i = list(pattern) + [pattern[0]], 0
    while i + len(pattern) < len(fingers):
        if fingers[i:i + len(wanted)] == wanted:
            whole.append(played[i:i + len(wanted)])
            i += len(pattern)
        else:
            i += 1
    return whole


def profile(signal, whole):
    """Mean signal over the cycles, BINS points from one first stroke to the next."""
    signal = np.asarray(signal, float)
    time, share = np.arange(len(signal)), np.arange(BINS) / BINS
    rows = [[np.interp(c[0].time + share * (c[-1].time - c[0].time), time, column)
             for column in signal.reshape(len(signal), -1).T] for c in whole]
    return np.mean(rows, axis=0).T


def measure(activity, depths, pattern):
    """What pianists and a simulation are compared on, or None with fewer than two whole cycles.

    activity: one column per muscle; depths: key depth over time of each finger's key.
    """
    played = sorted((s for finger, depth in depths.items() for s in strokes(depth, finger)), key=lambda s: s.time)
    whole = cycles(played, pattern)
    if len(whole) < 2:
        return None
    periods = [c[-1].time - c[0].time for c in whole]
    speeds = np.array([s.speed for c in whole for s in c[:-1]])
    return {
        "activity": profile(activity, whole),
        "period": float(np.mean(periods)),
        "cycles": len(whole),
        "stroke_shares": np.mean([[(s.time - c[0].time) / t for s in c[:-1]] for c, t in zip(whole, periods)], axis=0),
        "speed": float(np.median(speeds[np.isfinite(speeds)])) if np.isfinite(speeds).any() else np.nan,
    }


def fundamental(values):
    """Complex once-per-cycle part: its size is the amplitude, its angle / 2 pi the time of the peak."""
    share = np.arange(len(values)) / len(values)
    return 2 * np.mean(np.asarray(values) * np.exp(2j * np.pi * share)[(...,) + (None,) * (np.ndim(values) - 1)], axis=0)
