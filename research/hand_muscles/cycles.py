"""Average muscle and key signals over the cycles of a repeated finger pattern.

The same functions serve recordings of pianists and a simulated hand, so both sides are
measured alike. Signals are sampled at 1 kHz; key depth is 0 at rest and 1 fully down.
"""
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.signal import butter, sosfilt, sosfreqz

RATE = 1000.0          # Hz
BINS = 60              # points per cycle
STRUCK, RAISED = 0.5, 0.25   # a stroke reaches STRUCK after the depth was at most RAISED


@dataclass(frozen=True)
class Stroke:
    time: float    # ms, when the key passes half its depth
    finger: int
    speed: float   # full depths per second, mean from a quarter to three quarters of the depth


def envelope(excitation):
    """Smooth a simulated excitation as PianoKPM's recordings were smoothed.

    Surface EMG is closest to the excitation that drives a muscle. The activation follows it with a
    lag of its own, so it would peak too late here.

    The paper names a fifth-order 12 Hz low-pass. The roll-off of the published signals fits one
    forward pass, which delays slow signals by about 43 ms; so the same pass is applied here.
    """
    values = np.asarray(excitation, float)
    sections = butter(5, 12, fs=RATE, output="sos")
    return sosfilt(sections, values - values[0], axis=0) + values[0]


def smoothing_delay(period):
    """Delay (ms) that envelope() gives a signal repeating once per period (ms). It depends on the period."""
    sections = butter(5, 12, fs=RATE, output="sos")
    frequencies = np.linspace(0, RATE / period, 200)
    _, response = sosfreqz(sections, frequencies, fs=RATE)
    return float(-np.unwrap(np.angle(response))[-1] / (2 * np.pi) * period)


def rise(depth, level, i):
    """Time (ms) at which the depth reaches the level between samples i - 1 and i."""
    return i - 1 + (level - depth[i - 1]) / (depth[i] - depth[i - 1])


def strokes(depth, finger):
    """Strokes on one key. A bounce that stays above RAISED does not count again."""
    found, i, n = [], 0, len(depth)
    while True:
        while i < n and depth[i] > RAISED:      # wait until the key is up
            i += 1
        while i < n and depth[i] < STRUCK:
            i += 1
        if i == n:
            return found
        time, first = rise(depth, STRUCK, i), i
        start = first
        while depth[start - 1] > 0.25:
            start -= 1
        # Up to the release the descent may pause or waver before three quarters are reached.
        while i < n and RAISED < depth[i] < 0.75:
            i += 1
        reached = i < n and depth[i] >= 0.75
        speed = 500.0 / (rise(depth, 0.75, i) - rise(depth, 0.25, start)) if reached else np.nan
        found.append(Stroke(time, finger, speed))


def cycles(played, pattern):
    """Runs of strokes that follow the pattern of fingers, each ending on the next first stroke.

    Two strokes at the same time have no order, so a run cannot contain them.
    """
    whole, fingers = [], [s.finger for s in played]
    wanted, i = list(pattern) + [pattern[0]], 0
    while i + len(pattern) < len(fingers):
        run = played[i:i + len(wanted)]
        if fingers[i:i + len(wanted)] == wanted and all(a.time < b.time for a, b in pairwise(run)):
            whole.append(run)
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
    activity = np.asarray(activity, float)
    if set(depths) != set(pattern):
        raise ValueError("expected one key depth for each finger of the pattern")
    if any(np.shape(depth) != (len(activity),) for depth in depths.values()):
        raise ValueError("activity and key depths must have the same length")
    if not all(np.isfinite(values).all() for values in (activity, *depths.values())):
        raise ValueError("expected finite numbers")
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
