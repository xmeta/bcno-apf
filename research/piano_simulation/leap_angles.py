"""Trunk and arm angles of the planned leaps, by the definitions used for recorded pianists (#165).

    python leap_angles.py LEAPS.jsonl

Virtual markers on the body go through `angles` of research/upper_body_motion. Only movement is
compared, not means, because a mean depends on where markers sit. For comparison, never for tuning.
"""
import json
from pathlib import Path
import sys

import numpy as np

from leap import STEP, Leap

sys.path.append(str(Path(__file__).resolve().parents[1] / "upper_body_motion"))
from angles import angles                                             # noqa: E402

# Marker: (body, offset in m along forward, left, up while the body stands upright).
# The thorax and pelvis are rigid here, so where on them a marker sits does not change trunk angles.
MARKERS = {"C7": ("torso", (-0.05, 0, 0.40)), "T10": ("torso", (-0.08, 0, 0.10)), "CLAV": ("torso", (0.06, 0, 0.35)),
           "STRN": ("torso", (0.10, 0, 0.15)), "LPSI": ("pelvis", (-0.08, 0.04, 0.05)), "RPSI": ("pelvis", (-0.08, -0.04, 0.05)),
           "LSHO": ("humerus_l", (0, 0, 0)), "RSHO": ("humerus_r", (0, 0, 0)), "LELB": ("ulna_l", (0, 0, 0)),
           "RELB": ("ulna_r", (0, 0, 0)), "LWRI": ("scaphoid_l", (0, 0, 0)), "RWRI": ("scaphoid_r", (0, 0, 0))}
SHOWN = ("trunk_flexion", "trunk_lean_right", "trunk_turn_left", "right_arm_elevation", "right_elbow_flexion")


def turned(points):
    """From the simulator's axes (left, back, up) to those of `angles` (forward, left, up)."""
    return np.stack([-points[..., 1], points[..., 0], points[..., 2]], -1)


def markers(body, path):
    """{name: (frames, 3)} along rows of joint positions."""
    model, data = body.model, body.scratch
    body.look(model.qpos0)
    local = {}
    for name, (part, (forward, left, up)) in MARKERS.items():
        # The offset is given in the room's axes while the body stands upright.
        local[name] = data.body(part).xmat.reshape(3, 3).T @ np.array([left, -forward, up])
    rows = {name: [] for name in MARKERS}
    for q in path:
        body.look(q)
        for name, (part, _) in MARKERS.items():
            rows[name].append(data.body(part).xpos + data.body(part).xmat.reshape(3, 3) @ local[name])
    return {name: turned(np.array(r)) for name, r in rows.items()}


def moved(leap, x):
    """Degrees from the smallest to the largest value of each angle during the plan."""
    path = leap.player(np.asarray(x), STEP).path
    return {name: float(np.ptp(values)) for name, values in angles(markers(leap.body, path)).items() if name in SHOWN}


def main(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    print("| To key | Time (s) | Trunk | " + " | ".join(SHOWN) + " |\n| ---: | ---: | --- |" + " ---: |" * len(SHOWN))
    for r in sorted(rows, key=lambda r: (r["note"], r["seconds"], r["way"], r["seed"])):
        if r["way"] != "clamped" and r["result"]["feasible"]:
            found = moved(Leap(r["note"], r["seconds"]), r["x"])
            print(f"| {r['note']} | {r['seconds']} | {r['way']} | " + " | ".join(f"{found[n]:.1f}" for n in SHOWN) + " |", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
