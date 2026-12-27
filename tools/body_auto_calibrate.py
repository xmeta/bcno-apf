#!/usr/bin/env python3
"""Calibrate the --body-auto pose estimator from MOSA trials.

For each trial of the chosen performers this script computes the same 8 note
features as `bcno-apf motion --body-auto` and the performer's mean upper-body
pose. It fits one linear regression per body marker coordinate and prints the
constants in the form used by src/score/motion.rs.

Example:
  python tools/body_auto_calibrate.py --data O:/MOSA_dataset --participants yp01,yp02
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from body_train import (  # noqa: E402
    BODY_MARKERS,
    find_trial_files,
    list_trials,
    read_body_gt,
    read_notes,
)


def features(on, off, pitch, hand):
    n = float(len(on))
    on_min = float(np.min(on))
    off_max = float(np.max(off))
    dur = max(off_max - on_min, 1e-3)
    pitch = np.asarray(pitch, dtype=float)
    pitch_min = float(np.min(pitch))
    pitch_max = float(np.max(pitch))
    pitch_mean = float(np.mean(pitch))
    pitch_std = float(np.std(pitch, ddof=0))
    hand_ratio = float(np.mean(np.asarray(hand) == "L"))
    density = n / dur
    return np.array(
        [n, dur, pitch_min, pitch_max, pitch_mean, pitch_std, hand_ratio, density],
        dtype=float,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--participants", default="yp01,yp02,yp03,yp04,yp05,yp06,yp07,yp08")
    ap.add_argument("--out", default="", help="optional file for the Rust constants")
    ap.add_argument(
        "--json-out", default="", help="optional JSON file with calibrated constants"
    )
    ap.add_argument(
        "--shrink", type=float, default=0.02, help="scale the residual prediction"
    )
    args = ap.parse_args()

    trials = list_trials(args.data, args.participants, "")
    X = []
    Y = []
    groups = []
    used = 0
    for tdir in trials:
        motion, align, note = find_trial_files(tdir)
        on, off, pitch, hand = read_notes(align, note)
        if len(on) == 0:
            continue
        gt = read_body_gt(motion)
        if gt.size == 0:
            continue
        mean_pose = gt.reshape(len(gt), len(BODY_MARKERS), 3).mean(axis=0).reshape(-1)
        X.append(features(on, off, pitch, hand))
        Y.append(mean_pose)
        groups.append(os.path.basename(os.path.dirname(tdir)))
        used += 1
    if used < 2:
        raise SystemExit("need at least two trials")
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    groups = np.asarray(groups)
    # Train on residual from each performer's mean pose; add the global mean
    # at inference time so the prediction targets a new, unseen performer.
    perf_mean = {g: Y[groups == g].mean(axis=0) for g in np.unique(groups)}
    Yres = Y - np.array([perf_mean[g] for g in groups])
    global_mean = Y.mean(axis=0)
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    std = np.where(np.abs(std) < 1e-12, 1.0, std)
    Xn = (X - mean) / std
    # Add intercept column.
    A = np.column_stack([np.ones(len(Xn)), Xn])
    coef, *_ = np.linalg.lstsq(A, Yres, rcond=None)
    intercept = coef[0] * args.shrink + global_mean
    W = coef[1:] * args.shrink

    lines = []
    lines.append("AUTO_POSE_MEAN: %s" % repr(mean.tolist()))
    lines.append("AUTO_POSE_STD: %s" % repr(std.tolist()))
    lines.append("AUTO_POSE_INTERCEPT: %s" % repr(intercept.tolist()))
    coef_flat = W.reshape(len(BODY_MARKERS) * 3, 8).reshape(-1)
    lines.append("AUTO_POSE_COEF (row-major, %d values):" % len(coef_flat))
    lines.append(repr(coef_flat.tolist()))
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fp:
            fp.write(text)
    if args.json_out:
        import json

        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump(
                {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "coef": coef_flat.tolist(),
                    "intercept": intercept.tolist(),
                },
                fp,
            )
    print("trials used: %d" % used)
    print("feature means: %s" % " ".join("%.3f" % v for v in mean))
    print(
        "R^2 (train): %.4f"
        % (
            1.0
            - ((Y - (Xn @ W + intercept)) ** 2).sum()
            / ((Y - Y.mean(axis=0)) ** 2).sum()
        )
    )
    if not args.out and not args.json_out:
        print(text)


if __name__ == "__main__":
    main()
