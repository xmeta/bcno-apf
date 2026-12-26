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
from body_train import BODY_MARKERS, find_trial_files, list_trials, read_body_gt, read_notes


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
    hand_ratio = float(np.mean(np.asarray(hand) == 0))
    density = n / dur
    return np.array([n, dur, pitch_min, pitch_max, pitch_mean, pitch_std,
                     hand_ratio, density], dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--participants', default='yp01,yp02,yp03,yp04,yp05,yp06,yp07,yp08')
    ap.add_argument('--out', default='', help='optional file for the Rust constants')
    args = ap.parse_args()

    trials = list_trials(args.data, args.participants, '')
    X = []
    Y = []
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
        used += 1
    if used < 2:
        raise SystemExit('need at least two trials')
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    mean = X.mean(axis=0)
    std = X.std(axis=0, ddof=0)
    std = np.where(np.abs(std) < 1e-12, 1.0, std)
    Xn = (X - mean) / std
    # Add intercept column.
    A = np.column_stack([np.ones(len(Xn)), Xn])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    intercept = coef[0]
    W = coef[1:]

    lines = []
    lines.append('AUTO_POSE_MEAN: %s' % repr(mean.tolist()))
    lines.append('AUTO_POSE_STD: %s' % repr(std.tolist()))
    lines.append('AUTO_POSE_INTERCEPT: %s' % repr(intercept.tolist()))
    coef_flat = W.reshape(len(BODY_MARKERS) * 3, 8).reshape(-1)
    lines.append('AUTO_POSE_COEF (row-major, %d values):' % len(coef_flat))
    lines.append(repr(coef_flat.tolist()))
    text = '\n'.join(lines) + '\n'
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as fp:
            fp.write(text)
    print('trials used: %d' % used)
    print('feature means: %s' % ' '.join('%.3f' % v for v in mean))
    print('R^2 (train): %.4f' % (1.0 - ((Y - (Xn @ W + intercept)) ** 2).sum()
          / ((Y - Y.mean(axis=0)) ** 2).sum()))
    print(text)


if __name__ == '__main__':
    main()
```<|end|><|start|><|start|>assistant<|channel|>analysis<|message|>But the calibration tool may not be run in CI. It's okay.

Now validation: body_eval.py already supports --body-auto. But maybe we want a separate summary metric comparing auto pose to ground truth. The body_eval baseline already prints constant mean-pose baseline. Good.

Now "校正" could also mean apply calibration at runtime via a file. But we can leave constants. The tool prints constants; user can replace. Good.

Should we also add a Rust-side diagnostic printing features/ymu when --body-auto? Could help validation. Let's add eprintln maybe. But not necessary. However "検証と校正" implies validation; adding a `--body-auto-report` flag that prints features and predicted pose to stderr would be useful. Let's add minimal: when --body-auto, print `BODY_AUTO features=...` to stderr. But motion command currently silent except errors. Adding stderr output is harmless. Let's add in motion.rs where set_pose_auto called: eprintln!("BODY_AUTO features={:?}", feats) and maybe ymu? Need format. We can print features. That helps validation. Also print ymu first few? Let's add eprintln with features. Keep concise.

Let's edit.<|end|><|start|> fileList <|constrain|>xml<|message|><rfl:parameter name="command">
cd /d/Codex/bcno-apf && grep -n "bm.set_pose_auto(&feats);" src/score/motion.rs