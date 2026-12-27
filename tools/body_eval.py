#!/usr/bin/env python3
"""Evaluate `bcno-apf motion --body` predictions against MOSA ground truth.

For each MOSA piano trial of the chosen performer(s):
  * writes the aligned note events (onset, offset, pitch, hand) as a temp CSV
  * runs the Rust tool with --fingering --body (only the body columns are scored)
  * compares the 18 predicted upper-body markers with the MOSA motion markers
    converted to the keyboard frame (mm)

Example:
  python tools/body_eval.py --data O:/MOSA_dataset --model models/mosa-body.model \
      --binary target/release/bcno-apf.exe --participants yp08
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from body_train import (
    BODY_MARKERS,
    find_trial_files,
    list_trials,
    read_body_gt,
    read_notes,
)

GROUP = {
    "head": [0, 1, 2, 3],
    "trunk": [4, 5, 6, 7],
    "shoulders": [8, 13],
    "elbows": [9, 14],
    "wrists": [10, 11, 15, 16],
    "hands": [12, 17],
    "arms": [8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
}


BODY_COLS = ["%s_%s" % (m, a) for m in BODY_MARKERS for a in "xyz"]


def model_mean(path):
    with open(path) as fp:
        for line in fp:
            if line.startswith("ymu "):
                return np.array([float(v) for v in line.split()[1:]], dtype=np.float64)
    return None


def pose_mean(path):
    df = pd.read_csv(path)
    cols = {c.strip().strip('"').lower(): c for c in df.columns}
    out = []
    for m in BODY_MARKERS:
        for a in "xyz":
            k = "%s_%s" % (m, a)
            if k.lower() not in cols:
                raise SystemExit("%s: missing column %s" % (path, k))
            out.append(float(np.nanmean(df[cols[k.lower()]].to_numpy(dtype=float))))
    return np.array(out, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True)
    ap.add_argument(
        "--model",
        default="",
        help="body model passed as --body-model (default: embedded)",
    )
    ap.add_argument("--binary", required=True)
    ap.add_argument(
        "--body-pose", default="", help="performer base pose CSV passed as --body-pose"
    )
    ap.add_argument(
        "--body-auto",
        action="store_true",
        help="use --body-auto instead of a fixed base pose",
    )
    ap.add_argument(
        "--participants",
        default="yp08",
        help="comma separated MOSA piano performers (default yp08)",
    )
    ap.add_argument("--max-per-participant", type=int, default=0)
    args = ap.parse_args()
    args.binary = os.path.abspath(args.binary)
    trials = list_trials(args.data, args.participants, "")
    if args.max_per_participant:
        kept, seen = [], {}
        for t in trials:
            perf = os.path.basename(os.path.dirname(t))
            c = seen.get(perf, 0)
            if c < args.max_per_participant:
                kept.append(t)
                seen[perf] = c + 1
        trials = kept
    if not trials:
        raise SystemExit("no trials for %s" % args.participants)
    if args.body_pose:
        ymu = pose_mean(args.body_pose)
    else:
        ymu = model_mean(args.model) if args.model else None
    nm = len(BODY_MARKERS)
    err_sum = np.zeros(nm)
    err_cnt = np.zeros(nm)
    base_sum = 0.0
    base_cnt = 0
    frames_total = 0
    frame_mpjpe = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, tdir in enumerate(trials):
            motion, align, note = find_trial_files(tdir)
            on, off, pitch, hand = read_notes(align, note)
            if len(on) == 0:
                continue
            notes_csv = os.path.join(tmp, "notes.csv")
            out_csv = os.path.join(tmp, "pred.csv")
            if os.path.exists(out_csv):
                os.remove(out_csv)
            pd.DataFrame(
                {
                    "onset": on,
                    "offset": off,
                    "pitch": pitch,
                    "hand": hand,
                    "finger": (pitch % 5) + 1,
                    "velocity": 64,
                }
            ).to_csv(notes_csv, index=False)
            cmd = [args.binary, "motion", notes_csv, out_csv, "--fingering", "--body"]
            if args.model:
                cmd += ["--body-model", args.model]
            if args.body_pose:
                cmd += ["--body-pose", args.body_pose]
            if args.body_auto and args.body_pose:
                raise SystemExit("--body-auto and --body-pose are mutually exclusive")
            if args.body_auto:
                cmd += ["--body-auto"]
            res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            if res.returncode != 0:
                print(
                    "SKIP %s: %s"
                    % (tdir, (res.stderr or res.stdout).strip().splitlines()[-1:]),
                    file=sys.stderr,
                )
                continue
            pred = pd.read_csv(out_csv, usecols=BODY_COLS).reindex(columns=BODY_COLS)
            gt = read_body_gt(motion)
            T = min(len(pred), len(gt))
            if T == 0:
                continue
            P = pred.iloc[:T].values.astype(float).reshape(T, len(BODY_MARKERS), 3)
            G = gt[:T].reshape(T, len(BODY_MARKERS), 3)
            d = np.linalg.norm(P - G, axis=2)
            ok = np.isfinite(d)
            err_sum += np.where(ok, d, 0.0).sum(0)
            err_cnt += ok.sum(0)
            if ymu is not None:
                db = np.linalg.norm(G - ymu.reshape(1, nm, 3), axis=2)
                base_sum += float(db[np.isfinite(db)].sum())
                base_cnt += int(np.isfinite(db).sum())
            frames_total += T
            frame_mpjpe.append(float(d[ok].mean()))
            if (i + 1) % 5 == 0:
                print(
                    ".. %d trials, mean frame MPJPE %.1f mm"
                    % (i + 1, np.mean(frame_mpjpe)),
                    flush=True,
                )
    if not frame_mpjpe or err_cnt.sum() == 0:
        raise SystemExit("no trial was evaluated")
    per_m = err_sum / np.maximum(err_cnt, 1.0)
    print("trials: %d, frames: %d" % (len(frame_mpjpe), frames_total))
    print("MPJPE (18 upper-body markers): %.1f mm" % (err_sum.sum() / err_cnt.sum()))
    for g, idx in GROUP.items():
        print("  %-10s %.1f mm" % (g, per_m[idx].mean()))
    print(
        "  by marker: "
        + ", ".join("%s %.0f" % (m, per_m[i]) for i, m in enumerate(BODY_MARKERS))
    )
    if base_cnt > 0:
        print("constant mean-pose baseline MPJPE: %.1f mm" % (base_sum / base_cnt))


if __name__ == "__main__":
    main()
