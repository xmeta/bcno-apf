#!/usr/bin/env python3
"""Evaluate `bcno-apf motion` predictions against SKY-Piano ground truth.

For each performance of the chosen participant(s):
  * runs the Rust tool to predict 120 Hz hand markers from the notes
  * compares the 21 hand markers of each hand with hand_imputed.csv.gz (mm)
  * checks whether the assigned fingertip is on the key (x within 12 mm of the
    key centre and z <= -2 mm) 25 ms after each note onset

Uses the dataset fingering (note timing, hand and finger) by default so that the
score measures the motion model and IK, not the fingering solver. Use
--from-midi to measure the full MIDI-to-motion path with midi_fingering.py
(RandomForest), sharing one predicted fingering between motion and contact.

Example:
  python tools/motion_eval.py --data O:/SKY-Piano --model models/sky-motion.model \
      --binary target/release/bcno-apf.exe --participants 7
"""

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

MARKERS = [
    "Wrist",
    "TC",
    "TM",
    "TD",
    "TF",
    "IM",
    "IP",
    "ID",
    "IF",
    "MM",
    "MP",
    "MD",
    "MF",
    "RM",
    "RP",
    "RD",
    "RF",
    "LM",
    "LP",
    "LD",
    "LF",
]
GTCOLS = ["%s%s_%s" % (h, m, a) for h in "LR" for m in MARKERS for a in "xyz"]
COLUMNS = ["frame", "time_s"] + GTCOLS
TIPS = [
    4 + (fi - 1) * 4 for fi in range(1, 6)
]  # marker index: Wrist=0, then 4 markers per finger


def model_keyx(path):
    with open(path) as fp:
        for line in fp:
            if line.startswith("keyx "):
                p = line.split()
                return float(p[1]), float(p[2])
    raise SystemExit("model has no keyx line")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument(
        "--participants",
        default="7",
        help="comma separated participant ids (default 7)",
    )
    ap.add_argument("--max-per-participant", type=int, default=0)
    ap.add_argument(
        "--from-midi",
        action="store_true",
        help="run the MIDI path with midi_fingering.py (RandomForest) instead of dataset fingering",
    )
    args = ap.parse_args()
    args.binary = os.path.abspath(args.binary)
    keyx = model_keyx(args.model)
    meta = pd.read_csv(os.path.join(args.data, "metadata", "performances.csv"))
    sel = meta[
        meta.modalities.str.contains("hand_imputed")
        & meta.modalities.str.contains("midi")
    ]
    keep = {int(v) for v in args.participants.split(",") if v.strip()}
    sel = sel[sel.participant_id.isin(keep)]
    per_file = []
    err_all, err_wrist, err_tip = [], [], []
    contact = []
    failed = 0
    total_frames = 0
    seen = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(sel.itertuples(index=False)):
            if args.max_per_participant:
                c = seen.get(r.participant_id, 0)
                if c >= args.max_per_participant:
                    continue
                seen[r.participant_id] = c + 1
            p = os.path.join(args.data, r.path)
            if not os.path.exists(p + "/hand_imputed.csv.gz"):
                failed += 1
                print("SKIP %s: missing ground truth" % r.path, file=sys.stderr)
                continue
            tag = "perf_%d" % i
            out_csv = os.path.join(tmp, tag + "_pred.csv")
            if args.from_midi:
                pred_fing = os.path.join(tmp, tag + "_pred_fingering.csv")
                mf_script = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "midi_fingering.py"
                )
                mf_res = subprocess.run(
                    [
                        sys.executable,
                        mf_script,
                        p + "/midi.mid",
                        pred_fing,
                        "--binary",
                        args.binary,
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if mf_res.returncode != 0 or not os.path.exists(pred_fing):
                    failed += 1
                    msg = (mf_res.stderr or mf_res.stdout or "").strip().splitlines()
                    print(
                        "SKIP %s: fingering failed: %s"
                        % (r.path, msg[-1] if msg else "unknown"),
                        file=sys.stderr,
                    )
                    continue
                cmd = [
                    args.binary,
                    "motion",
                    pred_fing,
                    out_csv,
                    "--model",
                    args.model,
                    "--fingering",
                ]
                fpath = pred_fing
            else:
                cmd = [
                    args.binary,
                    "motion",
                    p + "/fingering.csv.gz",
                    out_csv,
                    "--model",
                    args.model,
                    "--fingering",
                ]
                fpath = p + "/fingering.csv.gz"
            res = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
            )
            if res.returncode != 0:
                failed += 1
                print(
                    "SKIP %s: %s"
                    % (r.path, (res.stderr or res.stdout).strip().splitlines()[-1:]),
                    file=sys.stderr,
                )
                continue
            pred = pd.read_csv(out_csv)
            pred = pred.reindex(columns=COLUMNS)
            gt = pd.read_csv(p + "/hand_imputed.csv.gz", usecols=GTCOLS)
            gt = gt[GTCOLS]  # pandas returns file column order, not request order
            # Coverage check: predicted and ground truth must cover the same span.
            if len(gt) > 0 and len(pred) < 0.9 * len(gt):
                failed += 1
                print(
                    "SKIP %s: low coverage (%d vs %d frames)" % (r.path, len(pred), len(gt)),
                    file=sys.stderr,
                )
                continue
            T = min(len(pred), len(gt))
            if T == 0:
                failed += 1
                print("SKIP %s: no frames" % r.path, file=sys.stderr)
                continue
            pred_times = (
                pred["time_s"].to_numpy(dtype=float)
                if "time_s" in pred.columns
                else None
            )
            total_frames += T
            P = pred.iloc[:T, 2:].values.astype(float).reshape(T, 2, 21, 3)
            G = gt.iloc[:T].values.astype(float).reshape(T, 2, 21, 3)
            ok = np.isfinite(G).all(3)
            d = np.linalg.norm(P - G, axis=3)
            ok.any(0)
            file_mpjpe = d[ok].mean()
            err_all.append(d[ok])
            err_wrist.append(d[:, :, 0][ok[:, :, 0]])
            tip_ok = ok[:, :, TIPS]
            d_tip = d[:, :, TIPS][tip_ok]
            err_tip.append(d_tip)
            per_file.append((r.path, file_mpjpe, T))
            if not os.path.exists(fpath):
                continue
            f = pd.read_csv(fpath)
            for n in f.itertuples(index=False):
                if float(n.offset) - float(n.onset) <= 0.025:
                    continue
                k = int(round((float(n.onset) + 0.025) * 120.0))
                if k >= T or n.hand not in "LR":
                    continue
                # Frame time must lie inside the half-open note interval.
                if pred_times is not None and k < len(pred_times):
                    frame_time = float(pred_times[k])
                else:
                    frame_time = k / 120.0
                if not (float(n.onset) <= frame_time < float(n.offset)):
                    continue
                fi = int(n.finger)
                if not 1 <= fi <= 5:
                    continue
                hand_idx = 0 if n.hand == "L" else 1
                tip_idx = TIPS[fi - 1]
                BLACK_KEY_X_OFFSET = {1: 2.08, 3: -2.08, 6: 3.125, 8: 0.0, 10: -3.125}
                xkey = keyx[0] * n.pitch + keyx[1] + BLACK_KEY_X_OFFSET.get(
                    int(n.pitch) % 12, 0.0
                )
                tip = P[k, hand_idx, tip_idx]
                black = int(n.pitch) % 12 in (1, 3, 6, 8, 10)
                half_width = 6.0 if black else 11.25
                x_ok = abs(float(tip[0]) - float(xkey)) <= half_width + 1.08
                z_ok = -12.0 <= float(tip[2]) <= -8.0
                y_ok = -80.0 <= float(tip[1]) <= 20.0
                on_key = x_ok and z_ok and y_ok
                contact.append((fi, bool(on_key)))
            if (i + 1) % 20 == 0:
                print(
                    ".. %d performances, mean file MPJPE %.1f mm"
                    % (i + 1, np.mean([x[1] for x in per_file])),
                    flush=True,
                )
    if not err_all:
        raise SystemExit("no performance was evaluated")
    d = np.concatenate(err_all)
    c = pd.DataFrame(contact, columns=["finger", "ok"])
    print(
        "performances: %d, failed: %d, frames: %d, notes checked: %d"
        % (len(per_file), failed, total_frames, len(c))
    )
    print("MPJPE (21 markers, both hands): %.1f mm" % d.mean())
    print("wrist error: %.1f mm" % np.concatenate(err_wrist).mean())
    print("fingertip error: %.1f mm" % np.concatenate(err_tip).mean())
    print("key-contact success (25 ms after onset): %.1f%%" % (100.0 * c.ok.mean()))
    print(
        "  by finger (1=thumb..5=little): "
        + ", ".join(
            "%d: %.0f%%" % (fi, 100.0 * c[c.finger == fi].ok.mean())
            for fi in sorted(c.finger.unique())
        )
    )


if __name__ == "__main__":
    main()
