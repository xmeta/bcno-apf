#!/usr/bin/env python3
"""Evaluate `bcno-apf motion` predictions against SKY-Piano ground truth.

For each performance of the chosen participant(s):
  * runs the Rust tool to predict 120 Hz hand markers from the notes
  * compares the 21 hand markers of each hand with hand_imputed.csv.gz (mm)
      * checks whether the assigned fingertip is on the key at a frame whose time
    lies inside the note interval (onset <= frame_time < offset). Key contact
    uses the shared white-key geometry: white keys are spaced 23.58 mm apart
    by white-key index, black keys use the shared offsets, half widths are
    11.25 mm (white) / 6.0 mm (black) (the 1.08 mm inter-key gap is not
    added to the contact tolerance), the fingertip must sit 8-12 mm below the
    key surface for white keys (black keys use a provisional 4-10 mm range
    pending the unconfirmed black-key height spec), and lateral range is
    -80..20 mm.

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


WHITE_KEY_SPACING = 23.58  # mm between adjacent white-key centres
BLACK_KEY_OFFSETS = {1: 2.08, 3: -2.08, 6: 3.125, 8: 0.0, 10: -3.125}
WHITE_PCS = {0, 2, 4, 5, 7, 9, 11}
A0_PITCH = 21


def _white_keys_before(pitch):
    """Number of white-key pitch classes strictly below `pitch`."""
    full = (pitch // 12) * 7
    rem = pitch % 12
    partial = sum(1 for pc in WHITE_PCS if pc < rem)
    return full + partial


def white_key_index(pitch):
    """Zero-based white-key index (from A0) for a pitch.

    White keys get an integer index; black keys get the index of the white key
    below them plus 0.5 so they sit between their neighbours.
    """
    idx = _white_keys_before(pitch) - _white_keys_before(A0_PITCH)
    if pitch % 12 in WHITE_PCS:
        return float(idx)
    return float(idx) - 0.5


def key_center_x_white(pitch, keyx):
    """Key centre x (mm) using equal 23.58 mm white-key spacing.

    The keyboard frame has x decreasing as pitch increases (mirrored), so the
    white-key index is subtracted. Anchored to the model's keyx map at middle
    C (pitch 60) so the overall scale stays consistent with the trained model
    and ground truth. Black-key offsets are the shared ones (mm).
    """
    anchor_pitch = 60
    anchor_x = keyx[0] * anchor_pitch + keyx[1]
    anchor_idx = white_key_index(anchor_pitch)
    idx = white_key_index(pitch)
    x = anchor_x - (idx - anchor_idx) * WHITE_KEY_SPACING
    if pitch % 12 not in WHITE_PCS:
        x += BLACK_KEY_OFFSETS.get(pitch % 12, 0.0)
    return float(x)


def is_black(pitch):
    return (pitch % 12) not in WHITE_PCS


def half_width(pitch):
    return 6.0 if is_black(pitch) else 11.25


def validate_time_series(times, name="times"):
    """Raise ValueError unless times is finite and (weakly) increasing."""
    t = np.asarray(times, dtype=float).ravel()
    if t.size == 0:
        raise ValueError("%s is empty" % name)
    if not np.all(np.isfinite(t)):
        raise ValueError("%s contains non-finite values" % name)
    if t.size > 1 and np.any(np.diff(t) <= 0):
        raise ValueError("%s is not strictly increasing" % name)
    return t


def require_columns(df, required, name="data"):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("%s missing columns: %s" % (name, missing))


def gt_times_for(gt):
    """Build a GT time array from a dataframe.

    Priority: a real time column (seconds) wins over a frame-index column,
    regardless of column order. Falls back to a 120 Hz frame index.
    """
    normalized = {}
    seen = set()
    duplicates = []
    for c in gt.columns:
        key = str(c).strip().lower()
        if key in seen:
            duplicates.append(key)
        else:
            seen.add(key)
            normalized[key] = c
    if duplicates:
        raise ValueError("duplicate normalized column names: %s" % sorted(set(duplicates)))
    time_like = ["time_s", "time", "timestamp", "seconds", "t"]
    frame_like = ["frame", "frame_idx", "frame_number", "frames"]
    for name in time_like:
        if name in normalized:
            return np.asarray(gt[normalized[name]], dtype=float).ravel()
    for name in frame_like:
        if name in normalized:
            return np.asarray(gt[normalized[name]], dtype=float).ravel() / 120.0
    return np.arange(len(gt), dtype=float) / 120.0


def select_contact_frame(ptimes, onset, offset, target=None):
    """Return the index of the contact frame, or None.

    ptimes: monotonic array of frame times. onset/offset: note interval.
    target: desired contact time (default onset + 0.025). Selection is the
    in-range frame nearest to target; ties go to the lower index.
    """
    ptimes = np.asarray(ptimes, dtype=float).ravel()
    if ptimes.size == 0:
        return None
    if target is None:
        target = float(onset) + 0.025
    target = float(target)
    left = int(np.searchsorted(ptimes, float(onset), side="left"))
    right = int(np.searchsorted(ptimes, float(offset), side="left"))
    if right <= left:
        return None
    j = int(np.searchsorted(ptimes, target, side="left"))
    candidates = {
        min(max(j, left), right - 1),
        min(max(j - 1, left), right - 1),
    }
    return min(candidates, key=lambda i: (abs(ptimes[i] - target), i))


def summarize_contact(contact):
    """Summarise contact results, handling empty/white-only/black-only sets.

    Returns a dict with counts and rates (None when a set is empty).
    """
    c = pd.DataFrame(contact, columns=["finger", "ok", "black"]).astype(
        {"finger": "int64", "ok": "bool", "black": "bool"}
    )
    white = c.loc[~c["black"]]
    black = c.loc[c["black"]]

    def _rate(df):
        if len(df) == 0:
            return None
        return 100.0 * float(df["ok"].sum()) / len(df)

    overall = None if len(c) == 0 else 100.0 * float(c["ok"].sum()) / len(c)
    return {
        "total": len(c),
        "white_count": len(white),
        "white_ok": int(white["ok"].sum()) if len(white) else 0,
        "white_rate": _rate(white),
        "black_count": len(black),
        "black_ok": int(black["ok"].sum()) if len(black) else 0,
        "black_rate": _rate(black),
        "overall_rate": overall,
    }


def align_frames(pred_times, gt_times, tol=1.0 / 240.0):
    """Match pred frames to gt frames by actual time.

    Returns (pred_idx, gt_idx) arrays of matched indices and the two coverage
    ratios (pred coverage, gt coverage).
    """
    pt = np.asarray(pred_times, dtype=float).ravel()
    gt = np.asarray(gt_times, dtype=float).ravel()
    validate_time_series(pt, "pred_times")
    validate_time_series(gt, "gt_times")
    # Greedy maximum-cardinality matching: for each pred (in time order) assign
    # the earliest unused gt within tolerance. This can yield more matches than
    # nearest-neighbour assignment when the nearest gt is already used.
    matched_p = []
    matched_g = []
    gi = 0
    for pi in range(len(pt)):
        while gi < len(gt) and gt[gi] < pt[pi] - tol:
            gi += 1
        if gi < len(gt) and abs(gt[gi] - pt[pi]) <= tol:
            matched_p.append(pi)
            matched_g.append(gi)
            gi += 1
    pred_cov = len(matched_p) / max(1, len(pt))
    gt_cov = len(matched_g) / max(1, len(gt))
    return np.array(matched_p, dtype=int), np.array(matched_g, dtype=int), pred_cov, gt_cov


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
    total_notes = 0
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
            # Required columns must exist; fail loudly instead of silently NaN-ing.
            try:
                require_columns(pred, ["frame", "time_s"] + GTCOLS, "pred")
                validate_time_series(pred["time_s"], "pred.time_s")
                if not np.isfinite(pred[GTCOLS].to_numpy(dtype=float)).all():
                    raise ValueError("pred contains non-finite marker values")
            except ValueError as e:
                failed += 1
                print("SKIP %s: bad pred csv: %s" % (r.path, e), file=sys.stderr)
                continue
            gt = pd.read_csv(p + "/hand_imputed.csv.gz")
            try:
                require_columns(gt, GTCOLS, "ground truth")
                if not np.isfinite(gt[GTCOLS].to_numpy(dtype=float)).all():
                    raise ValueError("ground truth contains non-finite marker values")
            except ValueError as e:
                failed += 1
                print("SKIP %s: bad ground truth: %s" % (r.path, e), file=sys.stderr)
                continue
            # Build GT times from a real time/frame column when present;
            # otherwise fall back to the 120 Hz frame index (data spec).
            try:
                gt_times = gt_times_for(gt)
                validate_time_series(gt_times, "gt_times")
            except (ValueError, TypeError) as e:
                failed += 1
                print("SKIP %s: bad gt times: %s" % (r.path, e), file=sys.stderr)
                continue
            gt = gt[GTCOLS]
            try:
                matched_p, matched_g, pred_cov, gt_cov = align_frames(
                    pred["time_s"].to_numpy(dtype=float), gt_times
                )
            except ValueError as e:
                failed += 1
                print("SKIP %s: time alignment failed: %s" % (r.path, e), file=sys.stderr)
                continue
            if pred_cov < 0.9 or gt_cov < 0.9 or len(matched_p) == 0:
                failed += 1
                print(
                    "SKIP %s: low time coverage (pred %.2f, gt %.2f, matched %d)"
                    % (r.path, pred_cov, gt_cov, len(matched_p)),
                    file=sys.stderr,
                )
                continue
            T = len(matched_p)
            if T == 0:
                failed += 1
                print("SKIP %s: no frames" % r.path, file=sys.stderr)
                continue
            pred_times = pred["time_s"].to_numpy(dtype=float)
            total_frames += T
            P = pred.loc[matched_p, GTCOLS].values.astype(float).reshape(T, 2, 21, 3)
            G = gt.iloc[matched_g].values.astype(float).reshape(T, 2, 21, 3)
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
            total_notes += len(f)
            ptimes = pred["time_s"].to_numpy(dtype=float)
            for n in f.itertuples(index=False):
                if n.hand not in "LR":
                    continue
                onset = float(n.onset)
                offset = float(n.offset)
                if offset - onset <= 0.0:
                    continue
                k = select_contact_frame(ptimes, onset, offset, onset + 0.025)
                if k is None:
                    continue
                frame_time = float(ptimes[k])
                if not (onset <= frame_time < offset):
                    continue
                fi = int(n.finger)
                if not 1 <= fi <= 5:
                    continue
                hand_idx = 0 if n.hand == "L" else 1
                tip_idx = TIPS[fi - 1]
                row = pred.iloc[k]
                tip = np.array(
                    [row["%s%s_%s" % ("L" if hand_idx == 0 else "R", MARKERS[tip_idx], a)] for a in "xyz"],
                    dtype=float,
                )
                xkey = key_center_x_white(int(n.pitch), keyx)
                bw = half_width(int(n.pitch))
                x_ok = abs(float(tip[0]) - float(xkey)) <= bw
                black = is_black(int(n.pitch))
                if black:
                    z_ok = -10.0 <= float(tip[2]) <= -4.0
                else:
                    z_ok = -12.0 <= float(tip[2]) <= -8.0
                y_ok = -80.0 <= float(tip[1]) <= 20.0
                on_key = x_ok and z_ok and y_ok
                contact.append((fi, bool(on_key), bool(black)))
            if (i + 1) % 20 == 0:
                print(
                    ".. %d performances, mean file MPJPE %.1f mm"
                    % (i + 1, np.mean([x[1] for x in per_file])),
                    flush=True,
                )
    if not err_all:
        raise SystemExit("no performance was evaluated")
    d = np.concatenate(err_all)
    c = pd.DataFrame(contact, columns=["finger", "ok", "black"]).astype(
        {"finger": "int64", "ok": "bool", "black": "bool"}
    )
    notes_checked = len(c)
    coverage = (100.0 * notes_checked / total_notes) if total_notes else 0.0
    print(
        "performances: %d, failed: %d, frames: %d, notes total: %d, notes checked: %d, contact coverage: %.1f%%"
        % (len(per_file), failed, total_frames, total_notes, notes_checked, coverage)
    )
    print("MPJPE (21 markers, both hands): %.1f mm" % d.mean())
    print("wrist error: %.1f mm" % np.concatenate(err_wrist).mean())
    print("fingertip error: %.1f mm" % np.concatenate(err_tip).mean())
    summary = summarize_contact(contact)

    def _fmt(rate):
        return "N/A" if rate is None else "%.1f%%" % rate

    print(
        "key-contact success (in-interval frame): white %s (%d/%d), black %s (%d/%d, provisional)"
        % (
            _fmt(summary["white_rate"]),
            summary["white_ok"],
            summary["white_count"],
            _fmt(summary["black_rate"]),
            summary["black_ok"],
            summary["black_count"],
        )
    )
    if summary["overall_rate"] is None:
        print("  overall: N/A (0 evaluated)")
    else:
        print("  overall: %.1f%%" % summary["overall_rate"])
    print(
        "  by finger (1=thumb..5=little): "
        + ", ".join(
            "%d: %.0f%%" % (fi, 100.0 * c[c.finger == fi].ok.mean())
            for fi in sorted(c.finger.unique())
        )
    )


if __name__ == "__main__":
    main()
