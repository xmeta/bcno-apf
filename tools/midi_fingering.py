#!/usr/bin/env python3
"""Generate a SKY-Piano-style fingering CSV from a MIDI file.

The tool extracts notes with ``bcno-apf midi-timeline`` (independent of the
BEM search), predicts a hand (L/R) and a finger (1-5) for every note with a
small scikit-learn model, and writes a fingering CSV that can be consumed by::

    bcno-apf motion FINGERING.csv OUTPUT.csv --fingering

Optionally it can run that command for you.
"""

import argparse
import bisect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "midi_fingering_model.pkl")


def find_bcno_apf():
    p = shutil.which("bcno-apf")
    if p:
        return p
    for cand in (
        "target/release/bcno-apf.exe",
        "target/release/bcno-apf",
        os.path.join(HERE, "..", "target", "release", "bcno-apf.exe"),
    ):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return None


def validate_fingering(rows):
    """Raise ValueError if one hand/finger is used in overlapping intervals.

    Runs in O(n log n) per hand/finger by sorting on onset and tracking the
    maximum end time seen so far. Every interval must have a finite, strictly
    positive length.
    """
    groups = {}
    for row in rows:
        try:
            onset = float(row["onset"])
            offset = float(row["offset"])
        except (TypeError, ValueError):
            raise ValueError("non-numeric onset or offset")
        if not (math.isfinite(onset) and math.isfinite(offset)):
            raise ValueError("non-finite onset or offset")
        if not offset > onset:
            raise ValueError(
                "non-positive interval for %s finger %s: [%.6f,%.6f)"
                % (row["hand"], row["finger"], onset, offset)
            )
        groups.setdefault((row["hand"], row["finger"]), []).append(
            (onset, offset, row)
        )
    for (hand, finger), items in groups.items():
        items.sort(key=lambda t: (t[0], t[1]))
        max_end = -float("inf")
        for onset, offset, row in items:
            if onset < max_end:
                raise ValueError(
                    "overlapping %s finger %s at onset %.6f" % (hand, finger, onset)
                )
            if offset > max_end:
                max_end = offset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("midi", help="input MIDI file (.mid/.midi)")
    ap.add_argument("fingering_csv", help="output fingering CSV path")
    ap.add_argument(
        "--binary", default=None, help="path to bcno-apf binary (default: auto-detect)"
    )
    ap.add_argument("--model", default=MODEL_PATH, help="path to trained model pickle")
    ap.add_argument(
        "--run-motion",
        action="store_true",
        help="run bcno-apf motion --fingering afterwards",
    )
    ap.add_argument(
        "--motion-output", help="motion CSV path (required with --run-motion)"
    )
    ap.add_argument("--body", action="store_true", help="pass --body to motion")
    ap.add_argument("--fps", type=float, default=120.0, help="frame rate for motion")
    args = ap.parse_args()

    binary = args.binary or find_bcno_apf()
    if not binary:
        print("bcno-apf not found. Install it or pass --binary.", file=sys.stderr)
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        notes_json = os.path.join(tmpdir, "notes.json")
        cmd = [binary, "midi-timeline", args.midi, notes_json]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode("utf-8", "replace"))
            sys.exit(r.returncode)
        with open(notes_json, encoding="utf-8") as f:
            data = json.load(f)

    ppqn = data.get("ppqn", 480)
    notes = data["notes"]

    # sort by onset time then pitch
    notes_sorted = sorted(
        notes, key=lambda n: (n.get("onset_seconds", 0.0), n["pitch"])
    )

    bundle = joblib.load(args.model)
    hand_clf = bundle["hand_clf"]
    finger_clf = bundle["finger_clf"]

    if "onset_seconds" in notes_sorted[0]:
        onsets = np.array([n["onset_seconds"] for n in notes_sorted], dtype=float)
        offsets = np.array([n["end_seconds"] for n in notes_sorted], dtype=float)
    else:
        # fallback for older timelines
        def tick_to_seconds(tick):
            return tick * 60.0 / (120.0 * ppqn)

        onsets = np.array(
            [tick_to_seconds(n["onset_tick"]) for n in notes_sorted], dtype=float
        )
        offsets = np.array(
            [tick_to_seconds(n["end_tick"]) for n in notes_sorted], dtype=float
        )

    pitches = np.array([n["pitch"] for n in notes_sorted], dtype=float)
    n = len(notes_sorted)
    BLACK = {1, 3, 6, 8, 10}

    # chord sizes in O(n log n)
    chord_sizes = np.zeros(n, dtype=int)
    for k in range(n):
        lo = bisect.bisect_left(onsets, onsets[k] - 0.03)
        hi = bisect.bisect_right(onsets, onsets[k] + 0.03)
        chord_sizes[k] = hi - lo

    Xh = []
    for k in range(n):
        prev_p = pitches[k - 1] if k > 0 else np.nan
        next_p = pitches[k + 1] if k < n - 1 else np.nan
        prev_dt = onsets[k] - onsets[k - 1] if k > 0 else np.nan
        next_dt = onsets[k + 1] - onsets[k] if k < n - 1 else np.nan
        Xh.append(
            [
                pitches[k],
                prev_p,
                next_p,
                prev_dt,
                next_dt,
                int(chord_sizes[k]),
                int(pitches[k] % 12 in BLACK),
            ]
        )
    Xh = pd.DataFrame(
        Xh,
        columns=[
            "pitch",
            "prev_pitch",
            "next_pitch",
            "prev_dt",
            "next_dt",
            "chord_size",
            "is_black",
        ],
    )
    medians = Xh.median()
    Xh = Xh.fillna(medians)
    if hasattr(hand_clf, "predict_proba"):
        hand_proba = hand_clf.predict_proba(Xh)
        hpred = hand_clf.classes_[np.argmax(hand_proba, axis=1)]
    else:
        hpred = hand_clf.predict(Xh)

    Xf_rows = []
    for k in range(n):
        prev_p = pitches[k - 1] if k > 0 else np.nan
        next_p = pitches[k + 1] if k < n - 1 else np.nan
        prev_dt = onsets[k] - onsets[k - 1] if k > 0 else np.nan
        next_dt = onsets[k + 1] - onsets[k] if k < n - 1 else np.nan
        Xf_rows.append(
            [
                hpred[k],
                pitches[k],
                prev_p,
                next_p,
                prev_dt,
                next_dt,
                int(chord_sizes[k]),
                int(pitches[k] % 12 in BLACK),
            ]
        )
    Xf = pd.DataFrame(
        Xf_rows,
        columns=[
            "hand",
            "pitch",
            "prev_pitch",
            "next_pitch",
            "prev_dt",
            "next_dt",
            "chord_size",
            "is_black",
        ],
    )
    Xf = Xf.fillna(Xf.median())

    if hasattr(finger_clf, "predict_proba"):
        finger_proba = finger_clf.predict_proba(Xf)
        classes = list(finger_clf.classes_)
        # Constrained decoding with an interval sweep. Notes are handled in
        # onset order; a finger may be reused only after its previous note has
        # ended. No fallback assigns the same finger to overlapping notes.
        fpred = [None] * n
        order = sorted(range(n), key=lambda k: (float(onsets[k]), float(offsets[k]), k))
        # last_end[hand][ci] = end time of the note assigned to finger ci
        last_end = {
            0: [-float("inf")] * len(classes),
            1: [-float("inf")] * len(classes),
        }
        for k in order:
            hand = int(hpred[k])
            ends = last_end[hand]
            available = [
                ci for ci in range(len(classes)) if ends[ci] <= float(onsets[k]) + 1e-9
            ]
            if not available:
                raise ValueError(
                    "no available finger for note %d (onset %.6f)" % (k, onsets[k])
                )
            best_ci = max(available, key=lambda ci: float(finger_proba[k][ci]))
            fpred[k] = int(classes[best_ci])
            ends[best_ci] = float(offsets[k])
        fpred = np.array(fpred)
    else:
        fpred = finger_clf.predict(Xf)

    out_rows = []
    for k in range(n):
        nte = notes_sorted[k]
        hand_str = "L" if hpred[k] == 0 else "R"
        out_rows.append(
            {
                "onset": round(float(onsets[k]), 6),
                "offset": round(float(offsets[k]), 6),
                "pitch": int(nte["pitch"]),
                "hand": hand_str,
                "finger": int(fpred[k]),
                "velocity": int(nte.get("velocity", 64)),
            }
        )
    validate_fingering(out_rows)
    df = pd.DataFrame(
        out_rows, columns=["onset", "offset", "pitch", "hand", "finger", "velocity"]
    )
    df.to_csv(args.fingering_csv, index=False)
    print(f"Wrote {len(df)} notes to {args.fingering_csv}")

    if args.run_motion:
        if not args.motion_output:
            print("--motion-output is required with --run-motion", file=sys.stderr)
            sys.exit(2)
        mcmd = [binary, "motion", args.fingering_csv, args.motion_output, "--fingering"]
        if args.body:
            mcmd.append("--body")
        mcmd += ["--fps", str(args.fps)]
        r = subprocess.run(mcmd, capture_output=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr.decode("utf-8", "replace"))
            sys.exit(r.returncode)
        print(f"Wrote motion to {args.motion_output}")


if __name__ == "__main__":
    main()
