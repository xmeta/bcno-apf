#!/usr/bin/env python3
"""Train the midi_fingering RandomForest model on SKY-Piano ground truth.

Extracts notes with ``bcno-apf midi-timeline``, matches them to the ground-truth
fingering.csv.gz by (pitch, onset), builds the same features as midi_fingering.py,
trains hand and finger classifiers, and saves the bundle to models/midi_fingering_model.pkl.

Example:
  python tools/train_midi_fingering.py --data O:/SKY-Piano \\
      --binary target/release/bcno-apf.exe --train 3,4,5 --test 6,7
"""

import argparse
import bisect
import json
import os
import subprocess
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "midi_fingering_model.pkl")


def find_bcno_apf():
    p = None
    import shutil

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


def graded_pieces(data, participant):
    root = os.path.join(data, "data", "P%02d" % participant, "graded")
    out = []
    if not os.path.isdir(root):
        return out
    for piece in sorted(os.listdir(root)):
        r1 = os.path.join(root, piece, "r1")
        if os.path.exists(os.path.join(r1, "midi.mid")) and os.path.exists(
            os.path.join(r1, "fingering.csv.gz")
        ):
            out.append((piece, r1))
    return out


def extract_notes(binary, midi_path):
    with tempfile.TemporaryDirectory() as tmp:
        notes_json = os.path.join(tmp, "notes.json")
        r = subprocess.run(
            [binary, "midi-timeline", midi_path, notes_json],
            capture_output=True,
        )
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode("utf-8", "replace"))
        with open(notes_json, encoding="utf-8") as f:
            data = json.load(f)
    ppqn = data.get("ppqn", 480)
    notes = data["notes"]
    if "onset_seconds" in (notes[0] if notes else {}):
        out = []
        for n in notes:
            out.append(
                {
                    "pitch": int(n["pitch"]),
                    "onset": float(n["onset_seconds"]),
                    "offset": float(n["end_seconds"]),
                    "velocity": int(n.get("velocity", 64)),
                }
            )
        return out
    # fallback
    tempo = 120.0

    def tick_to_sec(tick):
        return tick * 60.0 / (tempo * ppqn)

    return [
        {
            "pitch": int(n["pitch"]),
            "onset": tick_to_sec(n["onset_tick"]),
            "offset": tick_to_sec(n["end_tick"]),
            "velocity": int(n.get("velocity", 64)),
        }
        for n in notes
    ]


def match_gt(notes, gt):
    """Return list of (note, hand0/1, finger) aligned; unmatched skipped."""
    gt_rows = list(gt.itertuples(index=False))
    used = set()
    matched = []
    for n in notes:
        # find nearest gt row same pitch within tolerance
        best = None
        best_dt = 1e9
        for idx, g in enumerate(gt_rows):
            if idx in used:
                continue
            if int(g.pitch) != n["pitch"]:
                continue
            dt = abs(float(g.onset) - n["onset"])
            if dt < best_dt:
                best_dt = dt
                best = idx
        if best is None or best_dt > 0.05:
            continue
        used.add(best)
        g = gt_rows[best]
        hand = 0 if str(g.hand).upper().startswith("L") else 1
        matched.append((n, hand, int(g.finger)))
    return matched


def build_features(matched):
    notes_sorted = sorted(matched, key=lambda x: (x[0]["onset"], x[0]["pitch"]))
    onsets = np.array([m[0]["onset"] for m in notes_sorted], dtype=float)
    offsets = np.array([m[0]["offset"] for m in notes_sorted], dtype=float)
    pitches = np.array([m[0]["pitch"] for m in notes_sorted], dtype=float)
    n = len(notes_sorted)
    BLACK = {1, 3, 6, 8, 10}
    chord_sizes = np.zeros(n, dtype=int)
    for k in range(n):
        lo = bisect.bisect_left(onsets, onsets[k] - 0.03)
        hi = bisect.bisect_right(onsets, onsets[k] + 0.03)
        chord_sizes[k] = hi - lo
    Xh = []
    yh = []
    Xf = []
    yf = []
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
        yh.append(notes_sorted[k][1])
        Xf.append(
            [
                notes_sorted[k][1],
                pitches[k],
                prev_p,
                next_p,
                prev_dt,
                next_dt,
                int(chord_sizes[k]),
                int(pitches[k] % 12 in BLACK),
            ]
        )
        yf.append(notes_sorted[k][2])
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
    Xf = pd.DataFrame(
        Xf,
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
    med_h = Xh.median()
    med_f = Xf.median()
    Xh = Xh.fillna(med_h)
    Xf = Xf.fillna(med_f)
    return Xh, np.array(yh), Xf, np.array(yf), med_h, med_f


def collect(data, binary, participants):
    Xh_all = []
    yh_all = []
    Xf_all = []
    yf_all = []
    med_h = None
    med_f = None
    total_notes = 0
    for pid in participants:
        for piece, path in graded_pieces(data, pid):
            midi = os.path.join(path, "midi.mid")
            gt_path = os.path.join(path, "fingering.csv.gz")
            gt = pd.read_csv(gt_path)
            try:
                notes = extract_notes(binary, midi)
            except Exception as e:
                print("SKIP %s: %s" % (piece, e), file=sys.stderr)
                continue
            matched = match_gt(notes, gt)
            if not matched:
                print("SKIP %s: no matched notes" % piece, file=sys.stderr)
                continue
            Xh, yh, Xf, yf, mh, mf = build_features(matched)
            Xh_all.append(Xh)
            yh_all.append(yh)
            Xf_all.append(Xf)
            yf_all.append(yf)
            med_h = mh
            med_f = mf
            total_notes += len(matched)
            print("  %s: %d notes" % (piece, len(matched)))
    if not Xh_all:
        raise SystemExit("no training data")
    Xh = pd.concat(Xh_all, ignore_index=True)
    yh = np.concatenate(yh_all)
    Xf = pd.concat(Xf_all, ignore_index=True)
    yf = np.concatenate(yf_all)
    print("Total training notes: %d" % total_notes)
    return Xh, yh, Xf, yf, med_h, med_f


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--binary", default=None)
    ap.add_argument("--train", default="3,4,5")
    ap.add_argument("--test", default="6,7")
    ap.add_argument("--output", default=MODEL_PATH)
    args = ap.parse_args()

    binary = args.binary or find_bcno_apf()
    if not binary:
        print("bcno-apf not found", file=sys.stderr)
        sys.exit(1)
    args.binary = os.path.abspath(binary)

    train_parts = [int(x) for x in args.train.split(",") if x.strip()]
    test_parts = [int(x) for x in args.test.split(",") if x.strip()]

    print("Collecting training data...")
    Xh, yh, Xf, yf, med_h, med_f = collect(args.data, args.binary, train_parts)

    hand_clf = RandomForestClassifier(
        n_estimators=50, max_depth=12, random_state=0, n_jobs=-1
    )
    finger_clf = RandomForestClassifier(
        n_estimators=50, max_depth=12, random_state=0, n_jobs=-1
    )
    hand_clf.fit(Xh, yh)
    # finger model uses hand as feature; use predicted hand? Use GT hand for training.
    finger_clf.fit(Xf, yf)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    bundle = {
        "hand_clf": hand_clf,
        "finger_clf": finger_clf,
    }
    joblib.dump(bundle, args.output)
    print("Saved model to %s" % args.output)

    # Evaluate on held-out via midi_fingering.py
    print("\nEvaluating on held-out participants...")
    mf_script = os.path.join(HERE, "midi_fingering.py")
    total_pred = total_hand = total_finger = 0
    for pid in test_parts:
        for piece, path in graded_pieces(args.data, pid):
            midi = os.path.join(path, "midi.mid")
            gt_path = os.path.join(path, "fingering.csv.gz")
            gt = pd.read_csv(gt_path)
            with tempfile.TemporaryDirectory() as tmp:
                out_csv = os.path.join(tmp, "pred.csv")
                r = subprocess.run(
                    [
                        sys.executable,
                        mf_script,
                        midi,
                        out_csv,
                        "--binary",
                        args.binary,
                        "--model",
                        args.output,
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0 or not os.path.exists(out_csv):
                    print("  %s: ERROR %s" % (piece, (r.stderr or "").strip()[:200]))
                    continue
                pred = pd.read_csv(out_csv)
            # match by pitch+onset
            hand_ok = 0
            finger_ok = 0
            n = 0
            for _, prow in pred.iterrows():
                # find gt row
                cand = gt[
                    (gt["pitch"] == prow["pitch"])
                    & (gt["onset"].sub(prow["onset"]).abs() < 0.05)
                ]
                if cand.empty:
                    continue
                grow = cand.iloc[0]
                n += 1
                ph = "L" if str(prow["hand"]).upper().startswith("L") else "R"
                gh = "L" if str(grow["hand"]).upper().startswith("L") else "R"
                if ph == gh:
                    hand_ok += 1
                    if int(prow["finger"]) == int(grow["finger"]):
                        finger_ok += 1
            total_pred += n
            total_hand += hand_ok
            total_finger += finger_ok
            print(
                "  P%02d %-32s notes=%d hand=%.1f%% finger=%.1f%%"
                % (
                    pid,
                    piece,
                    n,
                    100.0 * hand_ok / max(n, 1),
                    100.0 * finger_ok / max(n, 1),
                )
            )
    if total_pred:
        print(
            "\nHELD-OUT hand=%.1f%% finger=%.1f%% (%d notes)"
            % (
                100.0 * total_hand / total_pred,
                100.0 * total_finger / total_pred,
                total_pred,
            )
        )


if __name__ == "__main__":
    main()
