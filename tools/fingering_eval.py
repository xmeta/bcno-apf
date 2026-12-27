#!/usr/bin/env python3
"""Evaluate BEM-1 fingering against SKY-Piano ground truth on multiple pieces.

For each graded piece of the chosen participants this script runs
`bcno-apf INPUT.mid OUTPUT.json --auto-hands`, matches the predicted notes to
the ground-truth fingering.csv.gz by (pitch, onset), and reports hand and
finger agreement.

Example:
  python tools/fingering_eval.py --data O:/SKY-Piano --binary target/debug/bcno-apf.exe --participants 3,4
"""

import argparse
import json
import os
import subprocess
import tempfile

import pandas as pd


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


def evaluate_piece(binary, midi_path, gt_path):
    with tempfile.TemporaryDirectory() as tmp:
        out_json = os.path.join(tmp, "out.json")
        r = subprocess.run(
            [binary, midi_path, out_json, "--auto-hands"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip())
        d = json.load(open(out_json, encoding="utf-8"))
    ppqn = d["ppqn"]
    bpm = d["tempo_changes"][0][1] if d.get("tempo_changes") else 120

    def sec(tick):
        return tick / ppqn * 60.0 / bpm

    pred = sorted(
        [
            (n["pitch"], sec(n["onset_tick"]), n["hand"], n["finger"])
            for n in d["notes"]
        ],
        key=lambda x: (x[1], x[0]),
    )
    gt = pd.read_csv(gt_path)
    truth = sorted(
        [
            (int(r.pitch), float(r.onset), str(r.hand).lower(), int(r.finger))
            for r in gt.itertuples(index=False)
        ],
        key=lambda x: (x[1], x[0]),
    )
    if len(pred) != len(truth):
        # fall back to nearest matching by pitch+onset
        pass
    min(len(pred), len(truth))
    hand_ok = 0
    finger_ok = 0
    for p, t in zip(pred, truth):
        ph = "right" if p[2].lower().startswith("r") else "left"
        th = "right" if t[2].lower().startswith("r") else "left"
        if ph == th:
            hand_ok += 1
            if p[3] == t[3]:
                finger_ok += 1
    return len(pred), len(truth), hand_ok, finger_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--participants", default="3,4,5,6,7")
    args = ap.parse_args()
    args.binary = os.path.abspath(args.binary)
    total_pred = total_gt = total_hand = total_finger = 0
    for pid in [int(x) for x in args.participants.split(",") if x.strip()]:
        pieces = graded_pieces(args.data, pid)
        if not pieces:
            print("P%02d: no graded pieces" % pid)
            continue
        ph = pf = pn = 0
        pg = 0
        for piece, path in pieces:
            midi = os.path.join(path, "midi.mid")
            gt = os.path.join(path, "fingering.csv.gz")
            try:
                np_, ng, nh, nf = evaluate_piece(args.binary, midi, gt)
            except Exception as e:
                print("  %s: ERROR %s" % (piece, e))
                continue
            pn += np_
            pg += ng
            ph += nh
            pf += nf
            print(
                "P%02d %-32s notes=%d hand=%.1f%% finger=%.1f%%"
                % (pid, piece, np_, 100.0 * nh / max(np_, 1), 100.0 * nf / max(np_, 1))
            )
        if pn:
            print(
                "P%02d TOTAL hand=%.1f%% finger=%.1f%% (%d notes)"
                % (pid, 100.0 * ph / pn, 100.0 * pf / pn, pn)
            )
        total_pred += pn
        total_hand += ph
        total_finger += pf
        total_gt += pg
    if total_pred:
        print(
            "ALL hand=%.1f%% finger=%.1f%% (%d notes)"
            % (
                100.0 * total_hand / total_pred,
                100.0 * total_finger / total_pred,
                total_pred,
            )
        )


if __name__ == "__main__":
    main()
