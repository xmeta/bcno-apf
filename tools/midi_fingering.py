#!/usr/bin/env python3
"""Generate a SKY-Piano-style fingering CSV from a MIDI file.

The tool runs ``bcno-apf`` once to obtain the note list (as JSON), predicts a
hand (L/R) and a finger (1-5) for every note with a small scikit-learn model,
and writes a fingering CSV that can be consumed by::

    bcno-apf motion FINGERING.csv OUTPUT.csv --fingering

Optionally it can run that command for you.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "midi_fingering_model.pkl")


def find_bcno_apf():
    p = shutil.which("bcno-apf")
    if p:
        return p
    for cand in ("target/release/bcno-apf.exe", "target/release/bcno-apf",
                 os.path.join(HERE, "..", "target", "release", "bcno-apf.exe")):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return None


def tick_to_seconds(tick, ppqn, tempo_changes):
    # tempo_changes: list of [tick, bpm]
    tc = sorted(tempo_changes, key=lambda x: x[0])
    # build segments
    secs = 0.0
    prev_tick = 0
    prev_bpm = tc[0][1] if tc else 120.0
    for boundary, bpm in tc:
        if boundary <= prev_tick:
            prev_bpm = bpm
            continue
        if tick <= boundary:
            return secs + (tick - prev_tick) * 60.0 / (prev_bpm * ppqn)
        secs += (boundary - prev_tick) * 60.0 / (prev_bpm * ppqn)
        prev_tick = boundary
        prev_bpm = bpm
    return secs + (tick - prev_tick) * 60.0 / (prev_bpm * ppqn)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("midi", help="input MIDI file (.mid/.midi)")
    ap.add_argument("fingering_csv", help="output fingering CSV path")
    ap.add_argument("--binary", default=None, help="path to bcno-apf binary (default: auto-detect)")
    ap.add_argument("--model", default=MODEL_PATH, help="path to trained model pickle")
    ap.add_argument("--run-motion", action="store_true", help="run bcno-apf motion --fingering afterwards")
    ap.add_argument("--motion-output", help="motion CSV path (required with --run-motion)")
    ap.add_argument("--body", action="store_true", help="pass --body to motion")
    ap.add_argument("--fps", type=float, default=120.0, help="frame rate for motion")
    args = ap.parse_args()

    binary = args.binary or find_bcno_apf()
    if not binary:
        print("bcno-apf not found. Install it or pass --binary.", file=sys.stderr)
        sys.exit(1)
    notes_json = args.fingering_csv + ".notes.json"
    if os.path.exists(notes_json):
        os.remove(notes_json)
    cmd = [binary, args.midi, notes_json, "--auto-hands"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode("utf-8", "replace"))
        sys.exit(r.returncode)
    data = json.load(open(notes_json))
    ppqn = data["ppqn"]
    tempo_changes = data.get("tempo_changes", [[0, data.get("default_bpm", 120)]])
    notes = data["notes"]

    # sort by onset tick then pitch
    notes_sorted = sorted(notes, key=lambda n: (n["onset_tick"], n["pitch"]))

    bundle = joblib.load(args.model)
    hand_clf = bundle["hand_clf"]
    finger_clf = bundle["finger_clf"]

    pitches = np.array([n["pitch"] for n in notes_sorted], dtype=float)
    onsets = np.array([tick_to_seconds(n["onset_tick"], ppqn, tempo_changes) for n in notes_sorted])
    n = len(notes_sorted)
    BLACK = {1, 3, 6, 8, 10}

    Xh = []
    for k in range(n):
        prev_p = pitches[k - 1] if k > 0 else np.nan
        next_p = pitches[k + 1] if k < n - 1 else np.nan
        prev_dt = onsets[k] - onsets[k - 1] if k > 0 else np.nan
        next_dt = onsets[k + 1] - onsets[k] if k < n - 1 else np.nan
        chord = int(np.sum(np.abs(onsets - onsets[k]) <= 0.03))
        Xh.append([pitches[k], prev_p, next_p, prev_dt, next_dt, chord, int(pitches[k] % 12 in BLACK)])
    import pandas as pd
    Xh = pd.DataFrame(Xh, columns=["pitch", "prev_pitch", "next_pitch", "prev_dt", "next_dt", "chord_size", "is_black"])
    medians = Xh.median()
    Xh = Xh.fillna(medians)
    hpred = hand_clf.predict(Xh)

    Xf_rows = []
    for k in range(n):
        prev_p = pitches[k - 1] if k > 0 else np.nan
        next_p = pitches[k + 1] if k < n - 1 else np.nan
        prev_dt = onsets[k] - onsets[k - 1] if k > 0 else np.nan
        next_dt = onsets[k + 1] - onsets[k] if k < n - 1 else np.nan
        chord = int(np.sum(np.abs(onsets - onsets[k]) <= 0.03))
        Xf_rows.append([hpred[k], pitches[k], prev_p, next_p, prev_dt, next_dt, chord, int(pitches[k] % 12 in BLACK)])
    Xf = pd.DataFrame(Xf_rows, columns=["hand", "pitch", "prev_pitch", "next_pitch", "prev_dt", "next_dt", "chord_size", "is_black"])
    Xf = Xf.fillna(Xf.median())
    fpred = finger_clf.predict(Xf)

    out_rows = []
    for k in range(n):
        nte = notes_sorted[k]
        hand_str = "L" if hpred[k] == 0 else "R"
        out_rows.append({
            "onset": round(float(onsets[k]), 6),
            "offset": round(float(tick_to_seconds(nte["end_tick"], ppqn, tempo_changes)), 6),
            "pitch": int(nte["pitch"]),
            "hand": hand_str,
            "finger": int(fpred[k]),
            "velocity": int(nte.get("velocity", 64)),
        })
    df = pd.DataFrame(out_rows, columns=["onset", "offset", "pitch", "hand", "finger", "velocity"])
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

    # cleanup notes json
    try:
        os.remove(notes_json)
    except OSError:
        pass


if __name__ == "__main__":
    main()
