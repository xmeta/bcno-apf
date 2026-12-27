#!/usr/bin/env python3
"""Add hand orientation, wrist rotation, and pedal columns to a motion CSV.

Hand orientation and wrist rotation are derived from the predicted hand markers.
Pedal is taken from MIDI sustain (controller 64) when a MIDI file is given;
otherwise zeros are used.

Pedal parsing is minimal: it assumes a single global tempo and reads only
controller 64. Complex MIDI files (multiple tempo changes, type 1 with many
tracks) may be inaccurate.
"""

import argparse
import os
import struct
import sys

import numpy as np
import pandas as pd


def parse_midi_pedal(path):
    # returns list of (time_sec, value 0/1)
    data = open(path, "rb").read()
    # read header
    assert data[:4] == b"MThd"
    _, header_len, fmt, ntrks, division = struct.unpack(">4sIHHH", data[:14])
    pos = 14
    tempo = 500000  # us per quarter
    # We'll collect (abs_tick, value) per track then merge
    all_events = []
    for _ in range(ntrks):
        assert data[pos : pos + 4] == b"MTrk"
        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        pos += 8
        end = pos + trk_len
        tick = 0
        status = 0
        while pos < end:
            # read delta
            delta = 0
            while True:
                b = data[pos]
                pos += 1
                delta = (delta << 7) | (b & 0x7F)
                if not (b & 0x80):
                    break
            tick += delta
            # read event
            if data[pos] == 0xFF:
                # meta
                pos += 1
                meta_type = data[pos]
                pos += 1
                # length
                length = 0
                while True:
                    b = data[pos]
                    pos += 1
                    length = (length << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                payload = data[pos : pos + length]
                pos += length
                if meta_type == 0x51 and length == 3:
                    tempo = (payload[0] << 16) | (payload[1] << 8) | payload[2]
                continue
            if data[pos] == 0xF0 or data[pos] == 0xF7:
                # sysex
                pos += 1
                length = 0
                while True:
                    b = data[pos]
                    pos += 1
                    length = (length << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                pos += length
                continue
            if data[pos] & 0x80:
                status = data[pos]
                pos += 1
            # channel voice
            hi = status & 0xF0
            status & 0x0F
            if hi in (0x80, 0x90):
                data[pos]
                pos += 1
                data[pos]
                pos += 1
            elif hi in (0xA0, 0xB0, 0xE0):
                a = data[pos]
                pos += 1
                b = data[pos]
                pos += 1
                if hi == 0xB0 and a == 64:
                    all_events.append((tick, 1 if b >= 64 else 0))
            elif hi in (0xC0, 0xD0):
                pos += 1
            else:
                # unknown, skip
                pass
        pos = end
    # convert ticks to seconds using tempo (assume constant for simplicity)
    # Use division (ticks per quarter)
    sec_per_tick = (tempo / 1e6) / division
    out = [(t * sec_per_tick, v) for t, v in all_events]
    return out


def pedal_at_times(pedal_events, times):
    # forward-fill
    if not pedal_events:
        return np.zeros(len(times), dtype=int)
    ev = sorted(pedal_events)
    vals = np.zeros(len(times), dtype=int)
    ei = 0
    cur = 0
    for i, t in enumerate(times):
        while ei < len(ev) and ev[ei][0] <= t:
            cur = ev[ei][1]
            ei += 1
        vals[i] = cur
    return vals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("motion_csv", help="input motion CSV")
    ap.add_argument("output_csv", help="output CSV with extra columns")
    ap.add_argument("--midi", help="optional MIDI file for sustain pedal")
    ap.add_argument(
        "--fps",
        type=float,
        default=None,
        help="frame rate (default: infer from time_s)",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.motion_csv)
    if "time_s" not in df.columns:
        print("motion CSV must contain time_s", file=sys.stderr)
        sys.exit(1)

    times = df["time_s"].values
    fps = args.fps
    if fps is None:
        if len(times) > 1:
            fps = 1.0 / (times[1] - times[0])
        else:
            fps = 120.0

    # hand orientation + wrist rotation
    for hand in ("L", "R"):
        wx = df[f"{hand}Wrist_x"].values
        wy = df[f"{hand}Wrist_y"].values
        wz = df[f"{hand}Wrist_z"].values
        # use end marker as direction
        ex = (
            df[f"{hand}End_x"].values
            if f"{hand}End_x" in df.columns
            else df[f"{hand}MF_x"].values
        )
        ey = (
            df[f"{hand}End_y"].values
            if f"{hand}End_y" in df.columns
            else df[f"{hand}MF_y"].values
        )
        ez = (
            df[f"{hand}End_z"].values
            if f"{hand}End_z" in df.columns
            else df[f"{hand}MF_z"].values
        )
        dx = ex - wx
        dy = ey - wy
        dz = ez - wz
        yaw = np.degrees(np.arctan2(dy, dx))
        pitch = np.degrees(np.arctan2(dz, np.sqrt(dx * dx + dy * dy)))
        # roll: use thumb vs pinky
        tx = df[f"{hand}TC_x"].values
        ty = df[f"{hand}TC_y"].values
        tz = df[f"{hand}TC_z"].values
        px = df[f"{hand}LF_x"].values
        py = df[f"{hand}LF_y"].values
        pz = df[f"{hand}LF_z"].values
        vx = tx - wx
        vy = ty - wy
        vz = tz - wz
        ux = px - wx
        uy = py - wy
        uz = pz - wz
        # normal = cross(v, u)
        nx = vy * uz - vz * uy
        ny = vz * ux - vx * uz
        vx * uy - vy * ux
        roll = np.degrees(np.arctan2(ny, nx))
        df[f"{hand}HandYaw_deg"] = yaw
        df[f"{hand}HandPitch_deg"] = pitch
        df[f"{hand}HandRoll_deg"] = roll
        # wrist rotation: angle of forearm vector around x? approximate by roll of wrist->end
        df[f"{hand}WristRot_deg"] = roll

    # pedal
    if args.midi and os.path.exists(args.midi):
        evs = parse_midi_pedal(args.midi)
        pedal = pedal_at_times(evs, times)
    else:
        # heuristic: pedal down when more than 2 notes active (use note count from fingering? none) -> 0
        pedal = np.zeros(len(times), dtype=int)
    df["pedal"] = pedal

    df.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(df)} frames to {args.output_csv}")


if __name__ == "__main__":
    main()
