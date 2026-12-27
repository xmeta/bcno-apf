#!/usr/bin/env python3
"""Convert a fingering CSV to a simple MIDI file."""

import argparse
import struct

import pandas as pd


def write_midi(path, notes, ticks_per_beat=480, bpm=120):
    # notes: list of (start_sec, end_sec, pitch, velocity)
    us_per_beat = int(60_000_000 / bpm)
    sec_per_tick = (us_per_beat / 1e6) / ticks_per_beat

    # convert to ticks
    events = []  # (tick, type, pitch, vel)
    for s, e, p, v in notes:
        on = int(round(s / sec_per_tick))
        off = int(round(e / sec_per_tick))
        if off <= on:
            off = on + 1
        events.append((on, 0x90, p, v))
        events.append((off, 0x80, p, 0))
    events.sort(key=lambda x: (x[0], x[1]))

    # build track bytes
    track = bytearray()

    # tempo meta event
    def varlen(x):
        out = bytearray()
        stack = [x & 0x7F]
        x >>= 7
        while x:
            stack.append((x & 0x7F) | 0x80)
            x >>= 7
        while stack:
            out.append(stack.pop())
        return bytes(out)

    # tempo
    track += varlen(0)
    track += bytes([0xFF, 0x51, 0x03])
    track += bytes(
        [(us_per_beat >> 16) & 0xFF, (us_per_beat >> 8) & 0xFF, us_per_beat & 0xFF]
    )

    tick = 0
    for ev_tick, status, pitch, vel in events:
        delta = ev_tick - tick
        tick = ev_tick
        track += varlen(delta)
        track += bytes([status, pitch, vel])
    # end of track
    track += varlen(0)
    track += bytes([0xFF, 0x2F, 0x00])

    # header
    header = struct.pack(">4sIHHH", b"MThd", 6, 0, 1, ticks_per_beat)
    track_chunk = b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    with open(path, "wb") as f:
        f.write(header + track_chunk)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fingering_csv")
    ap.add_argument("output_mid")
    ap.add_argument("--bpm", type=float, default=120.0)
    args = ap.parse_args()

    df = pd.read_csv(args.fingering_csv)
    notes = []
    for _, r in df.iterrows():
        notes.append(
            (
                float(r["onset"]),
                float(r["offset"]),
                int(r["pitch"]),
                int(r.get("velocity", 64)),
            )
        )
    write_midi(args.output_mid, notes, bpm=args.bpm)
    print(f"Wrote {len(notes)} notes to {args.output_mid}")


if __name__ == "__main__":
    main()
