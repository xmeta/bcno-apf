#!/usr/bin/env python3
"""Smoke test for the Python helper tools."""

import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PYTHON = sys.executable


def find_binary():
    import shutil

    p = shutil.which("bcno-apf")
    if p:
        return p
    for cand in (
        os.path.join(ROOT, "target", "release", "bcno-apf.exe"),
        os.path.join(ROOT, "target", "release", "bcno-apf"),
    ):
        if os.path.exists(cand):
            return cand
    return None


BINARY = find_binary()


def write_sample_midi(path):
    # Minimal type-0 MIDI with a few notes; enough for the helpers to run.
    ppqn = 480
    track = bytearray()
    track += b"\x00\xff\x51\x03\x07\xa1\x20"  # 120 BPM
    # C4
    track += b"\x00\x90\x3c\x40"
    track += b"\x83\x60\x80\x3c\x00"
    # E4
    track += b"\x00\x90\x40\x40"
    track += b"\x83\x60\x80\x40\x00"
    # G4
    track += b"\x00\x90\x43\x40"
    track += b"\x83\x60\x80\x43\x00"
    track += b"\x00\xff\x2f\x00"
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ppqn)
    data += b"MTrk" + struct.pack(">I", len(track)) + bytes(track)
    with open(path, "wb") as f:
        f.write(data)


def run(cmd):
    r = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if r.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(r.stderr)
    return r.returncode == 0


def main():
    if not BINARY:
        print("bcno-apf binary not found.")
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        sample_midi = os.path.join(tmp, "sample.mid")
        write_sample_midi(sample_midi)
        fing = os.path.join(tmp, "fingering.csv")
        mid = os.path.join(tmp, "out.mid")
        motion = os.path.join(tmp, "motion.csv")
        bvh = os.path.join(tmp, "motion.bvh")
        fbx = os.path.join(tmp, "motion.fbx")

        ok = True
        ok &= run(
            [
                PYTHON,
                os.path.join(HERE, "midi_fingering.py"),
                sample_midi,
                fing,
                "--binary",
                BINARY,
            ]
        )
        ok &= os.path.exists(fing)
        ok &= run([PYTHON, os.path.join(HERE, "fingering_to_midi.py"), fing, mid])
        ok &= os.path.exists(mid)
        if os.path.exists(BINARY):
            ok &= run([BINARY, "motion", fing, motion, "--fingering"])
            ok &= os.path.exists(motion)
            if os.path.exists(motion):
                ok &= run([PYTHON, os.path.join(HERE, "motion_to_bvh.py"), motion, bvh])
                ok &= os.path.exists(bvh)
        if os.path.exists(bvh):
            ok &= run([PYTHON, os.path.join(HERE, "bvh_to_fbx.py"), bvh, fbx])
            ok &= os.path.exists(fbx)

        print("SMOKE TEST:", "PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
