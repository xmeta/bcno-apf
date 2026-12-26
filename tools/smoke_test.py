#!/usr/bin/env python3
"""Smoke test for the Python helper tools."""
import os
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
    for cand in (os.path.join(ROOT, "target", "release", "bcno-apf.exe"),
                 os.path.join(ROOT, "target", "release", "bcno-apf")):
        if os.path.exists(cand):
            return cand
    return None

BINARY = find_binary()
SAMPLE_MIDI = r"O:/SKY-Piano/data/P07/graded/bach_minuet_g/r1/midi.mid"

def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("FAILED:", " ".join(cmd))
        print(r.stderr)
    return r.returncode == 0

def main():
    if not os.path.exists(SAMPLE_MIDI):
        print("Sample MIDI not found, skipping.")
        return 0
    if not BINARY:
        print("bcno-apf binary not found, skipping.")
        return 0
    tmp = tempfile.mkdtemp()
    fing = os.path.join(tmp, "fingering.csv")
    mid = os.path.join(tmp, "out.mid")
    motion = os.path.join(tmp, "motion.csv")
    bvh = os.path.join(tmp, "motion.bvh")
    fbx = os.path.join(tmp, "motion.fbx")

    ok = True
    ok &= run([PYTHON, os.path.join(HERE, "midi_fingering.py"), SAMPLE_MIDI, fing, "--binary", BINARY])
    ok &= os.path.exists(fing)
    ok &= run([PYTHON, os.path.join(HERE, "fingering_to_midi.py"), fing, mid])
    ok &= os.path.exists(mid)
    if os.path.exists(BINARY):
        ok &= run([BINARY, "motion", fing, motion, "--fingering"])
        ok &= os.path.exists(motion)
        if os.path.exists(motion):
            ok &= run([PYTHON, os.path.join(HERE, "motion_to_bvh.py"), motion, bvh])
            ok &= os.path.exists(bvh)
    # FBX optional
    blender = None
    try:
        import shutil
        blender = shutil.which("blender")
    except Exception:
        pass
    if blender and os.path.exists(bvh):
        ok &= run([PYTHON, os.path.join(HERE, "bvh_to_fbx.py"), bvh, fbx, "--blender", blender])
        ok &= os.path.exists(fbx)

    print("SMOKE TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
