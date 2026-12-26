#!/usr/bin/env python3
"""Convert a BVH file to FBX using Blender (headless)."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile


def find_blender():
    p = shutil.which("blender")
    if p:
        return p
    for base in (r"C:\Program Files\Blender Foundation", r"C:\Program Files"):
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base), reverse=True):
            cand = os.path.join(base, name, "blender.exe")
            if os.path.exists(cand):
                return cand
    return None


SCRIPT = r'''
import bpy, sys
bvh_path = sys.argv[sys.argv.index("--") + 1]
fbx_path = sys.argv[sys.argv.index("--") + 2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_anim.bvh(filepath=bvh_path)
bpy.ops.export_scene.fbx(filepath=fbx_path, use_selection=False)
print("FBX written:", fbx_path)
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bvh")
    ap.add_argument("fbx")
    ap.add_argument("--blender", default=None, help="path to blender (default: auto-detect)")
    args = ap.parse_args()

    blender = args.blender or find_blender()
    if not blender or not os.path.exists(blender):
        print("Blender not found. Install Blender or pass --blender.", file=sys.stderr)
        sys.exit(1)
    args.blender = blender

    script_path = os.path.join(tempfile.gettempdir(), "bvh2fbx.py")
    with open(script_path, "w") as f:
        f.write(SCRIPT)

    cmd = [args.blender, "--background", "--python", script_path, "--", os.path.abspath(args.bvh), os.path.abspath(args.fbx)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        sys.exit(r.returncode)
    print("Wrote FBX to", args.fbx)


if __name__ == "__main__":
    main()
