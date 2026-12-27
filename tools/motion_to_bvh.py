#!/usr/bin/env python3
"""Convert a motion CSV to a BVH file."""

import argparse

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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("motion_csv")
    ap.add_argument("output_bvh")
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.motion_csv)
    times = df["time_s"].values
    if args.fps is None:
        fps = 1.0 / (times[1] - times[0]) if len(times) > 1 else 120.0
    else:
        fps = args.fps
    frame_time = 1.0 / fps

    # build node list: Hips (origin) -> LeftWrist, RightWrist, with their 21 markers as children
    nodes = ["Hips"]
    for hand in ("L", "R"):
        nodes.append(f"{hand}Wrist")
        for m in MARKERS[1:]:  # skip Wrist itself
            nodes.append(f"{hand}{m}")

    lines = []
    lines.append("HIERARCHY")
    # simple: Hips root with two children, each marker as child
    lines.append("ROOT Hips")
    lines.append("{")
    lines.append("  OFFSET 0.00 0.00 0.00")
    lines.append("  CHANNELS 3 Xposition Yposition Zposition")
    for hand in ("L", "R"):
        lines.append(f"  JOINT {hand}Wrist")
        lines.append("  {")
        lines.append("    OFFSET 0.00 0.00 0.00")
        lines.append("    CHANNELS 3 Xposition Yposition Zposition")
        for m in MARKERS[1:]:
            lines.append(f"    JOINT {hand}{m}")
            lines.append("    {")
            lines.append("      OFFSET 0.00 0.00 0.00")
            lines.append("      CHANNELS 3 Xposition Yposition Zposition")
            lines.append("      End Site")
            lines.append("      {")
            lines.append("        OFFSET 0.00 0.00 0.00")
            lines.append("      }")
            lines.append("    }")
        lines.append("  }")
    lines.append("}")

    lines.append("MOTION")
    lines.append(f"Frames: {len(df)}")
    lines.append(f"Frame Time: {frame_time:.6f}")

    for _, row in df.iterrows():
        vals = []
        # Hips at origin
        vals += [0.0, 0.0, 0.0]
        for hand in ("L", "R"):
            wx = row[f"{hand}Wrist_x"]
            wy = row[f"{hand}Wrist_y"]
            wz = row[f"{hand}Wrist_z"]
            vals += [wx, wy, wz]
            for m in MARKERS[1:]:
                vals += [row[f"{hand}{m}_x"], row[f"{hand}{m}_y"], row[f"{hand}{m}_z"]]
        lines.append(" ".join(f"{v:.3f}" for v in vals))

    with open(args.output_bvh, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {len(df)} frames to {args.output_bvh}")


if __name__ == "__main__":
    main()
