"""Duration coverage audit, not a frame-alignment estimator."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile


def coverage(frames, notes):
    if type(frames) is not int or frames <= 0 or not notes:
        raise ValueError("invalid frame count or empty timeline")
    duration = frames * 1001 / 60000
    pairs = [(n["onset_seconds"], n["end_seconds"]) for n in notes]
    if any(not math.isfinite(a) or not math.isfinite(b) or not 0 <= a < b
           for a, b in pairs):
        raise ValueError("invalid note interval")
    end = max(b for a, b in pairs)
    return (len(pairs), duration, end, duration-end,
            sum(a >= duration for a, b in pairs),
            sum(b > duration for a, b in pairs))


def audit(root, binary):
    rows = []
    rejected = 0
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    for d in sorted((root / "dataset").iterdir()):
        if not d.is_dir():
            continue
        frames = json.loads((d / "vis/metadata.json").read_bytes())["num_frames"]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "timeline.json"
            result = subprocess.run([str(binary), "midi-timeline", str(d / "midi.mid"),
                                     str(out)], capture_output=True, timeout=120)
            if result.returncode:
                rejected += 1
                continue
            timeline = json.loads(out.read_bytes())
            if timeline["version"] != 1:
                raise ValueError("unsupported timeline")
            rows.append(coverage(frames, timeline["notes"]))
    if not rows or hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
        raise ValueError("empty audit or changed binary")
    return {"parsed": len(rows), "rejected": rejected,
            "notes": sum(r[0] for r in rows),
            "duration_seconds": sum(r[1] for r in rows),
            "midi_end_seconds": sum(r[2] for r in rows),
            "tail_seconds": {"min": min(r[3] for r in rows),
                             "median": statistics.median(r[3] for r in rows),
                             "max": max(r[3] for r in rows)},
            "onsets_outside": sum(r[4] for r in rows),
            "ends_outside": sum(r[5] for r in rows),
            "binary_sha256": digest}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve(), args.binary.resolve()), indent=2))
