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
    if any(type(a) not in (int, float) or type(b) not in (int, float)
           or not math.isfinite(a) or not math.isfinite(b) or not 0 <= a < b
           for a, b in pairs):
        raise ValueError("invalid note interval")
    end = max(b for a, b in pairs)
    return (len(pairs), duration, end, duration-end,
            sum(a >= duration for a, b in pairs),
            sum(b > duration for a, b in pairs))


def audit(root, binary):
    rows = []
    rejected = 0
    overlapping = 0
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    manifest = hashlib.sha256()
    for d in sorted((root / "dataset").iterdir()):
        if not d.is_dir():
            continue
        midi = d / "midi.mid"
        metadata = d / "vis/metadata.json"
        before = (hashlib.sha256(midi.read_bytes()).digest(),
                  hashlib.sha256(metadata.read_bytes()).digest())
        frames = json.loads(metadata.read_bytes())["num_frames"]
        if type(frames) is not int or frames <= 0:
            raise ValueError("invalid frame count")
        manifest.update(b"".join(before))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "timeline.json"
            result = subprocess.run([str(binary), "midi-timeline", str(d / "midi.mid"),
                                     str(out)], capture_output=True, timeout=120)
            after = (hashlib.sha256(midi.read_bytes()).digest(),
                     hashlib.sha256(metadata.read_bytes()).digest())
            if before != after:
                raise ValueError("input changed during audit")
            if result.returncode:
                if result.returncode != 1 or not result.stderr.rstrip().endswith(b"overlapping MIDI note-on"):
                    raise RuntimeError("unexpected MIDI CLI failure")
                rejected += 1
                overlapping += 1
                continue
            timeline = json.loads(out.read_bytes())
            if timeline["version"] != 1:
                raise ValueError("unsupported timeline")
            rows.append(coverage(frames, timeline["notes"]))
    if not rows or hashlib.sha256(binary.read_bytes()).hexdigest() != digest:
        raise ValueError("empty audit or changed binary")
    return {"parsed": len(rows), "rejected": rejected,
            "overlapping_note_on_rejections": overlapping,
            "notes": sum(r[0] for r in rows),
            "duration_seconds": sum(r[1] for r in rows),
            "midi_end_seconds": sum(r[2] for r in rows),
            "tail_seconds": {"min": min(r[3] for r in rows),
                             "median": statistics.median(r[3] for r in rows),
                             "max": max(r[3] for r in rows)},
            "onsets_outside": sum(r[4] for r in rows),
            "ends_outside": sum(r[5] for r in rows),
            "binary_sha256": digest,
            "ordered_input_sha256": manifest.hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve(), args.binary.resolve()), indent=2))
