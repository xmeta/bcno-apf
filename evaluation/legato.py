"""Check `--release-legato` against the score's own fingering.

    python evaluation/legato.py compare BINARY SCORE.{musicxml,mxl} ... [--overlap-ms 80] [--base BASE_BINARY]
    python evaluation/legato.py write OUTDIR SCORE.{musicxml,mxl} ... [--overlap-ms 80]
    python evaluation/legato.py same BASE_BINARY BINARY "INPUT::OPTIONS" ...

Each score is written as MIDI twice: as notated, and with every note held
`--overlap-ms` longer (never past the next attack of its own key), as a legato
performance would. The MIDI is fingered with `--auto-hands --adaptive-beam`, with
and without `--release-legato`, and each output note is compared with the score's
own `--auto-hands` output from BINARY (same hand and finger at the same written onset and
pitch). A score that the binary cannot finger is skipped; a MIDI file that fails
counts all its notes as wrong. The runs without `--release-legato` (`*_main`) use
BASE_BINARY when it is given, such as a build of main, and BINARY otherwise; the
output names both binaries by SHA-256. `*_matched` counts the score's notes found in the
MIDI output at all, and `*_repeated` notes whose onset and pitch were already
seen (they are left out, not compared). Results are in legato.md.

`write` saves both MIDI files of each score in OUTDIR, as STEM.notated.mid and
STEM.legato.mid (STEM is the name up to its first dot). `same` runs both binaries
on each input with its options (nothing is added, not even `--auto-hands`) and
counts the inputs whose exit status, standard error and output bytes are equal;
each other input is listed.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_weight  # noqa: E402

PPQN = 480  # ticks of a quarter note; the MIDI runs at 120 quarter notes a minute


def varlen(value):
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.insert(0, value & 0x7F | 0x80)
        value >>= 7
    return bytes(out)


def midi(notes, overlap):
    """Type 0 MIDI of (onset s, end s, pitch) at 120 BPM, each end `overlap` s later
    but no later than the next onset of the same pitch. A negative or non-finite
    overlap, or a note that is no tick long, is refused."""
    if not math.isfinite(overlap) or overlap < 0:
        raise ValueError(f"overlap must be finite and not negative: {overlap!r}")
    tick = lambda s: round(s * 2 * PPQN)
    starts = {}
    for on, _, p in notes:
        starts.setdefault(p, []).append(tick(on))
    events = []
    for on, off, p in notes:
        end = tick(off + overlap)
        later = [t for t in starts[p] if t > tick(on)]
        if later:
            end = min(end, min(later))
        if end <= tick(on):
            raise ValueError(f"pitch {p} at {on} s is no tick long")
        events += [(tick(on), 1, 0x90, p, 64), (end, 0, 0x80, p, 0)]
    track, last = bytearray(b"\x00\xff\x51\x03\x07\xa1\x20"), 0
    for at, _, status, p, velocity in sorted(events):
        track += varlen(at - last) + bytes([status, p, velocity])
        last = at
    track += b"\x00\xff\x2f\x00"
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big")
    return header + PPQN.to_bytes(2, "big") + b"MTrk" + len(track).to_bytes(4, "big") + bytes(track)


def run(binary, path, extra):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.json")
        result = subprocess.run([binary, path, out, "--auto-hands", *extra], capture_output=True, text=True)
        return None if result.returncode else json.loads(Path(out).read_text())


def fingers(output, unit):
    """Hand and finger by (written onset, pitch), and how many notes repeat a key
    already seen (those are left out, not overwritten)."""
    found, repeated = {}, 0
    for n in output["notes"]:
        key = (Fraction(n["onset_tick"], output[unit]), n["pitch"])
        if key in found:
            repeated += 1
        else:
            found[key] = (n["hand"], n["finger"])
    return found, repeated


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compare(binary, paths, overlap_ms, base=None):
    base = base or binary
    total = dict(binary=digest(binary), base=digest(base), overlap_ms=overlap_ms,
                 scores=0, skipped=[], notes=0, score_repeated=0)
    for name in ("notated", "legato"):
        for flag in ("main", "release"):
            for part in ("", "_failed", "_matched", "_repeated"):
                total[f"{name}_{flag}{part}"] = 0
    total["released"] = 0
    with tempfile.TemporaryDirectory() as tmp:
        for path in paths:
            score = run(binary, path, [])
            if score is None:
                total["skipped"].append(Path(path).name)
                continue
            want, repeated = fingers(score, "divisions")
            total["score_repeated"] += repeated
            notes = [(on, off, p) for on, off, p, _, _ in cross_weight.read_score(path)]
            total["scores"] += 1
            total["notes"] += len(want)
            for name, overlap in (("notated", 0.0), ("legato", overlap_ms / 1000)):
                file = os.path.join(tmp, f"{name}.mid")
                Path(file).write_bytes(midi(notes, overlap))
                for flag, program, extra in (("main", base, []), ("release", binary, ["--release-legato"])):
                    output = run(program, file, ["--adaptive-beam", *extra])
                    if output is None:
                        total[f"{name}_{flag}_failed"] += 1
                        continue
                    got, repeated = fingers(output, "ppqn")
                    total[f"{name}_{flag}"] += sum(got.get(k) == v for k, v in want.items())
                    total[f"{name}_{flag}_matched"] += sum(k in got for k in want)
                    total[f"{name}_{flag}_repeated"] += repeated
                    if name == "legato" and flag == "release":
                        total["released"] += len(output["legato_releases"])
    return total


def write(out, paths, overlap_ms):
    """Both MIDI files of each score in `out`; returns their paths."""
    written = []
    for path in paths:
        notes = [(on, off, p) for on, off, p, _, _ in cross_weight.read_score(path)]
        stem = Path(path).name.split(".")[0]
        for name, overlap in (("notated", 0.0), ("legato", overlap_ms / 1000)):
            file = Path(out, f"{stem}.{name}.mid")
            if file.exists():
                raise SystemExit(f"{file}: already exists")
            file.write_bytes(midi(notes, overlap))
            written.append(str(file))
    return written


def same(base, binary, cases):
    """Inputs on which both binaries agree in exit status, stderr and output bytes."""
    def once(program, path, extra):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out.json")
            result = subprocess.run([program, path, out, *extra], capture_output=True)
            data = Path(out).read_bytes() if os.path.exists(out) else None
            return result.returncode, result.stderr, data

    total = dict(base=digest(base), binary=digest(binary), cases=0, same=0,
                 base_failed=0, binary_failed=0, different=[])
    for case in cases:
        path, _, extra = case.partition("::")
        old, new = once(base, path, extra.split()), once(binary, path, extra.split())
        total["cases"] += 1
        total["base_failed"] += old[0] != 0
        total["binary_failed"] += new[0] != 0
        if old == new:
            total["same"] += 1
        else:
            total["different"].append(dict(input=path, args=extra, base_status=old[0], status=new[0]))
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("compare")
    c.add_argument("binary")
    c.add_argument("scores", nargs="+")
    c.add_argument("--overlap-ms", type=float, default=80)
    c.add_argument("--base")
    w = sub.add_parser("write")
    w.add_argument("out")
    w.add_argument("scores", nargs="+")
    w.add_argument("--overlap-ms", type=float, default=80)
    m = sub.add_parser("same")
    m.add_argument("base")
    m.add_argument("binary")
    m.add_argument("cases", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "write":
        print("\n".join(write(args.out, args.scores, args.overlap_ms)))
    elif args.command == "same":
        print(json.dumps(same(args.base, args.binary, args.cases), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(compare(args.binary, args.scores, args.overlap_ms, args.base), indent=1))


if __name__ == "__main__":
    main()
