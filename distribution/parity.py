"""Run an extracted package on fixed inputs, and compare the outputs of several packages.

    python distribution/parity.py model PREVIEW_ZIP OUTPUT_FILE
    python distribution/parity.py run PACKAGE_DIR OUTPUT_DIR
    python distribution/parity.py compare BASE_DIR OTHER_DIR [OTHER_DIR ...]

`model` takes the bundled model out of the published Windows preview archive
(v0.2.0-event-preview) after checking the archive's SHA-256. `run` checks SHA256SUMS.txt, then converts the MusicXML examples and a generated
two-hand MIDI file with the bundled model (through the launcher), with the
executable's own default model, and with `motion`. Every output is written to
OUTPUT_DIR under the same name on every platform (for an expected error, its
message is written instead). `compare` fails unless every
OTHER_DIR holds exactly the same files, byte for byte, as BASE_DIR.
"""
import difflib
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
INFO = "platform.json"
# bcno-apf-windows-x64.zip of the v0.2.0-event-preview release (recorded in #305).
PREVIEW_SHA256 = "28603450b46bfeca6e3a3dcd943bc4b6e458f0b2821ab3a0d8666f7efee94122"
PREVIEW_MODEL = "bcno-apf-windows-x64/models/event.packed"
# wide.musicxml has a chord that no hand split can play, so --auto-hands stops on it.
# Its error message is compared instead of an output file. Each entry gives the exit
# code and the text that marks that error, so that any other failure (a model that
# does not load, a crash) is still rejected.
EXPECTED_ERRORS = {"wide-event-auto.json": (1, "joint preflight: IntrinsicAttack")}
ERROR_SUFFIX = ".stderr.txt"


def expected_outputs(examples=EXAMPLES):
    return {name + ERROR_SUFFIX if name in EXPECTED_ERRORS else name for name, _, _ in cases(examples)}


def extract_model(archive, output, digest=PREVIEW_SHA256):
    data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{archive}: SHA-256 differs from the published preview archive")
    with zipfile.ZipFile(archive) as z:
        output.write_bytes(z.read(PREVIEW_MODEL))


def vlq(value):
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append(0x80 | (value & 0x7F))
        value >>= 7
    return bytes(reversed(out))


def two_hand_midi():
    """A small type-0 MIDI file: a C major scale over a left-hand bass line."""
    events = []
    for i, pitch in enumerate([60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60]):
        events.append((i * 240, 1, pitch, 80))
        events.append((i * 240 + 220, 0, pitch, 0))
    for i, chord in enumerate([(48, 55), (43, 50), (45, 52), (41, 48)]):
        for pitch in chord:
            events.append((i * 960, 1, pitch, 64))
            events.append((i * 960 + 900, 0, pitch, 0))
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    track = bytearray(b"\x00\xff\x51\x03\x07\xa1\x20")
    now = 0
    for tick, on, pitch, velocity in events:
        track += vlq(tick - now) + bytes([0x90 if on else 0x80, pitch, velocity])
        now = tick
    track += b"\x00\xff\x2f\x00"
    return b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)


def cases(examples):
    """(output name, use launcher, arguments with INPUT/OUTPUT placeholders)."""
    out = []
    for score in sorted(p.name for p in examples.glob("*.musicxml")):
        stem = score[:-len(".musicxml")]
        out.append((stem + "-event.musicxml", True, [score, "OUT"]))
        out.append((stem + "-event-auto.json", True, [score, "OUT", "--auto-hands"]))
        out.append((stem + "-default.musicxml", False, [score, "OUT"]))
    out.append(("two-hands-event-auto.json", True, ["two-hands.mid", "OUT", "--auto-hands"]))
    out.append(("two-hands-default-split.json", False, ["two-hands.mid", "OUT", "--split-midi", "60"]))
    out.append(("scale-motion.csv", False, ["motion", "scale.musicxml", "OUT"]))
    return out


def verify_sums(package):
    for line in (package / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        if hashlib.sha256((package / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"checksum mismatch: {name}")


def run(package, output, examples=EXAMPLES):
    package = package.resolve()
    output = output.resolve()
    verify_sums(package)
    manifest = json.loads((package / "MANIFEST.json").read_text(encoding="utf-8"))
    windows = os.name == "nt"
    exe = package / ("bcno-apf.exe" if windows else "bcno-apf")
    if windows:
        launcher = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    str(package / "finger.ps1")]
    else:
        launcher = ["sh", str(package / "finger.sh")]
    output.mkdir(parents=True, exist_ok=False)
    failures = []
    with tempfile.TemporaryDirectory(prefix="bcno parity ") as tmp:
        work = Path(tmp)
        for score in examples.glob("*.musicxml"):
            shutil.copyfile(score, work / score.name)
        (work / "two-hands.mid").write_bytes(two_hand_midi())
        for name, use_launcher, args in cases(examples):
            command = (launcher if use_launcher else [str(exe)]) + [name if a == "OUT" else a for a in args]
            result = subprocess.run(command, cwd=work, capture_output=True)
            stderr = result.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
            if name in EXPECTED_ERRORS:
                code, marker = EXPECTED_ERRORS[name]
                if result.returncode != code or (work / name).exists() or marker not in stderr:
                    failures.append(f"{name}: expected exit {code} with {marker!r}, "
                                    f"got exit {result.returncode}\n{stderr.strip()}")
                else:
                    (output / (name + ERROR_SUFFIX)).write_text(stderr, encoding="utf-8", newline="\n")
                continue
            if result.returncode != 0 or not (work / name).is_file():
                failures.append(f"{name}: exit {result.returncode}\n{stderr.strip()}")
                continue
            shutil.copyfile(work / name, output / name)
    info = {"package_target": manifest["target"], "build_target": manifest["build"]["target"],
            "machine": platform.machine(), "system": platform.platform(),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted(output.iterdir())}}
    (output / INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"{manifest['target']}: {len(info['sha256'])} outputs")
    for name, digest in info["sha256"].items():
        print(f"{digest}  {name}")


def files(directory):
    return {p.name: p.read_bytes() for p in directory.iterdir() if p.is_file() and p.name != INFO}


def compare(base, others, examples=EXAMPLES):
    """Every directory must hold exactly the outputs that cases() names, and the
    others must match the base byte for byte."""
    wanted = expected_outputs(examples)
    if not base.is_dir():
        raise SystemExit(f"{base}: no outputs")
    expected = files(base)
    lines = []
    ok = True
    for directory in [base] + [o for o in others if o.is_dir()]:
        present = set(files(directory))
        if present != wanted:
            ok = False
            missing = ", ".join(sorted(wanted - present)) or "none"
            extra = ", ".join(sorted(present - wanted)) or "none"
            lines.append(f"- {directory.name}: missing {missing}; unexpected {extra}")
    for other in others:
        if not other.is_dir():
            ok = False
            lines.append(f"- {other.name}: no outputs (the job did not finish)")
            continue
        actual = files(other)
        same = True
        for name in sorted(set(expected) | set(actual)):
            if name not in actual or name not in expected:
                same = False
                lines.append(f"- {other.name}: {name} only in {base.name if name in expected else other.name}")
            elif actual[name] != expected[name]:
                same = False
                lines.append(f"- {other.name}: {name} differs from {base.name}")
                diff = difflib.unified_diff(expected[name].decode("utf-8", "replace").splitlines(),
                                            actual[name].decode("utf-8", "replace").splitlines(),
                                            base.name + "/" + name, other.name + "/" + name, lineterm="", n=1)
                lines.extend("    " + line[:200] for line in list(diff)[:20])
        ok = ok and same
        if same:
            lines.append(f"- {other.name}: {len(actual)} outputs identical to {base.name}")
    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## Native package parity\n\n" + report + "\n")
    if not ok:
        raise SystemExit(1)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 3 and argv[0] == "model":
        extract_model(Path(argv[1]), Path(argv[2]))
    elif len(argv) == 3 and argv[0] == "run":
        run(Path(argv[1]), Path(argv[2]))
    elif len(argv) >= 3 and argv[0] == "compare":
        compare(Path(argv[1]), [Path(a) for a in argv[2:]])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
