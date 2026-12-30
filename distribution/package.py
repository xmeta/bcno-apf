"""Build a Windows x64, Linux x64 or macOS arm64 package from explicitly supplied release artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import subprocess
import zipfile


def validate_pe(data):
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError("invalid DOS header")
    offset = struct.unpack_from("<I", data, 60)[0]
    if offset + 26 > len(data) or data[offset:offset+4] != b"PE\0\0":
        raise ValueError("invalid PE header")
    if struct.unpack_from("<H", data, offset+4)[0] != 0x8664:
        raise ValueError("expected AMD64 executable")
    if struct.unpack_from("<H", data, offset+24)[0] != 0x20b:
        raise ValueError("expected PE32+ executable")


def validate_elf(data):
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("invalid ELF header")
    if data[4] != 2 or data[5] != 1:
        raise ValueError("expected 64-bit little-endian ELF")
    if struct.unpack_from("<H", data, 16)[0] not in (2, 3):
        raise ValueError("expected ELF executable")
    if struct.unpack_from("<H", data, 18)[0] != 62:
        raise ValueError("expected x86-64 executable")


def validate_macho(data):
    if len(data) < 32 or data[:4] != b"\xcf\xfa\xed\xfe":
        raise ValueError("invalid 64-bit Mach-O header")
    if struct.unpack_from("<I", data, 4)[0] != 0x0100000C:
        raise ValueError("expected arm64 executable")
    if struct.unpack_from("<I", data, 12)[0] != 2:
        raise ValueError("expected Mach-O executable")


# Package name -> Rust target triple, executable name, launcher and header check.
TARGETS = {
    "windows-x64": ("x86_64-pc-windows-msvc", "bcno-apf.exe", "finger.ps1", validate_pe),
    "linux-x64": ("x86_64-unknown-linux-gnu", "bcno-apf", "finger.sh", validate_elf),
    "macos-arm64": ("aarch64-apple-darwin", "bcno-apf", "finger.sh", validate_macho),
}


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--target", choices=sorted(TARGETS), default="windows-x64")
    a = parser.parse_args(argv)
    if a.output.exists():
        parser.error("output already exists")
    root = root or Path(__file__).resolve().parent.parent
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if a.revision != head or not re.fullmatch("[0-9a-f]{40}", head):
        parser.error("revision must equal checkout HEAD")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root):
        parser.error("tracked checkout must be clean")
    model = a.model.read_bytes()
    card = (root / "distribution/MODEL_CARD.md").read_text(encoding="utf-8")
    if hashlib.sha256(model).hexdigest() not in card:
        parser.error("model hash does not match model card")
    triple, exe, launcher, validate = TARGETS[a.target]
    build = {"rustc": subprocess.check_output(["rustc", "-vV"], cwd=root, text=True).strip(),
             "cargo": subprocess.check_output(["cargo", "--version"], cwd=root, text=True).strip(),
             "target": triple, "profile": "release", "locked": True,
             "provenance": "tracked-clean checkout; local Cargo configuration and environment may influence build"}
    with tempfile.TemporaryDirectory(prefix="bcno-clean-build-") as target:
        subprocess.run(["cargo", "build", "--release", "--locked", "--target",
                        triple, "--target-dir", target], cwd=root, check=True)
        binary = (Path(target) / triple / "release" / exe).read_bytes()
    validate(binary)
    files = {exe: binary, "models/event.packed": model}
    for name in ("README.md", "MODEL_CARD.md", launcher):
        files[name] = (root / "distribution" / name).read_bytes()
    files["examples/scale.musicxml"] = (root / "examples/scale.musicxml").read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if hashes["models/event.packed"] not in files["MODEL_CARD.md"].decode("utf-8"):
        parser.error("model hash does not match model card")
    files["MANIFEST.json"] = (json.dumps({"target": a.target, "source_revision": head,
        "build": build, "sha256": hashes}, sort_keys=True, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(files.items())).encode("ascii")
    with zipfile.ZipFile(a.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo("bcno-apf-" + a.target + "/" + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            if exe != "bcno-apf.exe":
                # Unix permissions so unzip and macOS Archive Utility keep the executable bit.
                info.create_system = 3
                info.external_attr = (0o100755 if name in (exe, launcher) else 0o100644) << 16
            archive.writestr(info, data)


if __name__ == "__main__":
    main()
