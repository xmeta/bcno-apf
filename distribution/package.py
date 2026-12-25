"""Build a Windows x64 package from explicitly supplied release artifacts."""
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


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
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
    build = {"rustc": subprocess.check_output(["rustc", "-vV"], cwd=root, text=True).strip(),
             "cargo": subprocess.check_output(["cargo", "--version"], cwd=root, text=True).strip(),
             "target": "x86_64-pc-windows-msvc", "profile": "release", "locked": True,
             "provenance": "tracked-clean checkout; local Cargo configuration and environment may influence build"}
    with tempfile.TemporaryDirectory(prefix="bcno-clean-build-") as target:
        subprocess.run(["cargo", "build", "--release", "--locked", "--target",
                        "x86_64-pc-windows-msvc", "--target-dir", target], cwd=root, check=True)
        binary = (Path(target) / "x86_64-pc-windows-msvc/release/bcno-apf.exe").read_bytes()
    validate_pe(binary)
    files = {"bcno-apf.exe": binary, "models/event.packed": model}
    for name in ("README.md", "MODEL_CARD.md", "finger.ps1"):
        files[name] = (root / "distribution" / name).read_bytes()
    files["examples/scale.musicxml"] = (root / "examples/scale.musicxml").read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if hashes["models/event.packed"] not in files["MODEL_CARD.md"].decode("utf-8"):
        parser.error("model hash does not match model card")
    files["MANIFEST.json"] = (json.dumps({"target": "windows-x64", "source_revision": head,
        "build": build, "sha256": hashes}, sort_keys=True, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(files.items())).encode("ascii")
    with zipfile.ZipFile(a.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo("bcno-apf-windows-x64/" + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)


if __name__ == "__main__":
    main()
