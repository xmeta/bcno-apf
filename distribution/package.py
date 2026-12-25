"""Build a Windows x64 package from explicitly supplied release artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    a = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if a.revision != head or not re.fullmatch("[0-9a-f]{40}", head):
        parser.error("revision must equal checkout HEAD")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root):
        parser.error("tracked checkout must be clean")
    files = {"bcno-apf.exe": a.binary.read_bytes(), "models/event.packed": a.model.read_bytes()}
    if not files["bcno-apf.exe"].startswith(b"MZ"):
        parser.error("expected Windows executable")
    for name in ("README.md", "MODEL_CARD.md", "finger.ps1"):
        files[name] = (root / "distribution" / name).read_bytes()
    files["examples/scale.musicxml"] = (root / "examples/scale.musicxml").read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if hashes["models/event.packed"] not in files["MODEL_CARD.md"].decode("utf-8"):
        parser.error("model hash does not match model card")
    files["MANIFEST.json"] = (json.dumps({"target": "windows-x64", "source_revision": head,
        "sha256": hashes}, sort_keys=True, indent=2) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(files.items())).encode("ascii")
    with zipfile.ZipFile(a.output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo("bcno-apf-windows-x64/" + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)


if __name__ == "__main__":
    main()
