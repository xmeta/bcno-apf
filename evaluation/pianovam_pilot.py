"""Run a bounded, deterministic training-only feasibility pilot."""
import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path


def pilot(root, binary, count=32, timeout=30):
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    rows = sorted(manifest["windows"], key=lambda w: hashlib.sha256(w["file"].encode()).hexdigest())[:count]
    results = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for row in rows:
            name = row["file"]
            if Path(name).name != name or not name.startswith("window-") or not name.endswith(".xml"):
                raise ValueError("invalid window path")
            source = root/name
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("window hash mismatch")
            model = Path(tmp)/"model"
            start = time.monotonic()
            try:
                proc = subprocess.run([str(binary.resolve()), "train-context", str(model), str(source.resolve())],
                                      capture_output=True, timeout=timeout)
                status = "success" if proc.returncode == 0 else "failed"
                diagnostic = proc.stderr.decode("utf-8", errors="replace")
                if proc.returncode != 0 and "no feasible training path" in diagnostic:
                    status = "infeasible"
            except subprocess.TimeoutExpired:
                status, diagnostic = "timeout", ""
            results.append(dict(file=name, notes=row["notes"], status=status,
                                seconds=time.monotonic()-start, diagnostic=diagnostic))
            model.unlink(missing_ok=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    print(json.dumps(pilot(args.root,args.binary,args.count),indent=2))
