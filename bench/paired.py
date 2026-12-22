"""Run from repo root on Windows with Python 3 and psutil. Pass two git revisions."""
import csv
import hashlib
import subprocess as sp
import sys
import tempfile
from pathlib import Path

import psutil


def build(root, sha):
    src = root / "src"
    src.mkdir(parents=True)
    sources = sp.check_output(["git", "ls-tree", "-r", "--name-only", sha, "src"],
                              text=True).splitlines()
    for name in ["Cargo.toml", "Cargo.lock", *sources]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(sp.check_output(["git", "show", f"{sha}:{name}"]))
    main = src / "main.rs"
    main.write_text(main.read_text(encoding="utf8").replace("fn main()", "fn cli()")
                    + Path("bench/driver.rs").read_text(), encoding="utf8")
    sp.run(["cargo", "build", "--release", "--locked", "--offline",
            "--target-dir", "target"], cwd=root, check=True)
    return root / "target/release/bcno-apf.exe"


def sample(exe, model, kind, n):
    with sp.Popen([exe, model, str(kind), str(n)], stdin=sp.PIPE, stdout=sp.PIPE) as p:
        us, cost = p.stdout.readline().split()
        peak = psutil.Process(p.pid).memory_info().peak_wset
        path, _ = p.communicate(b"\n", timeout=30)
        assert p.returncode == 0 and path
        return int(us), peak, int(cost), path


if __name__ == "__main__":
    base, candidate = sys.argv[1:]
    shas = [sp.check_output(["git", "rev-parse", s], text=True).strip()
            for s in (base, candidate)]
    with tempfile.TemporaryDirectory() as tmp:
        builds = [(s, build(Path(tmp) / s, s)) for s in shas]
        with open("bench/results.csv", "w", newline="") as out:
            w = csv.writer(out)
            w.writerow(["sha", "model", "kind", "notes", "trial", "us", "peak_bytes",
                        "cost", "path_sha256"])
            for model in ["bem", "classic"]:
                for kind in range(6):
                    for n in [1000, 10000]:
                        ref = None
                        for trial in range(5):
                            for sha, exe in builds[::1 if trial % 2 == 0 else -1]:
                                us, peak, cost, path = sample(exe, model, kind, n)
                                if ref is None:
                                    ref = cost, path
                                if ref != (cost, path):
                                    raise RuntimeError(f"mismatch: {model}, {kind}, {n}, {sha}")
                                w.writerow([sha, model, kind, n, trial, us, peak, cost,
                                            hashlib.sha256(path).hexdigest()])
                        out.flush()
