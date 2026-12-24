"""Files of finished searches, one JSON line each, that never mix results of different code or budgets."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGES = ("mujoco", "myo-sim", "numpy", "scipy", "cma")


def revision(*names, budget):
    """Short hash of the code, numbers and package versions that decide a result, and of the budget of a search."""
    packages = " ".join(f"{name}={version(name)}" for name in PACKAGES)
    text = b"".join((HERE / name).read_bytes().replace(b"\r\n", b"\n") for name in names)
    return hashlib.sha256(text + f"{budget} {packages}".encode()).hexdigest()[:12]


def finished(path, wanted):
    """Rows of a file that a search may add to. Refuses a file made by other code or with another budget."""
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    if other := {r.get("revision") for r in rows} - {wanted}:
        raise ValueError(f"{path} holds results of revision {other}, this code is {wanted}: use a new file")
    return rows
