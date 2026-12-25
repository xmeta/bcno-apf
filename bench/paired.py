"""Run from repo root on Windows with Python 3 and psutil. Pass two git revisions."""
import argparse
import ast
import csv
import hashlib
import subprocess as sp
import math
import os
import time
import tempfile
from pathlib import Path

from real import copy_revision, read_line


def native_text_bytes(text):
    """Match write_text(encoding="utf8") native newline translation."""
    return text.replace("\n", os.linesep).encode("utf8")


def build(root, sha, driver):
    root.mkdir(parents=True)
    copy_revision(root, sha)
    main = root / "src/main.rs"
    prefix = native_text_bytes(main.read_text(encoding="utf8").replace("fn main()", "fn cli()"))
    # The same immutable bytes are appended to both builds and hashed below.
    main.write_bytes(prefix + driver)
    env = os.environ.copy()
    env["BCNO_GIT_COMMIT"] = sha
    sp.run(["cargo", "build", "--release", "--locked", "--offline",
            "--target-dir", "target"], cwd=root, env=env, check=True)
    return root / "target/release/bcno-apf.exe"


def peak_wset(pid):
    import psutil
    return int(psutil.Process(pid).memory_info().peak_wset)


def protocol(command, n, timeout, read_peak):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    deadline = time.monotonic() + timeout
    p = sp.Popen(command, stdin=sp.PIPE, stdout=sp.PIPE)
    try:
        line = read_line(p.stdout, deadline, "duration and cost")
        try:
            us, cost = map(int, line.split())
        except ValueError as error:
            raise RuntimeError("bad driver duration/cost line") from error
        if us < 0:
            raise RuntimeError("negative driver duration")
        peak = read_peak(p.pid)
        if type(peak) is not int or peak < 0:
            raise RuntimeError("invalid peak working set")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("deadline exceeded before driver result")
        path, _ = p.communicate(b"\n", timeout=remaining)
        if p.returncode != 0:
            raise RuntimeError(f"driver exited with code {p.returncode}")
        try:
            digits = ast.literal_eval(path.decode("ascii").strip())
        except (ValueError, SyntaxError, UnicodeError) as error:
            raise RuntimeError("bad driver path") from error
        if not isinstance(digits, list) or len(digits) != n or any(
            type(f) is not int or not 0 <= f < 5 for f in digits
        ):
            raise RuntimeError("invalid driver finger path")
        return us, peak, cost, path
    finally:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=5)
        for stream in (p.stdin, p.stdout):
            if stream:
                stream.close()


def sample(exe, model, kind, n, timeout=60.0):
    return protocol([str(exe), model, str(kind), str(n)], n, timeout, peak_wset)


FIELDS_V1 = ["sha", "model", "kind", "notes", "trial", "us", "peak_bytes",
             "cost", "path_sha256"]
FIELDS = FIELDS_V1 + ["build_role", "driver_sha256"]


def write_results(builds, output, timeout, sampler=sample, *, driver_sha256,
                  csv_format="v2"):
    """Publish complete paired evidence only; retain the previous CSV on failure."""
    if len(builds) != 2:
        raise ValueError("paired comparison needs exactly two builds")
    if csv_format not in ("v1", "v2"):
        raise ValueError("unknown CSV format")
    labeled = list(zip(("base", "candidate"), builds))
    output = Path(output)
    pending = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf8", newline="", dir=output.parent,
            prefix=f".{output.name}.", delete=False,
        ) as out:
            pending = Path(out.name)
            w = csv.writer(out)
            w.writerow(FIELDS if csv_format == "v2" else FIELDS_V1)
            for model in ["bem", "classic"]:
                for kind in range(6):
                    for n in [1000, 10000]:
                        ref = None
                        for trial in range(5):
                            for role, (sha, exe) in labeled[::1 if trial % 2 == 0 else -1]:
                                us, peak, cost, path = sampler(exe, model, kind, n, timeout)
                                if ref is None:
                                    ref = cost, path
                                if ref != (cost, path):
                                    raise RuntimeError(f"mismatch: {model}, {kind}, {n}, {sha}")
                                row = [sha, model, kind, n, trial, us, peak, cost,
                                       hashlib.sha256(path).hexdigest()]
                                if csv_format == "v2":
                                    row += [role, driver_sha256]
                                w.writerow(row)
            out.flush()
            os.fsync(out.fileno())
        os.replace(pending, output)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="seconds for each complete driver sample")
    parser.add_argument("--output", type=Path, default=Path("bench/results.csv"))
    parser.add_argument("--csv-format", choices=("v1", "v2"), default="v2",
                        help="v2 adds build role and driver SHA-256; v1 preserves old columns")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    shas = [sp.check_output(["git", "rev-parse", "--verify", "--end-of-options", s + "^{commit}"], text=True).strip()
            for s in (args.base, args.candidate)]
    driver = native_text_bytes(Path("bench/driver.rs").read_text(encoding="utf8"))
    driver_sha256 = hashlib.sha256(driver).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        # Equal revisions are a valid repeatability comparison; separate build dirs.
        builds = [(s, build(Path(tmp) / str(i), s, driver)) for i, s in enumerate(shas)]
        write_results(builds, args.output, args.timeout,
                      driver_sha256=driver_sha256, csv_format=args.csv_format)


if __name__ == "__main__":
    main()
