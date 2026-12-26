"""Solver-only BEM-1 vs BEM-2 benchmark on real example pieces.

Run from the repo root on Windows with Python 3 and psutil. Requires the
example MusicXML/MXL files supplied with --examples. Pass --revision HEAD or
a commit hash for a reproducible build; WORKTREE builds the current files.
"""
import argparse
import csv
import hashlib
import os
import platform
import queue
import statistics
import subprocess as sp
import sys
import tempfile
import threading
import time
from pathlib import Path


PIECES = [
    ("bach_prelude", "bach_prelude.xml", "staff"),
    ("scarlatti_k027", "scarlatti_k027.xml", "staff"),
    ("mozart_sonfacile", "mozart_sonfacile.mxl", "two-parts"),
    ("bach_invention4", "bach_invention4.xml", "two-parts"),
    ("mozart_fantasia", "mozart_fantasia.xml", "two-parts"),
    ("pachelbel_canon", "pachelbel_canon.xml", "two-parts"),
]
MODELS = ["bem", "bem2"]
BUILD_ROOT_FILES = [
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
    "rust-toolchain",
    "rust-toolchain.toml",
    "bench/real_driver.rs",
]
FIELDS = [
    "revision",
    "piece",
    "input_file",
    "input_sha256",
    "input_bytes",
    "mode",
    "notes",
    "os",
    "cpu",
    "rustc",
    "cargo",
    "python",
    "model",
    "trial",
    "status",
    "us",
    "peak_wset_before_bytes",
    "peak_wset_after_bytes",
    "peak_wset_growth_bytes",
    "cost_hand0",
    "cost_hand1",
    "path_hand0",
    "path_hand1",
    "failure_hand",
    "failure_reason",
    "failure_tick",
    "failure_detail",
]


def resolve_revision(rev):
    if rev == "WORKTREE":
        head = sp.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = sp.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True
        ).strip()
        return f"{head}-worktree" + ("-dirty" if dirty else "")
    return sp.check_output(["git", "rev-parse", rev], text=True).strip()


def copy_worktree(root):
    for name in BUILD_ROOT_FILES:
        source = Path(name)
        if source.is_file():
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    for dirname in ["src", ".cargo"]:
        directory = Path(dirname)
        if directory.is_dir():
            for source in directory.rglob("*"):
                if source.is_file():
                    destination = root / source
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(source.read_bytes())


def copy_revision(root, rev):
    names = sp.check_output(
        ["git", "ls-tree", "-r", "--name-only", rev], text=True
    ).splitlines()
    for name in names:
        if (
            name in BUILD_ROOT_FILES
            or name.startswith("src/")
            or name.startswith(".cargo/")
        ):
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(
                sp.check_output(["git", "show", f"{rev}:{name}"])
            )


def build(root, rev):
    label = resolve_revision(rev)
    build_root = root / "build"
    build_root.mkdir(parents=True)
    if rev == "WORKTREE":
        copy_worktree(build_root)
    else:
        copy_revision(build_root, label)
    main = build_root / "src/main.rs"
    driver = (build_root / "bench/real_driver.rs").read_text(encoding="utf8")
    main.write_text(
        "#![allow(dead_code)]\n"
        + main.read_text(encoding="utf8").replace("fn main()", "fn cli()")
        + driver,
        encoding="utf8",
    )
    env = os.environ.copy()
    env["BCNO_GIT_COMMIT"] = label
    sp.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--target-dir",
            "target",
        ],
        cwd=build_root,
        env=env,
        check=True,
    )
    return build_root / "target/release/bcno-apf.exe", label, environment(build_root, env)


def prepare(exe, input_path, data_path, mode, timeout):
    result = sp.check_output(
        [str(exe), "prepare", str(input_path), str(data_path), mode],
        text=True,
        timeout=timeout,
    ).strip()
    fields = result.split("\t")
    if len(fields) != 3 or fields[0] != "prepared":
        raise RuntimeError(f"bad prepare output for {input_path}: {result}")
    return int(fields[1]), int(fields[2])


def read_line(stream, deadline, label):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"deadline exceeded before {label}")
    lines = queue.Queue(maxsize=1)

    def reader():
        try:
            lines.put(stream.readline())
        except BaseException as error:
            lines.put(error)

    threading.Thread(target=reader, daemon=True).start()
    try:
        item = lines.get(timeout=remaining)
    except queue.Empty as error:
        raise TimeoutError(f"deadline exceeded waiting for {label}") from error
    if isinstance(item, BaseException):
        raise item
    return item


def sample(exe, data_path, model, timeout):
    # Resource measurement needs psutil; harness-only tests need no extras.
    import psutil

    deadline = time.monotonic() + timeout
    p = sp.Popen(
        [str(exe), "run", str(data_path), model],
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        text=True,
    )
    line = ""
    try:
        ready = read_line(p.stdout, deadline, "READY").rstrip("\r\n")
        if ready != "READY":
            raise RuntimeError(f"driver did not initialize: {ready!r}")
        before = psutil.Process(p.pid).memory_info()
        p.stdin.write("\n")
        p.stdin.flush()
        solved = read_line(p.stdout, deadline, "SOLVED").rstrip("\r\n")
        if solved != "SOLVED":
            raise RuntimeError(f"driver did not finish solve: {solved!r}")
        after = psutil.Process(p.pid).memory_info()
        p.stdin.write("\n")
        p.stdin.flush()
        line = read_line(p.stdout, deadline, "result").rstrip("\r\n")
        if not line:
            raise RuntimeError("driver produced no result")
        remaining = max(0.001, deadline - time.monotonic())
        p.wait(timeout=remaining)
        if p.returncode != 0:
            raise RuntimeError(f"driver failed with exit code {p.returncode}")
    except BaseException as error:
        if p.poll() is None:
            p.kill()
        try:
            p.wait(timeout=5)
        except sp.TimeoutExpired:
            pass
        stderr = p.stderr.read() if p.stderr else ""
        raise RuntimeError(f"{error}; stderr={stderr.strip()}") from error
    finally:
        if p.poll() is None:
            p.kill()
            try:
                p.wait(timeout=5)
            except sp.TimeoutExpired:
                pass
        for stream in (p.stdin, p.stdout, p.stderr):
            if stream:
                stream.close()
    fields = line.split("\t")
    if fields[0] == "error":
        if len(fields) != 6:
            raise RuntimeError(f"bad error line: {line!r}")
        return {
            "status": "error",
            "us": int(fields[1]),
            "hand": int(fields[2]),
            "reason": fields[3],
            "tick": int(fields[4]),
            "detail": fields[5],
        }
    if fields[0] != "ok" or len(fields) != 6:
        raise RuntimeError(f"bad result line: {line!r}")
    return {
        "status": "ok",
        "us": int(fields[1]),
        "cost_hand0": int(fields[2]),
        "cost_hand1": int(fields[3]),
        "path_hand0": fields[4],
        "path_hand1": fields[5],
        "peak_wset_before_bytes": int(before.peak_wset),
        "peak_wset_after_bytes": int(after.peak_wset),
        "peak_wset_growth_bytes": int(after.peak_wset - before.peak_wset),
    }


def failure_signature(result):
    return (result["hand"], result["reason"], result["tick"])


def exact_result(result):
    return tuple(
        result[key] for key in ("cost_hand0", "cost_hand1", "path_hand0", "path_hand1")
    )


def check_preflight(piece, preflight):
    statuses = {model: preflight[model]["status"] for model in MODELS}
    if statuses["bem"] == "error" and statuses["bem2"] == "error":
        first = failure_signature(preflight["bem"])
        second = failure_signature(preflight["bem2"])
        if first != second:
            raise RuntimeError(
                f"{piece}: failure mismatch BEM-1={first!r} BEM-2={second!r}"
            )
        return "error"
    if statuses["bem"] == "error" or statuses["bem2"] == "error":
        raise RuntimeError(
            f"{piece}: mixed preflight status: "
            + ", ".join(f"{model}={statuses[model]}" for model in MODELS)
        )
    first = exact_result(preflight["bem"])
    second = exact_result(preflight["bem2"])
    if first != second:
        differing = [
            key
            for key in ("cost_hand0", "cost_hand1", "path_hand0", "path_hand1")
            if preflight["bem"][key] != preflight["bem2"][key]
        ]
        raise RuntimeError(f"{piece}: BEM-1/BEM-2 mismatch in {differing}")
    return "ok"


def environment(build_root, env):
    """Record version command probes in the same cwd and env as the build."""
    def command(args):
        try:
            return sp.check_output(args, cwd=build_root, env=env, text=True).strip()
        except Exception:
            return "unknown"

    return {
        "os": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER")
        or platform.processor()
        or "unknown",
        "rustc": command(["rustc", "--version"]),
        "cargo": command(["cargo", "--version"]),
        "python": platform.python_version(),
    }


def median_iqr(values):
    values = sorted(values)
    median = statistics.median(values)
    if len(values) < 2:
        return median, values[0], values[-1]
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return median, quartiles[0], quartiles[2]


def summarize(rows):
    print(
        "piece\tmodel\ttrials\tmedian_ms\tmedian_peak_after_mib\t"
        "median_peak_before_mib\tmedian_peak_growth_mib"
    )
    for piece, _, _ in PIECES:
        for model in MODELS:
            samples = [
                row
                for row in rows
                if row["piece"] == piece
                and row["model"] == model
                and row["status"] == "ok"
            ]
            if not samples:
                errors = [
                    row
                    for row in rows
                    if row["piece"] == piece and row["model"] == model
                ]
                detail = (
                    f"hand={errors[0]['failure_hand']} "
                    f"reason={errors[0]['failure_reason']} "
                    f"tick={errors[0]['failure_tick']}"
                    if errors
                    else ""
                )
                print(f"{piece}\t{model}\terror\t{detail}")
                continue
            us = statistics.median(row["us"] for row in samples)
            after = statistics.median(
                row["peak_wset_after_bytes"] for row in samples
            )
            before = statistics.median(
                row["peak_wset_before_bytes"] for row in samples
            )
            growth = statistics.median(
                row["peak_wset_growth_bytes"] for row in samples
            )
            print(
                f"{piece}\t{model}\t{len(samples)}\t{us / 1000:.3f}\t"
                f"{after / 1048576:.3f}\t{before / 1048576:.3f}\t"
                f"{growth / 1048576:.3f}"
            )
    print(
        "piece\tpaired_BEM2_minus_BEM1\ttrials\tmedian_ms\tq1_ms\tq3_ms\t"
        "median_growth_mib\tq1_growth_mib\tq3_growth_mib"
    )
    for piece, _, _ in PIECES:
        by_trial = {}
        for row in rows:
            if row["piece"] != piece or row["status"] != "ok":
                continue
            by_trial.setdefault(int(row["trial"]), {})[row["model"]] = row
        paired = [
            (trial, pair["bem"], pair["bem2"])
            for trial, pair in sorted(by_trial.items())
            if "bem" in pair and "bem2" in pair
        ]
        if not paired:
            print(f"{piece}\tpaired\terror")
            continue
        time_diff = [(bem2["us"] - bem1["us"]) / 1000 for _, bem1, bem2 in paired]
        growth_diff = [
            (bem2["peak_wset_growth_bytes"] - bem1["peak_wset_growth_bytes"])
            / 1048576
            for _, bem1, bem2 in paired
        ]
        t_med, t_q1, t_q3 = median_iqr(time_diff)
        g_med, g_q1, g_q3 = median_iqr(growth_diff)
        print(
            f"{piece}\tpaired\t{len(paired)}\t{t_med:.3f}\t{t_q1:.3f}\t"
            f"{t_q3:.3f}\t{g_med:.3f}\t{g_q1:.3f}\t{g_q3:.3f}"
        )


def snapshot_input(source, destination):
    """Hash the exact streamed bytes supplied to the separate prepare process."""
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as original, destination.open("xb") as snapshot:
        for chunk in iter(lambda: original.read(1 << 20), b""):
            snapshot.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--trials", type=int, default=21)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=Path("bench/real_results.csv"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    for _, name, _ in PIECES:
        if not (args.examples / name).is_file():
            parser.error(f"missing example piece: {args.examples / name}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exe, label, metadata = build(tmp, args.revision)
        print(f"binary_commit={label}", file=sys.stderr)
        rows = []
        snapshots = tmp / "inputs"
        snapshots.mkdir()
        for piece, name, mode in PIECES:
            input_path = args.examples / name
            snapshot = snapshots / name
            digest, input_bytes = snapshot_input(input_path, snapshot)
            base = {
                "revision": label,
                "piece": piece,
                "input_file": name,
                "input_sha256": digest,
                "input_bytes": input_bytes,
                **metadata,
            }
            data = tmp / f"{piece}.bin"
            n_right, n_left = prepare(
                exe, snapshot, data, mode, timeout=args.timeout
            )
            snapshot.unlink()  # only the compact prepared data is needed after this
            base.update({"mode": mode, "notes": n_right + n_left})
            preflight = {
                model: sample(exe, data, model, args.timeout) for model in MODELS
            }
            outcome = check_preflight(piece, preflight)
            if outcome == "error":
                for model in MODELS:
                    error = preflight[model]
                    row = {field: "" for field in FIELDS}
                    row.update(base)
                    row.update(
                        {
                            "model": model,
                            "trial": -1,
                            "status": "error",
                            "failure_hand": error["hand"],
                            "failure_reason": error["reason"],
                            "failure_tick": error["tick"],
                            "failure_detail": error["detail"],
                        }
                    )
                    rows.append(row)
                continue
            reference = exact_result(preflight["bem"])
            for trial in range(args.trials):
                order = MODELS if trial % 2 == 0 else MODELS[::-1]
                for model in order:
                    result = sample(exe, data, model, args.timeout)
                    if result["status"] != "ok":
                        raise RuntimeError(
                            f"{piece}/{model}: unexpected failure "
                            f"{failure_signature(result)!r}: {result['detail']}"
                        )
                    if exact_result(result) != reference:
                        raise RuntimeError(
                            f"{piece}/{model}: result changed on trial {trial}"
                        )
                    row = {field: "" for field in FIELDS}
                    row.update(base)
                    row.update(
                        {
                            "model": model,
                            "trial": trial,
                            "status": "ok",
                            "us": result["us"],
                            "peak_wset_before_bytes": result[
                                "peak_wset_before_bytes"
                            ],
                            "peak_wset_after_bytes": result[
                                "peak_wset_after_bytes"
                            ],
                            "peak_wset_growth_bytes": result[
                                "peak_wset_growth_bytes"
                            ],
                            "cost_hand0": result["cost_hand0"],
                            "cost_hand1": result["cost_hand1"],
                            "path_hand0": result["path_hand0"],
                            "path_hand1": result["path_hand1"],
                        }
                    )
                    rows.append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.output}", file=sys.stderr)
        summarize(rows)


if __name__ == "__main__":
    main()
