"""Solver-only BEM-1 vs BEM-2 benchmark on real example pieces.

Run from the repo root on Windows with Python 3 and psutil. Requires the
example MusicXML/MXL files supplied with --examples. Pass --revision HEAD or
a commit hash for a reproducible build; WORKTREE builds the current files.
"""
import argparse
import csv
import statistics
import subprocess as sp
import sys
import tempfile
from pathlib import Path

import psutil

PIECES = [
    ("bach_prelude", "bach_prelude.xml", "staff"),
    ("scarlatti_k027", "scarlatti_k027.xml", "staff"),
    ("mozart_sonfacile", "mozart_sonfacile.mxl", "two-parts"),
    ("bach_invention4", "bach_invention4.xml", "two-parts"),
    ("mozart_fantasia", "mozart_fantasia.xml", "two-parts"),
    ("pachelbel_canon", "pachelbel_canon.xml", "two-parts"),
]
MODELS = ["bem", "bem2"]


def copy_worktree(root):
    for name in ["Cargo.toml", "Cargo.lock", "bench/real_driver.rs"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(Path(name).read_bytes())
    for src in Path("src").rglob("*"):
        if src.is_file():
            dst = root / src
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())


def copy_revision(root, rev):
    sources = sp.check_output(
        ["git", "ls-tree", "-r", "--name-only", rev, "src"], text=True
    ).splitlines()
    for name in ["Cargo.toml", "Cargo.lock", "bench/real_driver.rs", *sources]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(
            sp.check_output(["git", "show", f"{rev}:{name}"])
        )


def build(root, rev):
    shutil_root = root / "build"
    shutil_root.mkdir(parents=True)
    if rev == "WORKTREE":
        copy_worktree(shutil_root)
        label = "worktree"
    else:
        rev = sp.check_output(["git", "rev-parse", rev], text=True).strip()
        copy_revision(shutil_root, rev)
        label = rev
    main = shutil_root / "src/main.rs"
    driver = (shutil_root / "bench/real_driver.rs").read_text(encoding="utf8")
    main.write_text(
        "#![allow(dead_code)]\n"
        + main.read_text(encoding="utf8").replace("fn main()", "fn cli()")
        + driver,
        encoding="utf8",
    )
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
        cwd=shutil_root,
        check=True,
    )
    return shutil_root / "target/release/bcno-apf.exe", label


def prepare(exe, input_path, data_path, mode):
    result = sp.check_output(
        [str(exe), "prepare", str(input_path), str(data_path), mode],
        text=True,
    ).strip()
    fields = result.split("\t")
    if len(fields) != 3 or fields[0] != "prepared":
        raise RuntimeError(f"bad prepare output for {input_path}: {result}")
    return int(fields[1]), int(fields[2])


def sample(exe, data_path, model):
    p = sp.Popen(
        [str(exe), "run", str(data_path), model],
        stdin=sp.PIPE,
        stdout=sp.PIPE,
        stderr=sp.PIPE,
        text=True,
    )
    try:
        ready = p.stdout.readline().strip()
        if ready != "READY":
            raise RuntimeError(f"driver did not initialize: {ready!r} {p.stderr.read()}")
        before = psutil.Process(p.pid).memory_info()
        p.stdin.write("\n")
        p.stdin.flush()
        line = p.stdout.readline().strip()
        if not line:
            raise RuntimeError(f"driver produced no result: {p.stderr.read()}")
        after = psutil.Process(p.pid).memory_info()
        p.stdin.write("\n")
        p.stdin.flush()
        p.wait(timeout=60)
        if p.returncode != 0:
            raise RuntimeError(f"driver failed: {p.stderr.read()}")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    fields = line.split("\t")
    if fields[0] == "error":
        return {"status": "error", "us": int(fields[1]), "error": fields[2]}
    if fields[0] != "ok" or len(fields) != 4:
        raise RuntimeError(f"bad result line: {line!r}")
    return {
        "status": "ok",
        "us": int(fields[1]),
        "cost": int(fields[2]),
        "path": fields[3],
        "peak_bytes": int(after.peak_wset),
        "base_peak_bytes": int(before.peak_wset),
        "base_rss_bytes": int(before.rss),
    }


def summarize(rows):
    print(
        "piece\tmodel\ttrials\tmedian_ms\tmedian_peak_mib\tmedian_base_peak_mib\tpeak_delta_mib"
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
                    row["error"]
                    for row in rows
                    if row["piece"] == piece and row["model"] == model
                ]
                print(f"{piece}\t{model}\terror\t{errors[0] if errors else ''}")
                continue
            us = statistics.median(row["us"] for row in samples)
            peak = statistics.median(row["peak_bytes"] for row in samples)
            base = statistics.median(row["base_peak_bytes"] for row in samples)
            delta = statistics.median(
                row["peak_bytes"] - row["base_peak_bytes"] for row in samples
            )
            print(
                f"{piece}\t{model}\t{len(samples)}\t{us / 1000:.3f}\t"
                f"{peak / 1048576:.3f}\t{base / 1048576:.3f}\t{delta / 1048576:.3f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", required=True, type=Path)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--trials", type=int, default=21)
    parser.add_argument("--output", type=Path, default=Path("bench/real_results.csv"))
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    for _, name, _ in PIECES:
        if not (args.examples / name).is_file():
            parser.error(f"missing example piece: {args.examples / name}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        exe, label = build(tmp, args.revision)
        print(f"binary_commit={label}", file=sys.stderr)
        rows = []
        for piece, name, mode in PIECES:
            data = tmp / f"{piece}.bin"
            n_right, n_left = prepare(exe, args.examples / name, data, mode)
            preflight = {model: sample(exe, data, model) for model in MODELS}
            if all(r["status"] == "error" for r in preflight.values()):
                for model in MODELS:
                    rows.append(
                        {
                            "piece": piece,
                            "mode": mode,
                            "notes": n_right + n_left,
                            "model": model,
                            "trial": -1,
                            "status": "error",
                            "us": "",
                            "peak_bytes": "",
                            "base_peak_bytes": "",
                            "cost": "",
                            "path": "",
                            "error": preflight[model]["error"],
                        }
                    )
                continue
            for model in MODELS:
                if preflight[model]["status"] != "ok":
                    raise RuntimeError(
                        f"{piece}: {model} preflight failed: {preflight[model]['error']}"
                    )
            ref_cost = preflight["bem"]["cost"]
            ref_path = preflight["bem"]["path"]
            if (preflight["bem2"]["cost"], preflight["bem2"]["path"]) != (
                ref_cost,
                ref_path,
            ):
                raise RuntimeError(f"{piece}: BEM-1/BEM-2 result mismatch")
            for trial in range(args.trials):
                order = MODELS if trial % 2 == 0 else MODELS[::-1]
                for model in order:
                    result = sample(exe, data, model)
                    if result["status"] != "ok":
                        raise RuntimeError(f"{piece}/{model}: {result['error']}")
                    if (result["cost"], result["path"]) != (ref_cost, ref_path):
                        raise RuntimeError(f"{piece}/{model}: result changed")
                    rows.append(
                        {
                            "piece": piece,
                            "mode": mode,
                            "notes": n_right + n_left,
                            "model": model,
                            "trial": trial,
                            "status": "ok",
                            "us": result["us"],
                            "peak_bytes": result["peak_bytes"],
                            "base_peak_bytes": result["base_peak_bytes"],
                            "cost": result["cost"],
                            "path": result["path"],
                            "error": "",
                        }
                    )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows)} rows to {args.output}", file=sys.stderr)
        summarize(rows)


if __name__ == "__main__":
    main()
