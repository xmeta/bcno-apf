"""Run both fixed-hand solvers on all test pieces of a frozen manifest."""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import tempfile
import time
from pathlib import Path

from compare import bootstrap, load_manifest
from pig import evaluate, read
from predict import predict


def run(manifest, binary, weights=None):
    dataset, digest, tests = load_manifest(manifest)
    result = measure(tests, binary, {"classic": None, "bem": weights})
    if load_manifest(manifest)[:2] != (dataset, digest):
        raise ValueError("evaluation inputs changed during run")
    return dict(dataset=dataset, manifest_sha256=digest, **result)


def timing_percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {f"p{q}_ms": ordered[math.ceil(len(ordered)*q/100)-1]
            for q in (50, 95)}


def common_timings(rows, models):
    """End-to-end timing percentiles on the same all-model-success cohort."""
    eligible = [r for r in rows.values() if all("scores" in r[m] for m in models)]
    return {m: timing_percentiles(r[m]["ms"] for r in eligible) for m in models}


def measure(tests, binary, configurations):
    binary = binary.resolve(strict=True)
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    def hashes():
        return {m: hashlib.sha256(w.read_bytes()).hexdigest()
                for m, w in configurations.items() if w is not None}

    weights = hashes()
    models = tuple(configurations)
    rows, paired = {}, {}
    timings = {m: [] for m in models}
    for i, (piece, refs) in enumerate(sorted(tests.items())):
        keys, _ = read(refs[0])
        if any(read(path)[0] != keys for path in refs[1:]):
            raise ValueError(f"{piece}: fixed-hand references disagree on notes or hands")
        row = rows[piece] = {}
        for model in (models if i % 2 == 0 else models[::-1]):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "prediction.txt"
                start = time.perf_counter_ns()
                try:
                    if model == "context":
                        predict(refs[0], out, binary, context_model=configurations[model])
                    else:
                        predict(refs[0], out, binary, model == "classic",
                                configurations[model])
                except (ValueError, subprocess.CalledProcessError) as exc:
                    row[model] = {"failure": str(exc) if isinstance(exc, ValueError)
                                  else f"CLI exit {exc.returncode}"}
                    continue
                elapsed = (time.perf_counter_ns() - start) / 1e6
                row[model] = {"ms": elapsed, "scores": evaluate(out, refs)}
                timings[model].append(elapsed)
        if all("scores" in row[m] for m in models):
            paired[piece] = [row[m]["scores"] for m in models]

    summary = {}
    for model, values in timings.items():
        failures = len(tests) - len(values)
        summary[model] = dict(failures=failures, failure_rate=failures/len(tests),
                              **timing_percentiles(values))
    if (hashlib.sha256(binary.read_bytes()).hexdigest() != binary_hash
            or hashes() != weights):
        raise ValueError("evaluation inputs changed during run")
    return dict(binary_sha256=binary_hash,
                weights_sha256=next(iter(weights.values())) if len(weights) == 1 else None,
                model_hashes=weights,
                system=platform.platform(), processor=platform.processor(),
                total=len(tests), paired_count=len(paired), models=summary, pieces=rows,
                paired_timing_ms=common_timings(rows, models),
                paired=bootstrap(paired) if len(models) == 2 and len(paired) >= 2 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    report = run(args.manifest, args.binary, args.weights)
    print(json.dumps(report, indent=2))
    if report["paired_count"] < report["total"]:
        raise SystemExit(1)
