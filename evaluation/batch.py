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

from compare import bootstrap, freeze_references, load_manifest
from pig import evaluate, evaluate_rows, read
from predict import predict


def run(manifest, binary, weights=None):
    reference_digests = {}
    dataset, digest, tests = load_manifest(manifest, reference_digests=reference_digests)
    result = measure(tests, binary, {"classic": None, "bem": weights},
                     reference_digests=reference_digests)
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


def snapshot_models(configurations, root, expected_model_digests=None):
    """Keep the exact bytes represented by the reported model hashes."""
    snapshots, digests = {}, {}
    if expected_model_digests is not None and set(expected_model_digests) != {
            model for model, path in configurations.items() if path is not None}:
        raise ValueError("expected model digest set mismatch")
    for index, (model, path) in enumerate(configurations.items()):
        if path is None:
            snapshots[model] = None
            continue
        raw = path.read_bytes()
        digests[model] = hashlib.sha256(raw).hexdigest()
        if (expected_model_digests is not None
                and digests[model] != expected_model_digests[model]):
            raise ValueError(f"{model}: model changed after training capture")
        destination = root / str(index)
        destination.mkdir()
        destination = destination / path.name
        destination.write_bytes(raw)
        snapshots[model] = destination
    return snapshots, digests


def measure(tests, binary, configurations, *, reference_digests=None,
            expected_model_digests=None):
    binary = binary.resolve(strict=True)
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as model_tmp:
        snapshots, weights = snapshot_models(configurations, Path(model_tmp), expected_model_digests)
        return measure_snapshots(tests, binary, binary_hash, configurations,
                                 snapshots, weights, reference_digests)


def measure_snapshots(tests, binary, binary_hash, configurations,
                      snapshots, weights, reference_digests):
    def hashes(paths):
        return {m: hashlib.sha256(w.read_bytes()).hexdigest()
                for m, w in paths.items() if w is not None}

    models = tuple(configurations)
    rows, paired = {}, {}
    timings = {m: [] for m in models}
    for i, (piece, refs) in enumerate(sorted(tests.items())):
        raw, frozen = freeze_references(piece, refs, reference_digests)
        keys = frozen[0][1]
        if any(other != keys for _, other, _ in frozen[1:]):
            raise ValueError(f"{piece}: fixed-hand references disagree on notes or hands")
        # Snapshot first reference once outside the timed interval. All models
        # still parse and convert the same source from disk inside predict().
        with tempfile.TemporaryDirectory() as input_tmp:
            source = Path(input_tmp) / "input.txt"
            source.write_bytes(raw)
            row = rows[piece] = {}
            for model in (models if i % 2 == 0 else models[::-1]):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp) / "prediction.txt"
                    start = time.perf_counter_ns()
                    try:
                        if model == "context":
                            predict(source, out, binary, context_model=snapshots[model])
                        else:
                            predict(source, out, binary, model == "classic",
                                    snapshots[model])
                    except (ValueError, subprocess.CalledProcessError) as exc:
                        row[model] = {"failure": str(exc) if isinstance(exc, ValueError)
                                      else f"CLI exit {exc.returncode}"}
                        continue
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    row[model] = {"ms": elapsed, "scores": evaluate_rows(*read(out), frozen)}
                    timings[model].append(elapsed)
        if all("scores" in row[m] for m in models):
            paired[piece] = [row[m]["scores"] for m in models]

    summary = {}
    for model, values in timings.items():
        failures = len(tests) - len(values)
        summary[model] = dict(failures=failures, failure_rate=failures/len(tests),
                              **timing_percentiles(values))
    if (hashlib.sha256(binary.read_bytes()).hexdigest() != binary_hash
            or hashes(configurations) != weights
            or hashes(snapshots) != weights):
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
