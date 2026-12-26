"""Development only: evaluate fixed-hand baselines."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean

from batch import measure
from compare import bootstrap, freeze_references, load_manifest
from pig import read
from predict import score

METRICS = ("general", "highest", "soft", "recombination")


def parse_crf_diagnostics(stderr):
    rows = [line[4:] for line in stderr.splitlines() if line.startswith("CRF ")]
    if len(rows) != 1:
        raise ValueError("expected exactly one CRF diagnostic")
    row = json.loads(rows[0])
    counts = {"iterations": (0, 30), "nodes": (1, 1_000_000),
              "edges": (0, 5_000_000)}
    objectives = ("initial_objective", "objective", "quantized_objective")
    if not isinstance(row, dict) or set(row) != set(counts) | set(objectives) | {"stop"}:
        raise ValueError("invalid CRF diagnostic schema")
    for key, (lo, hi) in counts.items():
        if type(row[key]) is not int or not lo <= row[key] <= hi:
            raise ValueError("invalid CRF diagnostic count")
    for key in objectives:
        if type(row[key]) not in (int, float) or not math.isfinite(row[key]):
            raise ValueError("invalid CRF objective")
    if row["stop"] not in ("iteration_limit", "no_improving_step"):
        raise ValueError("invalid CRF stop reason")
    if row["objective"] > row["initial_objective"]:
        raise ValueError("CRF objective increased")
    return row


def train_model(train, binary, model, crf=False, context=False, *, reference_digests=None):
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for piece, refs in sorted(train.items()):
            if (crf or context) and files:
                files.append("--next")
            _, frozen = freeze_references(piece, refs, reference_digests)
            keys = frozen[0][1]
            for ref, notes, labels in frozen:
                if notes != keys or any("_" in f for f in labels):
                    raise ValueError(f"{piece}: unaligned or substitution training reference")
                root = ET.fromstring(score(notes))
                for note, finger in zip(root.findall(".//note"), labels):
                    technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                    ET.SubElement(technical, "fingering").text = finger.lstrip("-")
                path = Path(tmp)/f"{len(files)}.xml"
                ET.ElementTree(root).write(path)
                files.append(path)
        result = subprocess.run([binary, "train-context" if context else "train-crf" if crf else "train", model, *files],
                                check=True, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE if crf or context else None,
                                encoding="utf-8", errors="replace")
        if context:
            rows = [line[8:] for line in result.stderr.splitlines() if line.startswith("CONTEXT ")]
            if len(rows) != 1:
                raise ValueError("expected exactly one CONTEXT diagnostic")
            row = json.loads(rows[0])
            if not isinstance(row, dict) or row.get("model_version") != "BEM-2-context-v1":
                raise ValueError("invalid context diagnostic")
            for key in ("initial_objective", "final_objective", "quantized_objective"):
                if type(row.get(key)) not in (int, float) or not math.isfinite(row[key]):
                    raise ValueError("invalid context objective")
            if row["final_objective"] > row["initial_objective"]:
                raise ValueError("context objective increased")
            return row
        return parse_crf_diagnostics(result.stderr) if crf else None


def develop(manifest, binary, model, crf_model=None, context_model=None):
    reference_digests = {}
    dataset, digest, train, validation = load_manifest(
        manifest, development=True, reference_digests=reference_digests)
    binary = binary.resolve(strict=True)
    before = hashlib.sha256(binary.read_bytes()).hexdigest()
    train_model(train, binary, model, reference_digests=reference_digests)
    # Capture each successful training artifact before starting another model.
    expected_model_digests = {"perceptron": hashlib.sha256(model.read_bytes()).hexdigest()}
    configs = {"classic": None, "bem": None, "perceptron": model}
    if crf_model is not None:
        diagnostics = train_model(train, binary, crf_model, crf=True, reference_digests=reference_digests)
        expected_model_digests["crf"] = hashlib.sha256(crf_model.read_bytes()).hexdigest()
        configs["crf"] = crf_model
    if context_model is not None:
        context_diagnostics = train_model(train, binary, context_model, context=True, reference_digests=reference_digests)
        expected_model_digests["context"] = hashlib.sha256(context_model.read_bytes()).hexdigest()
        configs["context"] = context_model
    report = measure(validation, binary, configs, reference_digests=reference_digests,
                     expected_model_digests=expected_model_digests)
    if context_model is not None:
        report["context_training"] = context_diagnostics
    if crf_model is not None:
        report["crf_training"] = diagnostics
    if before != report["binary_sha256"]:
        raise ValueError("binary changed during training")
    if load_manifest(manifest, development=True)[:2] != (dataset, digest):
        raise ValueError("development inputs changed")
    zero = dict.fromkeys(METRICS, 0.0)
    full = {piece: [row[m].get("scores", zero) for m in configs]
            for piece, row in report["pieces"].items()}
    common = {p: full[p] for p, row in report["pieces"].items()
              if all("scores" in row[m] for m in configs)}
    report.pop("paired")
    for name, rows in (("common", common), ("zero_on_failure", full)):
        means = {m: {k: mean(r[i][k] for r in rows.values()) for k in METRICS}
                 for i, m in enumerate(configs)} if rows else None
        intervals = {}
        if len(rows) >= 2:
            for i, m in enumerate(configs):
                if i != 1:
                    pairs = {p: [r[1], r[i]] for p, r in rows.items()}
                    intervals[m + "_minus_bem"] = bootstrap(pairs)
            if crf_model is not None:
                intervals["crf_minus_perceptron"] = bootstrap(
                    {p: [r[2], r[3]] for p, r in rows.items()})
            if context_model is not None:
                for baseline in ("perceptron", "crf"):
                    if baseline in configs:
                        j = list(configs).index(baseline)
                        intervals["context_minus_" + baseline] = bootstrap(
                            {p: [r[j], r[-1]] for p, r in rows.items()})
        report[name] = dict(count=len(rows), means=means, comparisons=intervals)
    return dict(protocol="development-context-v1" if context_model else "development-crf-v1" if crf_model else "development-v1", dataset=dataset, manifest_sha256=digest,
                train_pieces=len(train), **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--crf-model", type=Path)
    parser.add_argument("--context-model", type=Path)
    args = parser.parse_args()
    report = develop(args.manifest, args.binary, args.model, args.crf_model, args.context_model)
    print(json.dumps(report, indent=2))
    if report["paired_count"] != report["total"]:
        raise SystemExit(1)
