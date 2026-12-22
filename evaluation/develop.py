"""Development only: train once, evaluate three fixed-hand baselines."""
import argparse
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import mean

from batch import measure
from compare import bootstrap, load_manifest
from pig import read
from predict import score

METRICS = ("general", "highest", "soft", "recombination")


def train_model(train, binary, model):
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for piece, refs in sorted(train.items()):
            keys = read(refs[0])[0]
            for ref in refs:
                notes, labels = read(ref)
                if notes != keys or any("_" in f for f in labels):
                    raise ValueError(f"{piece}: unaligned or substitution training reference")
                root = ET.fromstring(score(notes))
                for note, finger in zip(root.findall(".//note"), labels):
                    technical = ET.SubElement(ET.SubElement(note, "notations"), "technical")
                    ET.SubElement(technical, "fingering").text = finger.lstrip("-")
                path = Path(tmp)/f"{len(files)}.xml"
                ET.ElementTree(root).write(path)
                files.append(path)
        subprocess.run([binary, "train", model, *files], check=True, stdout=subprocess.DEVNULL)


def develop(manifest, binary, model):
    dataset, digest, train, validation = load_manifest(manifest, development=True)
    binary = binary.resolve(strict=True)
    train_model(train, binary, model)
    configs = {"classic": None, "bem": None, "perceptron": model}
    report = measure(validation, binary, configs)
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
        report[name] = dict(count=len(rows), means=means, comparisons=intervals)
    return dict(protocol="development-v1", dataset=dataset, manifest_sha256=digest,
                train_pieces=len(train), **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    report = develop(args.manifest, args.binary, args.model)
    print(json.dumps(report, indent=2))
    if report["paired_count"] != report["total"]:
        raise SystemExit(1)
