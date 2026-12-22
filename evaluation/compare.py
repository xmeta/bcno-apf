"""Compare two complete sets of predictions using a frozen reference manifest."""
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import mean

from pig import evaluate, read


def load_manifest(manifest, *, development=False):
    raw = manifest.read_bytes()
    data = json.loads(raw)
    if data["version"] != 1 or not data["dataset"]:
        raise ValueError("unknown manifest")
    if development and any(p["split"] not in ("train", "validation") for p in data["pieces"]):
        raise ValueError("development manifest must exclude test pieces")
    train = {}
    seen, hashes, rows = set(), set(), {}
    scores = {}
    for entry in data["pieces"]:
        piece = entry["id"]
        if not piece or piece in seen or Path(piece).name != piece:
            raise ValueError("invalid or repeated piece ID")
        seen.add(piece)
        split = entry["split"]
        if split not in ("train", "validation", "test"):
            raise ValueError("unknown split")
        refs = []
        for item in entry["references"]:
            path = manifest.parent / item["file"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != item["sha256"] or digest in hashes:
                raise ValueError(f"{piece}: changed or duplicated reference")
            notes, _ = read(path)
            score = tuple(sorted((on, off, pitch) for _, on, off, pitch, _ in notes))
            if scores.setdefault(score, piece) != piece:
                raise ValueError(f"{piece}: note sequence also in {scores[score]}")
            hashes.add(digest)
            refs.append(path)
        if not refs:
            raise ValueError("empty reference set")
        if development:
            (train if split == "train" else rows)[piece] = refs
        elif split == "test":
            rows[piece] = refs
    if development:
        if not train or not rows:
            raise ValueError("need train and validation pieces")
        return data["dataset"], hashlib.sha256(raw).hexdigest(), train, rows
    if not rows:
        raise ValueError("no test pieces")
    return data["dataset"], hashlib.sha256(raw).hexdigest(), rows


def compare(manifest, base, candidate, seed=42, trials=10000):
    dataset, digest, tests = load_manifest(manifest)
    rows = {piece: [evaluate(folder / (piece + ".txt"), refs)
                    for folder in (base, candidate)]
            for piece, refs in tests.items()}
    return dict(dataset=dataset, manifest_sha256=digest, **bootstrap(rows, seed, trials))


def bootstrap(rows, seed=42, trials=10000):
    if len(rows) < 2:
        raise ValueError("need at least two test pieces")
    keys = sorted(rows)
    rng = random.Random(seed)
    metrics = rows[keys[0]][0].keys()
    deltas = {k: [rows[p][1][k] - rows[p][0][k] for p in keys] for k in metrics}
    samples = {k: [] for k in metrics}
    for _ in range(trials):
        indices = rng.choices(range(len(keys)), k=len(keys))
        for k in metrics:
            samples[k].append(sum(deltas[k][i] for i in indices) / len(keys))
    summary = {}
    for k, values in samples.items():
        values.sort()
        summary[k] = dict(delta=mean(deltas[k]),
                          ci95=[values[int((trials-1)*q)] for q in (.025, .975)])
    return dict(seed=seed, trials=trials, pieces=rows, summary=summary)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: compare.py MANIFEST BASE_DIR CANDIDATE_DIR")
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
