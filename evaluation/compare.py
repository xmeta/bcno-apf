"""Compare two complete sets of predictions using a frozen reference manifest."""
import hashlib
import json
import random
import sys
from pathlib import Path
from fractions import Fraction
from statistics import mean

from pig import evaluate, evaluate_rows, parse, read


def relative_score(notes):
    """Exact relative differences of parsed-float decimal strings, not raw times."""
    origin = min(Fraction(str(on)) for _, on, _, _, _ in notes)

    def midi(pitch):
        return (12 * (int(pitch[-1]) + 1) + "C D EF G A B".index(pitch[0])
                + pitch.count("#") - pitch.count("b"))

    return tuple(sorted((Fraction(str(on)) - origin, Fraction(str(off)) - origin,
                         midi(pitch)) for _, on, off, pitch, _ in notes))


def relative_alias_groups(groups):
    pairs = {tuple(sorted(items)) for items in groups.values() if len(items) > 1}
    return [[{"id": p, "split": s} for p, s in group] for group in sorted(pairs)]


def unique_manifest_object(pairs):
    """Refuse ambiguous JSON objects, including nested split and hash fields."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate manifest JSON field")
        result[key] = value
    return result


def load_manifest(manifest, *, development=False, alias_report=None, reference_digests=None):
    raw = manifest.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique_manifest_object)
    if data["version"] != 1 or not data["dataset"]:
        raise ValueError("unknown manifest")
    if development and any(p["split"] not in ("train", "validation") for p in data["pieces"]):
        raise ValueError("development manifest must exclude test pieces")
    train = {}
    seen, hashes, rows = set(), set(), {}
    scores = {}
    relative = {}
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
            raw_reference = path.read_bytes()
            digest = hashlib.sha256(raw_reference).hexdigest()
            if digest != item["sha256"] or digest in hashes:
                raise ValueError(f"{piece}: changed or duplicated reference")
            notes, _ = parse(raw_reference.decode("utf-8-sig"), path)
            score = tuple(sorted((on, off, pitch) for _, on, off, pitch, _ in notes))
            if scores.setdefault(score, piece) != piece:
                raise ValueError(f"{piece}: note sequence also in {scores[score]}")
            if alias_report is not None:
                relative.setdefault(relative_score(notes), set()).add((piece, split))
            hashes.add(digest)
            if reference_digests is not None and (development or split == "test"):
                reference_digests[path] = digest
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
        if alias_report is not None:
            alias_report.extend(relative_alias_groups(relative))
        return data["dataset"], hashlib.sha256(raw).hexdigest(), train, rows
    if not rows:
        raise ValueError("no test pieces")
    if alias_report is not None:
        alias_report.extend(relative_alias_groups(relative))
    return data["dataset"], hashlib.sha256(raw).hexdigest(), rows


def freeze_references(piece, refs, reference_digests=None):
    """Read each piece's references once; retain its first exact source bytes."""
    frozen = []
    first = None
    for path in refs:
        raw = path.read_bytes()
        if (reference_digests is not None
                and hashlib.sha256(raw).hexdigest() != reference_digests[path]):
            raise ValueError(f"{piece}: changed reference")
        if first is None:
            first = raw
        frozen.append((path, *parse(raw.decode("utf-8-sig"), path)))
    return first, frozen


def compare(manifest, base, candidate, seed=42, trials=10000, *, prediction_digests=False):
    reference_digests = {}
    dataset, digest, tests = load_manifest(manifest, reference_digests=reference_digests)
    rows = {}
    if not prediction_digests:
        for piece, refs in tests.items():
            # Keep only one piece's verified parsed references, shared by both models.
            _, frozen = freeze_references(piece, refs, reference_digests)
            rows[piece] = [evaluate_rows(*read(folder / (piece + ".txt")), frozen)
                           for folder in (base, candidate)]
        return dict(dataset=dataset, manifest_sha256=digest, **bootstrap(rows, seed, trials))

    prediction_sha256 = {}
    for piece, refs in tests.items():
        _, frozen = freeze_references(piece, refs, reference_digests)
        rows[piece], prediction_sha256[piece] = [], {}
        for role, folder in (("baseline", base), ("candidate", candidate)):
            path = folder / (piece + ".txt")
            raw = path.read_bytes()
            prediction_sha256[piece][role] = hashlib.sha256(raw).hexdigest()
            # Match read_text(encoding="utf-8-sig") universal newlines while
            # parsing exactly the bytes whose digest was just recorded.
            decoded = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            rows[piece].append(evaluate_rows(*parse(decoded, path), frozen))
    result = dict(dataset=dataset, manifest_sha256=digest, **bootstrap(rows, seed, trials))
    result["prediction_sha256"] = prediction_sha256
    return result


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
    if len(sys.argv) == 3 and sys.argv[1] == "--audit-aliases":
        groups = []
        dataset, digest, _ = load_manifest(Path(sys.argv[2]), alias_report=groups)
        cross_split = [group for group in groups
                       if len({row["split"] for row in group}) > 1]
        print(json.dumps({"dataset": dataset, "manifest_sha256": digest,
                          "relative_alias_groups": groups,
                          "cross_split_alias_groups": cross_split,
                          "cross_split_group_count": len(cross_split),
                          "note": ("Diagnostic only: grouped IDs have matching relative "
                                   "parsed-float decimal times and MIDI pitches. "
                                   "Same-split groups are not cross-split leakage; "
                                   "neither grouping nor absence proves composition identity "
                                   "or disjointness.")}, indent=2))
        sys.exit(0)
    if len(sys.argv) == 5 and sys.argv[1] == "--prediction-digests":
        print(json.dumps(compare(*map(Path, sys.argv[2:]), prediction_digests=True), indent=2))
        sys.exit(0)
    if len(sys.argv) != 4:
        sys.exit("usage: compare.py [--prediction-digests] MANIFEST BASE_DIR CANDIDATE_DIR | --audit-aliases MANIFEST")
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
