"""Matched recording-level feature ablation."""
import hashlib
import json
import math
import sys
from pathlib import Path
from pianomotion_prediction import summarize

FIELDS = ("mse_density", "mse_span", "mse_shift", "mse_extended")
PAIRS = ((FIELDS[0], FIELDS[1]), (FIELDS[0], FIELDS[2]),
         (FIELDS[1], FIELDS[3]), (FIELDS[2], FIELDS[3]))


def compare(original, ablation, replicates=10000):
    summarize(original, 40)
    result = summarize(ablation, replicates, FIELDS, PAIRS)
    a = {tuple(r["record"]): r for r in original["results"]}
    b = {tuple(r["record"]): r for r in ablation["results"]}
    if a.keys() != b.keys():
        raise ValueError("inventory mismatch")
    maxima = {k: 0.0 for k in (FIELDS[0], FIELDS[3])}
    for key, row in a.items():
        other = b[key]
        if row["status"] != other["status"]:
            raise ValueError("status mismatch")
        if row["status"] != "ok":
            continue
        if row["count"] != other["count"]:
            raise ValueError("support count mismatch")
        for k in maxima:
            if not math.isclose(row[k], other[k], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("shared MSE mismatch")
            maxima[k] = max(maxima[k], abs(row[k]-other[k]))
    result["max_shared_mse_difference"] = maxima
    return result


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    raw = [p.read_bytes() for p in paths]
    out = compare(json.loads(raw[0]), json.loads(raw[1]))
    out["sha256"] = dict(zip(("original_summary", "ablation_summary", "ablation_pipeline"), (hashlib.sha256(v).hexdigest() for v in raw)))
    print(json.dumps(out, indent=2, allow_nan=False))
