"""Aggregate matched density contrasts without publishing record identifiers."""
import hashlib
import json
import statistics
import math
from pianomotion_density import summarize, median
import sys
from pathlib import Path


def compare(sources):
    conditions = ("estimated", "zero", "fixed_minus_half")
    if len(sources) != 3:
        raise ValueError("three conditions required")
    maps = []
    for condition, source in zip(conditions, sources):
        if source.get("condition") != condition or source.get("protocol") != "density-v1":
            raise ValueError("condition or protocol mismatch")
        summarize(source)
        rows = source["results"]
        m = {}
        for row in rows:
            key = tuple(row["record"])
            if key in m:
                raise ValueError("duplicate recording")
            bins = row.get("bins", [])
            d = {b["low"]: b for b in bins}
            if len(d) != len(bins):
                raise ValueError("duplicate density")
            m[key] = d
        maps.append(m)
    if len(maps) != 3 or any(m.keys() != maps[0].keys() for m in maps):
        raise ValueError("recording inventories differ")
    ids = [r for r in sorted(maps[0]) if all({0, 1, 2, 4} <= m[r].keys() for m in maps)]
    if not ids:
        raise ValueError("empty common cohort")
    out = []
    for low in (1, 2, 4):
        for metric in ("left", "right", "paired"):
            for condition, m in zip(("estimated", "zero", "fixed_minus_half"), maps):
                v = [m[r][low][metric] - m[r][0][metric] for r in ids]
                if any(not math.isfinite(x) for x in v):
                    raise ValueError("nonfinite contrast")
                out.append(dict(low=low, metric=metric, condition=condition,
                                mean=statistics.mean(v), median=median(v),
                                positive=sum(x > 0 for x in v), negative=sum(x < 0 for x in v)))
    return dict(common_recordings=len(ids), inventory=len(maps[0]), excluded=len(maps[0])-len(ids), contrasts=out)


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    raw = [p.read_bytes() for p in paths]
    result = compare([json.loads(b) for b in raw])
    result["source_sha256"] = [hashlib.sha256(b).hexdigest() for b in raw]
    print(json.dumps(result, indent=2, allow_nan=False))
