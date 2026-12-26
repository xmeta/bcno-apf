"""Recording-level descriptive projection statistics; no hand labels."""
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

FIELDS = ("left_corr", "right_corr", "center_corr", "ordered_fraction")
STATUSES = ("ok", "guard_short", "short", "insufficient", "midi_rejected")


def summarize(source):
    rows = source["results"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty inventory")
    seen = set()
    status = Counter()
    complete = []
    for row in rows:
        ident = row["record"]
        if not isinstance(ident, list) or len(ident) != 2 or any(type(x) is not str or not x for x in ident) or tuple(ident) in seen:
            raise ValueError("invalid recording")
        seen.add(tuple(ident))
        state = row["status"]
        if state not in STATUSES:
            raise ValueError("invalid status")
        status[state] += 1
        if state != "ok":
            if any(k in row for k in FIELDS):
                raise ValueError("unexpected metrics")
            continue
        n = row["count"]
        if type(n) is not int or n < 0:
            raise ValueError("invalid count")
        for k in FIELDS:
            v = row[k]
            if v is None:
                continue
            if type(v) not in (int, float) or not math.isfinite(v) or not (-1 if k != "ordered_fraction" else 0) <= v <= 1:
                raise ValueError("invalid metric")
            if n < (1 if k == "ordered_fraction" else 40):
                raise ValueError("insufficient support")
        if all(row[k] is not None for k in FIELDS):
            complete.append(row)
    if not complete:
        raise ValueError("no complete recordings")
    metrics = {}
    for k in FIELDS:
        v = [r[k] for r in complete]
        metrics[k] = dict(mean=statistics.mean(v), median=statistics.median(v),
                          positive=sum(x > 0 for x in v), at_least_09=sum(x >= .9 for x in v))
    return dict(inventory=len(rows), statuses=dict(sorted(status.items())),
                complete=len(complete), excluded=len(rows)-len(complete), metrics=metrics)


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes()
    result = summarize(json.loads(raw))
    result["summary_sha256"] = hashlib.sha256(raw).hexdigest()
    result["pipeline_sha256"] = hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))
