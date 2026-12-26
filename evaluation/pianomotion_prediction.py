"""Aggregate recording-level guarded-final motion prediction errors."""
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from pianomotion_density import median

FIELDS = ("mse_intercept", "mse_density", "mse_extended")
STATUSES = ("ok", "guard_short", "short", "insufficient", "midi_rejected")


def summarize(source, replicates=10000, fields=FIELDS, pairs=None):
    rows = source["results"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty inventory")
    if type(replicates) is not int or replicates < 40:
        raise ValueError("invalid replicate count")
    seen, complete, statuses = set(), [], Counter()
    for row in rows:
        ident = row["record"]
        if not isinstance(ident, list) or len(ident) != 2 or any(type(x) is not str or not x for x in ident) or tuple(ident) in seen:
            raise ValueError("invalid recording")
        seen.add(tuple(ident))
        state = row["status"]
        if state not in STATUSES:
            raise ValueError("invalid status")
        statuses[state] += 1
        if state != "ok":
            if any(k in row for k in fields):
                raise ValueError("unexpected metrics")
            continue
        if type(row["count"]) is not int or row["count"] < 40:
            raise ValueError("insufficient support")
        for k in fields:
            v = row[k]
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("invalid MSE")
        complete.append(row)
    if not complete:
        raise ValueError("no complete recordings")
    complete.sort(key=lambda r: tuple(r["record"]))
    metrics = {k: {"mean": statistics.mean(r[k] for r in complete),
                   "median": median([r[k] for r in complete])} for k in fields}
    comparisons = []
    for a,b in (pairs if pairs is not None else ((fields[0],fields[1]),(fields[1],fields[2]),(fields[0],fields[2]))):
        d = [r[a]-r[b] for r in complete]
        rng = random.Random(42)
        boot = sorted(statistics.mean(rng.choices(d,k=len(d))) for _ in range(replicates))
        comparisons.append(dict(baseline=a,candidate=b,mean=statistics.mean(d),
            median=median(d),wins=sum(v>0 for v in d),ties=sum(v==0 for v in d),
            losses=sum(v<0 for v in d),ci95=[boot[max(0,math.ceil(.025*replicates)-1)],boot[math.ceil(.975*replicates)-1]]))
    return dict(inventory=len(rows),complete=len(complete),statuses=dict(sorted(statuses.items())),
                metrics=metrics,comparisons=comparisons,seed=42,replicates=replicates)


if __name__ == "__main__":
    raw=Path(sys.argv[1]).read_bytes()
    out=summarize(json.loads(raw))
    out["summary_sha256"]=hashlib.sha256(raw).hexdigest()
    out["pipeline_sha256"]=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
    print(json.dumps(out,indent=2,allow_nan=False))
