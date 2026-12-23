"""Export only recording-level aggregate statistics, never record IDs."""
import json
import math
import sys
from pathlib import Path
from statistics import median


def aggregate(source):
    rows = source["records"]
    eligible = [r for r in rows if min(h["pairs"] for h in r["hands"]) >= 100]
    if not eligible:
        raise ValueError("no eligible recordings")
    result = {"recordings": len(rows), "eligible_recordings": len(eligible),
              "minimum_pairs_per_hand": 100}
    for key in ("local_median", "local_p95"):
        l, r = ([float(row["hands"][i][key]) for row in eligible] for i in (0,1))
        if not all(math.isfinite(v) and v >= 0 for v in l+r):
            raise ValueError("invalid speed")
        d = [a-b for a,b in zip(l,r)]
        result[key] = {"left": median(l), "right": median(r),
                       "median_difference": median(d),
                       "positive": sum(v>0 for v in d),
                       "negative": sum(v<0 for v in d),
                       "zero": sum(v==0 for v in d)}
    if all("paired_local_delta_median" in row for row in eligible):
        d = [float(row["paired_local_delta_median"]) for row in eligible]
        if not all(map(math.isfinite,d)):
            raise ValueError("invalid difference")
        result["paired_difference"] = {"median": median(d),
            "positive": sum(v>0 for v in d), "negative": sum(v<0 for v in d),
            "zero": sum(v==0 for v in d)}
    return result


if __name__ == "__main__":
    source = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
    print(json.dumps(aggregate(source), indent=2, allow_nan=False))
