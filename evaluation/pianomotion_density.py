"""Aggregate paired local rotation summaries by total onset density."""
import json
import math
import sys
from statistics import median
from pathlib import Path

STRATA = {0:1,1:2,2:4,4:8,8:1000000}

def summarize(source):
    rows=source["results"]
    if not isinstance(rows,list) or not rows:
        raise ValueError("empty cohort")
    seen=set()
    records=[]
    for row in rows:
        ident=row["record"]
        if not isinstance(ident,list) or len(ident)!=2 or any(type(v) is not str or not v for v in ident) or tuple(ident) in seen:
            raise ValueError("invalid or duplicate recording")
        seen.add(tuple(ident))
        bins={}
        if row["status"] not in ("ok","guard_short","short","insufficient","midi_rejected"):
            raise ValueError("unknown status")
        for b in row.get("bins",[]):
            lo=b["low"]
            if row["status"]!="ok" or type(lo) is not int or lo not in STRATA or b["high"]!=STRATA[lo] or lo in bins or type(b["count"]) is not int or b["count"]<20:
                raise ValueError("invalid stratum")
            for k in ("left","right","paired"):
                v=b[k]
                if type(v) not in (int,float) or not math.isfinite(v) or (k!="paired" and v<0):
                    raise ValueError("invalid rotation summary")
            bins[lo]=b
        records.append(bins)
    common=[r for r in records if {0,1,2,4}<=r.keys()]
    def aggregate(cohort,levels):
        result=[]
        for lo in levels:
            b=[r[lo] for r in cohort if lo in r]
            result.append({"low":lo,"high":STRATA[lo],"recordings":len(b),"bins":sum(v["count"] for v in b),"median":{k:median(v[k] for v in b) if b else None for k in ("left","right","paired")}})
        return result
    return {"recordings":len(records),"all":aggregate(records,STRATA),"common_four_recordings":len(common),"common_four":aggregate(common,(0,1,2,4))}

if __name__=="__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))),indent=2,allow_nan=False))
