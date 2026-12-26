"""Aggregate paired local rotation summaries by total onset density."""
import json
import math
import sys
from statistics import mean
from fractions import Fraction
from collections import Counter
import random
import hashlib
import platform
from pathlib import Path

STRATA = {0:1,1:2,2:4,4:8,8:1000000}

def median(values):
    a=sorted(values)
    n=len(a)
    return a[n//2] if n%2 else float((Fraction(a[n//2-1])+Fraction(a[n//2]))/2)

def summarize(source):
    rows=source["results"]
    if not isinstance(rows,list) or not rows:
        raise ValueError("empty cohort")
    seen=set()
    records=[]
    statuses=Counter()
    for row in rows:
        ident=row["record"]
        if not isinstance(ident,list) or len(ident)!=2 or any(type(v) is not str or not v for v in ident) or tuple(ident) in seen:
            raise ValueError("invalid or duplicate recording")
        seen.add(tuple(ident))
        bins={}
        if row["status"] not in ("ok","guard_short","short","insufficient","midi_rejected"):
            raise ValueError("unknown status")
        statuses[row["status"]]+=1
        if (row["status"]=="ok" and "bins" not in row) or not isinstance(row.get("bins",[]),list):
            raise ValueError("missing or invalid bins")
        for b in row.get("bins",[]):
            lo=b["low"]
            if row["status"]!="ok" or type(lo) is not int or lo not in STRATA or type(b["high"]) is not int or b["high"]!=STRATA[lo] or lo in bins or type(b["count"]) is not int or b["count"]<20:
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
    return {"statuses":dict(sorted(statuses.items())),"recordings":len(records),"all":aggregate(records,STRATA),"common_four_recordings":len(common),"common_four":aggregate(common,(0,1,2,4))}

def contrasts(source):
    summarize(source)
    cohort=[{b["low"]:b for b in r.get("bins",[])} for r in sorted(source["results"],key=lambda r:tuple(r["record"]))]
    cohort=[r for r in cohort if {0,1,2,4}<=r.keys()]
    rng=random.Random(42)
    out=[]
    for lo in (1,2,4):
        for k in ("left","right","paired"):
            d=[r[lo][k]-r[0][k] for r in cohort]
            n=len(d)
            if not n:
                continue
            if any(not math.isfinite(v) for v in d):
                raise ValueError("nonfinite contrast")
            boot=sorted(mean(d[rng.randrange(n)] for _ in range(n)) for _ in range(10000))
            out.append({"low":lo,"metric":k,"count":n,"mean":mean(d),"median":median(d),"ci95":[boot[249],boot[9749]],"wins":sum(v>0 for v in d),"ties":sum(v==0 for v in d),"losses":sum(v<0 for v in d)})
    return {"seed":42,"replicates":10000,"contrasts":out}

if __name__=="__main__":
    raw=Path(sys.argv[1]).read_bytes()
    source=json.loads(raw)
    out=summarize(source)
    out["private_summary_sha256"]=hashlib.sha256(raw).hexdigest()
    out["pipeline_sha256"]=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()
    out["python_version"]=platform.python_version()
    out["within_recording"]=contrasts(source)
    print(json.dumps(out,indent=2,allow_nan=False))
