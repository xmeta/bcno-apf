import json
import math
import sys
from pathlib import Path
from fractions import Fraction

def median(values):
    a=sorted(values); n=len(a)
    return a[n//2] if n%2 else float((Fraction(a[n//2-1])+Fraction(a[n//2]))/2)

def number(v, signed=False):
    if type(v) not in (int,float):
        raise ValueError("invalid numeric type")
    try:
        v=float(v)
    except OverflowError as e:
        raise ValueError("numeric overflow") from e
    if not math.isfinite(v) or (not signed and v<0):
        raise ValueError("invalid numeric range")
    return v

def aggregate(source, mode):
    if mode not in ("individual_support","common_support"):
        raise ValueError("invalid support mode")
    rows=source["records"]
    seen=set(); eligible=[]
    for row in rows:
        ident=row["record"]
        if not isinstance(ident,(list,tuple)) or len(ident)!=2 or any(type(x) is not str or not x for x in ident):
            raise ValueError("invalid recording identity")
        ident=tuple(ident)
        if ident in seen:
            raise ValueError("duplicate recording")
        seen.add(ident)
        hands=row["hands"]
        if not isinstance(hands,list) or len(hands)!=2:
            raise ValueError("expected left and right hands")
        for h in hands:
            n=h["pairs"]
            if type(n) is not int or n<0:
                raise ValueError("invalid pair count")
            if n:
                if number(h["local_p95"])<number(h["local_median"]):
                    raise ValueError("invalid quantile order")
            elif h["local_median"] is not None or h["local_p95"] is not None:
                raise ValueError("nonempty statistic without pairs")
        if mode=="common_support":
            if hands[0]["pairs"]!=hands[1]["pairs"] or "paired_local_delta_median" not in row:
                raise ValueError("invalid common support")
            if hands[0]["pairs"]:
                number(row["paired_local_delta_median"],True)
            elif row["paired_local_delta_median"] is not None:
                raise ValueError("unexpected paired difference")
        elif "paired_local_delta_median" in row:
            raise ValueError("unexpected paired statistic")
        if min(h["pairs"] for h in hands)>=100:
            eligible.append(row)
    if not eligible:
        raise ValueError("no eligible recordings")
    result={"recordings":len(rows),"eligible_recordings":len(eligible),"minimum_pairs_per_hand":100}
    def summary(d):
        return {"median":median(d),"positive":sum(v>0 for v in d),"negative":sum(v<0 for v in d),"zero":sum(v==0 for v in d)}
    for key in ("local_median","local_p95"):
        l,r=([number(row["hands"][i][key]) for row in eligible] for i in (0,1))
        d=summary([a-b for a,b in zip(l,r)])
        d["median_difference"]=d.pop("median")
        result[key]={"left":median(l),"right":median(r),**d}
    if mode=="common_support":
        result["paired_difference"]=summary([number(row["paired_local_delta_median"],True) for row in eligible])
    return result

if __name__=="__main__":
    source=json.loads(Path(sys.argv[2]).read_text(encoding="utf-8-sig"))
    print(json.dumps(aggregate(source,sys.argv[1]),indent=2,allow_nan=False))
