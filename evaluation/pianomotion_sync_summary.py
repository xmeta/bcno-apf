"""Aggregate matched final-interval synchronization scores without record IDs."""
import json
import math
import sys
from pathlib import Path
import random
from statistics import median, mean

KEYS = ("final", "final_zero", "final_v5", "final_fixed")

def summarize(source):
    rows = source["results"]
    if not isinstance(rows,list) or not rows:
        raise ValueError("expected nonempty records")
    seen = set()
    complete = []
    for row in rows:
        if not isinstance(row["record"],(list,tuple)):
            raise ValueError("invalid record container")
        ident = tuple(row["record"])
        if len(ident) != 2 or any(type(x) is not str or not x for x in ident) or ident in seen:
            raise ValueError("invalid or duplicate recording")
        seen.add(ident)
        for k in KEYS:
            v = row.get(k)
            if v is not None and (type(v) not in (float,int) or not math.isfinite(v) or abs(v)>1):
                raise ValueError("invalid correlation")
        if row.get("status") == "ok":
            if any(k not in row for k in KEYS):
                raise ValueError("missing score field")
            m,n,e = (row.get(k) for k in ("margin","null_n","null_exceed"))
            if type(m) not in (int,float) or not math.isfinite(m) or not 0<=m<=2:
                raise ValueError("invalid margin")
            if type(n) is not int or n<0 or (e is None and n!=0) or (e is not None and (type(e) is not int or not 0<=e<=n)):
                raise ValueError("invalid null counts")
            if all(row[k] is not None for k in KEYS):
                complete.append(row)
        elif row.get("status") not in ("guard_short","short","insufficient","midi_rejected") or any(row.get(k) is not None for k in KEYS):
            raise ValueError("invalid status or unexpected scores")
    complete.sort(key=lambda r:tuple(r["record"]))
    rng = random.Random(42)
    out = {"recordings":len(rows),"bootstrap_replicates":10000,"seed":42,"bootstrap_rng":"Python random.Random (MT19937)"}
    for label, subset in (("all",complete),("screened",[r for r in complete if r["margin"]>=.05 and r["null_n"]>=10 and r["null_exceed"] is not None and (1+r["null_exceed"])/(1+r["null_n"])<=.1])):
        if not subset:
            out[label] = {"count":0}
            continue
        n = len(subset)
        result = {"count":n,"mean_correlation":{k:mean(r[k] for r in subset) for k in KEYS},"comparisons":{}}
        for k in KEYS[1:]:
            d = [r["final"]-r[k] for r in subset]
            boot = sorted(sum(d[rng.randrange(n)] for _ in range(n))/n for _ in range(10000))
            def quantile(q):
                pos = q*(len(boot)-1)
                lo = int(pos)
                return boot[lo]+(pos-lo)*(boot[min(lo+1,len(boot)-1)]-boot[lo])
            result["comparisons"][k] = {"mean":mean(d),"median":median(d),"wins":sum(v>0 for v in d),"ties":sum(v==0 for v in d),"losses":sum(v<0 for v in d),"ci95":[quantile(.025),quantile(.975)]}
        out[label]=result
    return out

if __name__=="__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))),indent=2,allow_nan=False))
