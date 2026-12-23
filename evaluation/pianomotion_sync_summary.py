"""Aggregate matched final-interval synchronization scores without record IDs."""
import json
import math
import sys
from pathlib import Path
import numpy as np

KEYS = ("final", "final_zero", "final_v5", "final_fixed")

def summarize(source):
    rows = source["results"]
    seen = set()
    complete = []
    for row in rows:
        ident = tuple(row["record"])
        if len(ident) != 2 or any(type(x) is not str or not x for x in ident) or ident in seen:
            raise ValueError("invalid or duplicate recording")
        seen.add(ident)
        for k in KEYS:
            v = row.get(k)
            if v is not None and (type(v) not in (float,int) or not math.isfinite(v) or abs(v)>1):
                raise ValueError("invalid correlation")
        if all(row.get(k) is not None for k in KEYS):
            complete.append(row)
    rng = np.random.default_rng(42)
    out = {"recordings":len(rows),"bootstrap_replicates":10000,"seed":42}
    for label, subset in (("all",complete),("screened",[r for r in complete if r["margin"]>=.05 and r["null_n"]>=10 and (1+r["null_exceed"])/(1+r["null_n"])<=.1])):
        if not subset:
            out[label] = {"count":0}
            continue
        a = np.array([[r[k] for k in KEYS] for r in subset])
        result = {"count":len(a),"mean_correlation":dict(zip(KEYS,a.mean(axis=0).tolist())),"comparisons":{}}
        for i,k in enumerate(KEYS[1:],1):
            d = a[:,0]-a[:,i]
            boot = d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
            result["comparisons"][k] = {"mean":float(d.mean()),"median":float(np.median(d)),"wins":int((d>0).sum()),"ties":int((d==0).sum()),"losses":int((d<0).sum()),"ci95":np.quantile(boot,[.025,.975]).tolist()}
        out[label]=result
    return out

if __name__=="__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))),indent=2,allow_nan=False))
