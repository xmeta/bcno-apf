"""Composition-held-out human-label evaluation with conservative fixed-hand windows."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from pianovam import audit, verify_upstream, read, align, labelled_segments, REVISION
from predict import score

PITCHES = ("C","C#","D","D#","E","F","F#","G","G#","A","A#","B")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def windows(notes, auto, human):
    # Human hand overrides automatic hand only at annotated notes.
    a = align(notes, auto)
    h = dict(align(notes, human, subset=True))
    merged = [(k, h[k] if h[k] is not None else v) for k,v in a]
    for segment in labelled_segments(merged):
        targets = [h[k] for k,_ in segment]
        if any(v is not None for v in targets):
            yield segment, targets

def evaluate_window(segment, targets, binary, model, timeout):
    keys = [(str(i), k[0], k[1], PITCHES[k[3]%12]+str(k[3]//12-1),
             "1" if v < 0 else "0") for i,(k,v) in enumerate(segment)]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"in.xml", Path(tmp)/"out.xml"
        src.write_bytes(score(keys))
        cmd = [str(binary), str(src), str(dst), "--strict"]
        if model is not None:
            cmd += ["--context-model", str(model)]
        start = time.perf_counter()
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=timeout)
            rows = ET.parse(dst).findall(".//note")
            if len(rows) != len(keys):
                raise ValueError("note count")
            original = ET.parse(src).findall(".//note")
            predictions = []
            for i,(row, key) in enumerate(zip(rows,keys)):
                marks = row.findall("notations/technical/fingering")
                if row.get("id") != f"n{i}" or len(marks) != 1 or marks[0].text not in ("1","2","3","4","5"):
                    raise ValueError("invalid prediction")
                for field in ("pitch/step", "pitch/alter", "pitch/octave", "duration", "staff"):
                    if row.findtext(field) != original[i].findtext(field):
                        raise ValueError("changed note identity")
                predictions.append(int(marks[0].text)*(-1 if key[4]=="1" else 1))
            return dict(status="ok", correct=sum(p==t for p,t in zip(predictions,targets) if t is not None),
                        seconds=time.perf_counter()-start)
        except subprocess.TimeoutExpired:
            status = "timeout"
        except subprocess.CalledProcessError:
            status = "nonzero_exit"
        except OSError:
            status = "io_error"
        except (ET.ParseError, ValueError):
            status = "invalid_output"
        return dict(status=status, correct=0, seconds=time.perf_counter()-start)

def evaluate(root, binary, models, timeout=30):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("positive timeout required")
    report = audit(root)
    verify_upstream(root, report)
    binary = binary.resolve()
    models = {k:v.resolve() if v is not None else None for k,v in models.items()}
    hashes = {k:digest(v) if v is not None else None for k,v in models.items()}
    binary_hash = digest(binary)
    rows = []
    total = 0
    for gt in sorted((root/"Fingering_GT").glob("*.tsv")):
        if report["splits"][gt.stem]["role"] == "train":
            raise ValueError("human recording in training split")
        files = {}
        notes = read(root/"TSV"/gt.name, False, files, root)
        auto = read(root/"Fingering"/gt.name, True, files, root)
        human = read(gt, True, files, root)
        if any(report["sha256"][k] != v for k,v in files.items()):
            raise ValueError("input changed")
        total += sum(v is not None for _,v in human)
        for i,(segment,targets) in enumerate(windows(notes,auto,human)):
            n = sum(v is not None for v in targets)
            row = dict(recording=gt.stem, window=i, labels=n, notes=len(segment), models={})
            for name, model in models.items():
                row["models"][name] = evaluate_window(segment,targets,binary,model,timeout)
            rows.append(row)
    if digest(binary)!=binary_hash or any(digest(v)!=hashes[k] for k,v in models.items() if v is not None):
        raise ValueError("binary or model changed")
    summary = summarize(rows, models, total)
    return dict(protocol="pianovam-human-fixed-hand-v1", revision=REVISION, binary_sha256=binary_hash,
                training_provenance_verified=False, model_sha256=hashes, source_sha256=report["sha256"], summary=summary, windows=rows)

def summarize(rows, models, total):
    retained = sum(r["labels"] for r in rows)
    summary = {}
    for name in models:
        correct = sum(r["models"][name]["correct"] for r in rows)
        covered = sum(r["labels"] for r in rows if r["models"][name]["status"]=="ok")
        summary[name] = dict(correct=correct, predicted_labels=covered, retained_labels=retained,
                             total_labels=total, conditional_accuracy=correct/covered if covered else None,
                             all_label_accuracy=correct/total if total else None,
                             seconds=sum(r["models"][name]["seconds"] for r in rows))
    return summary

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("binary",type=Path)
    p.add_argument("complete",type=Path)
    p.add_argument("combined",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=evaluate(args.root,args.binary,{"bem1":None,"complete":args.complete,"combined":args.combined})
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
