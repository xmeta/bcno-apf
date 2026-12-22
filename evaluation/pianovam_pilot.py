"""Run a bounded, deterministic training-only feasibility pilot."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path


def failure_event(diagnostic):
    """Parse the optional normalized first-empty-frontier suffix."""
    match = re.search(r"no feasible training path; start=([0-9]+) end=([0-9]+) onset=([0-9]+) prior_states=([0-9]+) candidates=([0-9]+)(?: occupied=([0-9]+) geometry=([0-9]+))?\s*$", diagnostic)
    if match is None:
        return None
    start, end, onset, prior, candidates = map(int, match.groups()[:5])
    if end <= start or prior == 0:
        return None
    result = dict(start=start, end=end, onset=onset, prior_states=prior, candidates=candidates)
    if match[6] is not None:
        occupied, geometry = int(match[6]), int(match[7])
        if occupied + geometry != prior * candidates:
            return None
        result.update(occupied=occupied, geometry=geometry)
    return result


def summarize(results):
    """Account for every selected window and note, including failures."""
    totals = defaultdict(lambda: dict(windows=0, notes=0))
    recordings = defaultdict(lambda: defaultdict(lambda: dict(windows=0, notes=0)))
    for row in results:
        for bucket in (totals[row["status"]], recordings[row["recording"]][row["status"]]):
            bucket["windows"] += 1
            bucket["notes"] += row["notes"]
    return dict(by_status=dict(totals), by_recording={k:dict(v) for k,v in recordings.items()})


def pilot(root, binary, count=32, timeout=30, check_only=False):
    if not isinstance(count,int) or count <= 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid count or timeout")
    manifest_bytes = (root/"manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    windows = manifest["windows"]
    names = [w["file"] for w in windows]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r"window-[0-9]+\.xml",n) for n in names):
        raise ValueError("empty, duplicate or invalid window paths")
    if any(type(w["notes"]) is not int or w["notes"] <= 0 for w in windows):
        raise ValueError("invalid note count")
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    rows = sorted(manifest["windows"], key=lambda w: hashlib.sha256(w["file"].encode()).hexdigest())[:count]
    results = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        for row in rows:
            name = row["file"]
            if Path(name).name != name or not name.startswith("window-") or not name.endswith(".xml"):
                raise ValueError("invalid window path")
            source = root/name
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError("window hash mismatch")
            model = Path(tmp)/"model"
            snapshot = Path(tmp)/"input.xml"
            snapshot.write_bytes(data)
            returncode = None
            stage = hand = reason = None
            start = time.monotonic()
            try:
                command = [str(binary.resolve()), "check-context", str(snapshot.resolve())] if check_only else [str(binary.resolve()), "train-context", str(model), str(snapshot.resolve())]
                proc = subprocess.run(command,
                                      capture_output=True, timeout=timeout)
                returncode = proc.returncode
                status = "exit_zero" if proc.returncode == 0 else "failed"
                diagnostic = proc.stderr.decode("utf-8", errors="replace")
                if check_only:
                    if returncode == 0 and proc.stdout.strip() == b"CONTEXT_CHECK feasible":
                        status = "feasible"
                    elif returncode != 0:
                        match = re.search(r"(free|reference [0-9]+) hand ([12]): (no feasible training path|training transition limit reached|training state limit reached)", diagnostic)
                        if match:
                            stage, hand, reason = match.groups()
                            status = ("free_infeasible" if stage == "free" else "reference_infeasible") if reason == "no feasible training path" else "resource_limit"
                elif returncode == 0:
                    try:
                        lines = [line[8:] for line in diagnostic.splitlines() if line.startswith("CONTEXT ")]
                        d = json.loads(lines[0]) if len(lines)==1 else {}
                        if isinstance(d,dict) and model.is_file() and model.stat().st_size and d.get("scores")==1 and d.get("model_version")=="BEM-2-context-v1" and all(math.isfinite(d[k]) for k in ("initial_objective","final_objective","quantized_objective")):
                            status = "success"
                    except (ValueError, KeyError, TypeError):
                        pass
                if not check_only and proc.returncode != 0 and "no feasible training path" in diagnostic:
                    status = "infeasible"
            except subprocess.TimeoutExpired:
                status, diagnostic = "timeout", ""
            results.append(dict(file=name, recording=row.get("recording","unknown"), notes=row["notes"], status=status,
                                stage=stage, hand=hand, reason=reason,
                                failure_event=failure_event(diagnostic) if status in ("free_infeasible","reference_infeasible") else None,
                                seconds=time.monotonic()-start, returncode=returncode, diagnostic=diagnostic))
            model.unlink(missing_ok=True)
    if hashlib.sha256(binary.read_bytes()).hexdigest() != binary_hash:
        raise ValueError("binary changed")
    return dict(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), binary_sha256=binary_hash,
                revision=manifest.get("revision"), selection="sha256-filename", requested=count,
                actual=len(rows), timeout=timeout, mode="check" if check_only else "train", summary=summarize(results), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    print(json.dumps(pilot(args.root,args.binary,args.count,args.timeout,args.check_only),indent=2))
