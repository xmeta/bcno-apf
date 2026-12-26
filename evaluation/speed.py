"""Compare CPU time, peak memory and output of two BCNO-APF binaries.

Scores are synthetic and seeded. Runs alternate between the binaries, and every
output of every CPU and separate memory repetition must be byte-identical for\nits condition. Linux only (os.wait4 and /proc); sampled VmHWM is a lower\nbound, and CPU time is not wall time. Samples are in per-binary trial order,\np95 uses the nearest rank, and the maximum sampled peak is retained.
A per-trial direct-child wall deadline aborts, kills and reaps the child rather
than recording a partial sample; it is not a process-tree or hard OS guarantee.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from external import digest, name
from predict import score


def chords(attacks=1000, seed=1):
    """Attacks 0.2 s apart with one to three notes, some held into the next two."""
    rng, rows, sounding = random.Random(seed), [], {}
    for i in range(attacks):
        size, low = rng.choice((1, 1, 1, 2, 3)), rng.randint(55, 75)
        length = [rng.choice((1.0, 1.5, 2.25)) for _ in range(size)]
        for pitch, beats in zip(sorted(rng.sample(range(low, low + 12), size)), length):
            on = round(.2*i, 6)
            if sounding.get(pitch, -1) <= on:  # a key cannot be struck while held
                sounding[pitch] = round(on + .2*beats, 6)
                rows.append((on, sounding[pitch], pitch))
    return rows


def line(count=3000, seed=4):
    rng, pitch, rows = random.Random(seed), 66, []
    for i in range(count):
        pitch = max(48, min(84, pitch + rng.randint(-5, 5)))
        rows.append((round(.2*i, 6), round(.2*i + .2, 6), pitch))
    return rows


DEFAULT_TIMEOUT = 60.0  # seconds per direct-child trial, as in bench/paired.py


def validate_timeout(timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")


def reap_after_failure(process):
    # Only the direct benchmark child. Do not let an exception or timeout
    # return a measurement or abandon a still-running child.
    if process.poll() is None:
        process.kill()
    process.wait(timeout=5)


def cpu_ms(command, timeout=DEFAULT_TIMEOUT):
    validate_timeout(timeout)
    deadline = time.monotonic() + timeout
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            time.sleep(min(0.005, remaining))
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(command, timeout)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        return 1000*(usage.ru_utime + usage.ru_stime)
    except BaseException:
        reap_after_failure(process)
        raise


def peak_kib(command, timeout=DEFAULT_TIMEOUT):
    """Largest VmHWM seen while polling: a lower bound on the true peak, since
    growth after the last poll is missed. ru_maxrss would include this process."""
    validate_timeout(timeout)
    deadline = time.monotonic() + timeout
    process, peak = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL), 0
    try:
        while True:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(command, timeout)
            if process.poll() is not None:
                break
            try:
                status = Path(f"/proc/{process.pid}/status").read_text()
            except OSError:
                continue
            # Before exec the child still has this interpreter's name and memory.
            if status.split()[1] != Path(command[0]).name[:15]:
                continue
            for row in status.splitlines():
                if row.startswith("VmHWM:"):
                    peak = max(peak, int(row.split()[1]))
        if time.monotonic() >= deadline:
            raise subprocess.TimeoutExpired(command, timeout)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        if not peak:
            raise ValueError("the process ended before its memory was read")
        return peak
    except BaseException:
        reap_after_failure(process)
        raise


def compare(binaries, source, options, runs, directory, memory_runs=5,
            timeout=DEFAULT_TIMEOUT):
    """Compare every output and keep chronological CPU and sampled RSS data."""
    validate_timeout(timeout)
    if runs < 1 or memory_runs < 1:
        raise ValueError("runs must be positive")
    source_bytes = source.read_bytes()
    expected = None
    outputs = [directory/"0.xml", directory/"1.xml"]

    def measure_pairs(measure, count):
        nonlocal expected
        samples = [[], []]
        for run in range(count):
            pair = [None, None]
            if any(path.exists() for path in outputs):
                raise ValueError("stale benchmark output")
            for i in (0, 1) if run % 2 else (1, 0):
                if source.read_bytes() != source_bytes:
                    raise ValueError("benchmark input changed")
                if outputs[i].exists():
                    raise ValueError("stale benchmark output")
                samples[i].append(measure([binaries[i], source, outputs[i], *options], timeout))
                if source.read_bytes() != source_bytes:
                    raise ValueError("benchmark input changed")
                pair[i] = outputs[i].read_bytes()
            if pair[0] != pair[1] or (expected is not None and pair[0] != expected):
                raise ValueError("outputs differ")
            expected = pair[0]
            for path in outputs:
                path.unlink()
        return samples

    times = measure_pairs(cpu_ms, runs)
    peaks = measure_pairs(peak_kib, memory_runs)
    return [dict(cpu_ms=statistics.median(t),
                 cpu_p95_ms=sorted(t)[(95 * len(t) + 99) // 100 - 1],
                 cpu_samples_ms=t,
                 sampled_peak_kib=max(p), sampled_peak_samples_kib=p,
                 input_sha256=hashlib.sha256(source_bytes).hexdigest(),
                 output_sha256=hashlib.sha256(expected).hexdigest())
            for t, p in zip(times, peaks)]


def cpu_model():
    rows = Path("/proc/cpuinfo").read_text().splitlines()
    return next((r.split(":")[1].strip() for r in rows if r.startswith("model name")), None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--history-model", type=Path)
    p.add_argument("--runs", type=int, default=40)
    p.add_argument("--memory-runs", type=int, default=5)
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                   help="seconds per direct-child trial; timeout aborts the comparison")
    args = p.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("--timeout must be finite and positive")
    binaries = [args.baseline.resolve(), args.candidate.resolve()]
    options = {"none": []}
    if args.history_model:
        options["history"] = ["--history-model", args.history_model.resolve()]
    inputs = binaries + ([args.history_model.resolve()] if args.history_model else [])
    before_run = [digest(p) for p in inputs]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, notes in (("chords", chords()), ("line", line())):
            source = Path(tmp)/f"{label}.xml"
            source.write_bytes(score([(str(i), on, off, name(m), "0")
                                      for i, (on, off, m) in enumerate(notes)]))
            for model, extra in options.items():
                before, after = compare(binaries, source, extra, args.runs, Path(tmp), memory_runs=args.memory_runs,
                                        timeout=args.timeout)
                rows.append(dict(score=label, notes=len(notes), model=model,
                                 baseline=before, candidate=after))
    if [digest(p) for p in inputs] != before_run:
        raise ValueError("a binary or the model changed during the run")
    result = dict(protocol="bcno-speed-v3", runs=args.runs, memory_runs=args.memory_runs,
                  trial_timeout_seconds=args.timeout,
                  outputs_identical=True, output_scope="all CPU and memory trials per condition",
                  timing="child CPU user+system; nearest-rank p95; not wall/cold time",
                  memory="separate sampled VmHWM; lower bound on process peak RSS",
                  baseline_sha256=before_run[0], candidate_sha256=before_run[1],
                  model_sha256=before_run[2] if args.history_model else None,
                  environment=dict(system=platform.platform(), python=platform.python_version(),
                                   cpu=cpu_model(), cpus=os.cpu_count()),
                  rows=rows)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
