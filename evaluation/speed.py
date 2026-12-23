"""Compare CPU time, peak memory and output of two BCNO-APF binaries.

Scores are synthetic and seeded. Runs alternate between the binaries, and every
output pair must be byte-identical. Linux only (os.wait4 and /proc).
"""
import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import tempfile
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


def cpu_ms(command):
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _, status, usage = os.wait4(process.pid, 0)
    process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return 1000*(usage.ru_utime + usage.ru_stime)


def peak_kib(command):
    """Largest VmHWM seen while polling: a lower bound on the true peak, since
    growth after the last poll is missed. ru_maxrss would include this process."""
    process, peak = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL), 0
    while process.poll() is None:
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
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    if not peak:
        raise ValueError("the process ended before its memory was read")
    return peak


def compare(binaries, source, options, runs, directory, memory_runs=5):
    """Median CPU ms and sampled peak resident KiB for each binary."""
    if runs < 1 or memory_runs < 1:
        raise ValueError("runs must be positive")
    times = [[], []]
    for run in range(runs):
        outputs = [directory/"0.xml", directory/"1.xml"]
        for i in (0, 1) if run % 2 else (1, 0):
            times[i].append(cpu_ms([binaries[i], source, outputs[i], *options]))
        if outputs[0].read_bytes() != outputs[1].read_bytes():
            raise ValueError("outputs differ")
        for path in outputs:
            path.unlink()
    peaks = [[], []]
    for _ in range(memory_runs):
        for i in (0, 1):
            peaks[i].append(peak_kib([binaries[i], source, directory/"0.xml", *options]))
            (directory/"0.xml").unlink()
    return [dict(cpu_ms=statistics.median(t), sampled_peak_kib=max(p)) for t, p in zip(times, peaks)]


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
    args = p.parse_args()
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
                before, after = compare(binaries, source, extra, args.runs, Path(tmp))
                rows.append(dict(score=label, notes=len(notes), model=model,
                                 baseline=before, candidate=after))
    if [digest(p) for p in inputs] != before_run:
        raise ValueError("a binary or the model changed during the run")
    result = dict(protocol="bcno-speed-v2", runs=args.runs, outputs_identical=True,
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
