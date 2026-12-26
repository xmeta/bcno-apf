"""Time, peak memory and output of `--auto-hands` before and after a change.

    python evaluation/retry_resources.py corpus music21-10.5.3-py3-none-any.whl OUTDIR
    python evaluation/retry_resources.py measure BEFORE AFTER OUT.json --scores DIR --synthetic DIR \
        [--private PATH::ARGS ...] [--repeat 5]

`corpus` writes the 23 public scores of ROSTER from the music21 wheel and checks the
wheel's and each file's SHA-256 (the same steps as `cross_weight.py music21`: a score
is unpacked from MXL, `part` keeps only that part, `nograce` drops the grace notes).

`measure` runs both binaries on the same cases: every file of `--scores` with no
options, `--adaptive-beam`, `--cross-weight 0` and `--beam 64`; every MusicXML file of
`--synthetic` (`cross_weight.py synthetic`) with no options and `--cross-weight 0`; and
each `--private` input with its own options after `::`. `--auto-hands` is always added.
Each case runs `--repeat` rounds, the two binaries in alternating order (before first
in even rounds). Each run is started by a small C helper (built with `cc`), which
times it with a monotonic clock and reads its peak memory, `ru_maxrss` from `wait4`,
which Linux reports in KiB. Started from Python, a child's `ru_maxrss` would include
Python's own memory. OUT.json also gives the helper's floor, the peak RSS of
`/bin/true` started the same way. The output file,
exit status and standard error of every run are compared with the first run of the
same binary, and the first runs of the two binaries with each other.

It runs on Linux only (elsewhere `ru_maxrss` is not in KiB). Before any run it
checks that both binaries are executable files, given by any path, and that every
score of `--scores` has its ROSTER SHA-256, that every input file exists and that
there is at least one case. It takes the SHA-256 of the binaries and of every input
before the first run and checks them again after the last; the record gives the
hashes taken before. The two checks show only that each file is the same at the
end as at the start: a file changed during the runs and changed back before the
last check goes unnoticed, so the files must be left alone while it measures.
`--timeout` must be a positive number. A run still going after `--timeout`
seconds (600) is killed and ends the measurement, as does a run the helper could
not start, so that neither counts as a binary's failure.

OUT.json holds the machine, the binaries' SHA-256, and one row per case, with the
time and peak RSS of every run. A
`--private` input is named but its hash is left out, so that a file that cannot be
published stays out of the record; keep its hash elsewhere.
"""
import argparse
import hashlib
import io
import json
import math
import os
import platform
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross_weight  # noqa: E402
import scores  # noqa: E402

# corpus path, part to keep (None: all), drop grace notes, output SHA-256
ROSTER = [
    ("beach/prayer_of_a_tired_child.musicxml", None, False,
     "fed47b8946dbe79dbd1e0f529b41c3a377695a03003d3350ec50f622e6e18c60"),
    ("beach/prayer_of_a_tired_child.musicxml", "P5", False,
     "86aea7da116178d7339a48d0c3941cedfc3d1eb4b941e8a5b26275c1d33ccb6d"),
    ("cpebach/h186.mxl", None, False, "39462c924adce2ebb29a86cbdfe88e0f5d4f23d1c7c537b06853d55f81571a59"),
    ("cpebach/h186.mxl", None, True, "4493ef73135b792639c79bf44f6f6d7e13ed0211ed72b58da053860e1d8d4a8c"),
    ("handel/rinaldo/Lascia_chio_pianga.mxl", "P2", False,
     "d621ff0312744cd30c17f7a46abf796b889ef92cd7bc62af41f6294ac61665a3"),
    ("joplin/maple_leaf_rag.mxl", None, False, "5fe979be991095d18bb9ee3394bf70d26237e37903ab7e751ee32e30b8e6460a"),
    ("liliuokalani/aloha_oe.mxl", "P6", False, "099dee3b93044feb84b7d360d8bcb09eec3dc95ce96dcfd92aaed7e45c9134a8"),
    ("mozart/k545/movement1_exposition.mxl", None, False,
     "5b72d6c0ad5aa935865e30e80fc91422b5a131d3f72caf8303cc75d00c5a1556"),
    ("schoenberg/opus19/movement2.mxl", None, False,
     "99b51a60b16ba85f4303ebe0ad294a2ceb330a26b4475157880ac09e48acf35a"),
    ("schoenberg/opus19/movement6.mxl", None, False,
     "0753b4467a581f5de8c1d2dc5e2171b3ed03347129db41dc13e0324bd1530289"),
    ("schubert/Lindenbaum.xml", "P2", False, "58296f4c340c399eb20e802b8faf9532cc2a90b5de035a9c1e4a869e7173ccc2"),
    ("schumann_clara/opus17/movement3.xml", "P3", False,
     "117dddf7bf246779341c12948721e5f9ccb9337abb2a80e914c16793d3f697b3"),
    ("schumann_clara/polonaise_op1n1.mxl", None, False,
     "e0d33236955c4336fcd896f6b45d3365dd602878c62cab819956ca437edcda4a"),
    ("schumann_clara/polonaise_op1n2.mxl", None, False,
     "a9b78af1396d6af005d56b44c816a14aea90801509b72aca167708be44f8b591"),
    ("schumann_clara/polonaise_op1n2.mxl", None, True,
     "aa40fcde7ee38f018ad48b9450d96b880dc89fe78e5f0f2997b2f12c7ce842b3"),
    ("schumann_clara/polonaise_op1n3.mxl", None, False,
     "f7bda70f1de9f0ffe33404d8d144bf2866a9fd7039542dc3c5a55d81d3faa5c4"),
    ("schumann_clara/polonaise_op1n3.mxl", None, True,
     "fb9c37c169c1fa877111717c6fe88df4e3835fcf1e62a8c5734cc9109f6bd612"),
    ("schumann_clara/polonaise_op1n4.mxl", None, False,
     "207159a96daad0ed20ab05e9bcfe1b7c3aa866e70e506bbc81093c624223095d"),
    ("schumann_clara/polonaise_op1n4.mxl", None, True,
     "d232817b0977620705f6e705c4599308b0d87a3c015bfacb7b11fe78df57a164"),
    ("schumann_robert/dichterliebe_no2.xml", "P2", False,
     "1f01dc49809cd2d82088136d3c5e8199d1b304f5b28494c7ba1bd0425aab8fc8"),
    ("schumann_robert/opus48no2.mxl", "P2", False,
     "abdc369edbda92c36ffd2f7a4eac7cb6e9d083f00aeca3784bb4a792b78c3f57"),
    ("weber/concertino_clarinet.mxl", "P2", False,
     "7aae8881e17b88c65412c5fe867f03cf7e410b60a7ee3ecf9ede4ad4a539f4a4"),
    ("weber/concertino_clarinet.mxl", "P2", True,
     "dcdd7dd2920cb390fa51941e76995040c26f4e34d7c1a54e93fd7e664d79d598"),
]

SCORE_OPTIONS = ["", "--adaptive-beam", "--cross-weight 0", "--beam 64"]
SYNTHETIC_OPTIONS = ["", "--cross-weight 0"]


def file_name(name, part, nograce):
    """The file that `corpus` writes for a ROSTER row."""
    stem = name.replace("/", "_").rsplit(".", 1)[0]
    if part is None and not nograce:
        return stem + Path(name).suffix
    return stem + (".piano" if part else "") + (".nograce" if nograce else "") + ".musicxml"


def corpus(wheel, out):
    data = Path(wheel).read_bytes()
    if hashlib.sha256(data).hexdigest() != cross_weight.WHEEL_SHA256:
        raise SystemExit(f"{wheel}: not the music21 10.5.3 wheel")
    Path(out).mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name, part, nograce, digest in ROSTER:
            raw = archive.read("music21/corpus/" + name)
            if part is None and not nograce:
                result = raw
            else:
                text = (scores.unpack(raw) if raw[:2] == b"PK" else raw).decode("utf-8")
                if part:
                    text = cross_weight.keep_part(text, part)
                if nograce:
                    text = cross_weight.drop_grace(text)
                result = text.encode("utf-8")
            path = Path(out, file_name(name, part, nograce))
            if hashlib.sha256(result).hexdigest() != digest:
                raise SystemExit(f"{path.name}: SHA-256 differs")
            path.write_bytes(result)


def cases(score_dir, synthetic_dir, private):
    """(path, options, public) for every run, in a fixed order."""
    found = []
    if score_dir:
        for name, part, nograce, _ in ROSTER:
            path = str(Path(score_dir, file_name(name, part, nograce)))
            found += [(path, options, True) for options in SCORE_OPTIONS]
    if synthetic_dir:
        for path in sorted(Path(synthetic_dir).glob("*.musicxml")):
            found += [(str(path), options, True) for options in SYNTHETIC_OPTIONS]
    for item in private:
        path, _, options = item.partition("::")
        found.append((path, options, False))
    return found


# A small parent for each run: a child's peak RSS on Linux includes the memory of the
# process that forked it, so the binary is started from this helper rather than from
# Python. It prints the child's exit status, wall seconds and ru_maxrss (KiB).
HELPER = r"""
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
int main(int argc, char **argv) {
    struct timespec a, b;
    struct rusage usage;
    int status;
    FILE *report = fopen(argv[1], "w");
    if (!report || argc < 3) return 125;
    clock_gettime(CLOCK_MONOTONIC, &a);
    pid_t pid = fork();
    if (pid == 0) { execv(argv[2], argv + 2); _exit(127); }
    if (pid < 0 || wait4(pid, &status, 0, &usage) < 0) return 125;
    clock_gettime(CLOCK_MONOTONIC, &b);
    fprintf(report, "%d %.9f %ld\n", WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status),
            (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) / 1e9, usage.ru_maxrss);
    return fclose(report) != 0;
}
"""


def build_helper(directory):
    """Compiles HELPER with `cc` into `directory`."""
    source = Path(directory, "rusage.c")
    source.write_text(HELPER)
    program = str(Path(directory, "rusage"))
    subprocess.run(["cc", "-O2", "-o", program, str(source)], check=True)
    return program


class Stop(Exception):
    """A run that cannot be measured: the measurement ends there."""


def once(helper, program, path, options, timeout=None):
    """(exit status, output bytes or None, stderr), seconds and peak RSS in KiB of one run."""
    with tempfile.TemporaryDirectory() as tmp:
        out, report = os.path.join(tmp, "out.json"), os.path.join(tmp, "report")
        # Its own session, so that a run past the timeout ends with its helper.
        child = subprocess.Popen([helper, report, program, path, out, "--auto-hands", *options.split()],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
        try:
            _, error = child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.communicate()
            raise Stop(f"{Path(path).name} {options!r}: still running after {timeout} s") from None
        result = subprocess.CompletedProcess(child.args, child.returncode, None, error)
        if result.returncode != 0:
            raise Stop(f"{Path(path).name} {options!r}: the helper could not run {program}")
        status, seconds, rss = Path(report).read_text().split()
        if int(status) == 127:  # execv failed in the helper
            raise Stop(f"{Path(path).name} {options!r}: the helper could not start {program}")
        data = Path(out).read_bytes() if os.path.exists(out) else None
        return (int(status), data, result.stderr), float(seconds), int(rss)


def measure_case(helper, before, after, path, options, repeat, timeout=None):
    programs = {"before": before, "after": after}
    runs = {name: [] for name in programs}
    for k in range(repeat):
        for name in ("before", "after") if k % 2 == 0 else ("after", "before"):
            runs[name].append(once(helper, programs[name], path, options, timeout))
    row = dict(input=Path(path).name, args=options)
    for name, results in runs.items():
        first = results[0][0]
        row[name] = dict(status=first[0], ms=round(statistics.median(r[1] for r in results) * 1000, 2),
                         rss_kib=max(r[2] for r in results),
                         consistent=all(r[0] == first for r in results),
                         # Every run, in the order it was run.
                         runs_ms=[round(r[1] * 1000, 3) for r in results],
                         runs_rss_kib=[r[2] for r in results])
    row["same_output"] = runs["before"][0][0] == runs["after"][0][0]
    return row


def machine():
    model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return dict(platform=platform.platform(), cpu=model, cpus=os.cpu_count(), python=platform.python_version())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def executable(path):
    """The absolute path of an executable file; the helper does not search PATH."""
    found = Path(path).resolve()
    if not found.is_file() or not os.access(found, os.X_OK):
        raise Stop(f"{path}: not an executable file")
    return str(found)


def check_scores(score_dir):
    """Every score of ROSTER in `score_dir`, with the SHA-256 that `corpus` checks."""
    for name, part, nograce, expected in ROSTER:
        path = Path(score_dir, file_name(name, part, nograce))
        if not path.is_file() or digest(path) != expected:
            raise Stop(f"{path}: missing or not the file that `corpus` writes")


def fingerprints(paths):
    """SHA-256 of each file, to check that none changes during the measurement."""
    return {path: digest(path) for path in paths}


def check_unchanged(before):
    for path, expected in before.items():
        if not Path(path).is_file() or digest(path) != expected:
            raise Stop(f"{path}: changed during the measurement")


def measure(before, after, out, score_dir, synthetic_dir, private, repeat, timeout=None):
    if sys.platform != "linux":
        raise Stop("ru_maxrss is in KiB only on Linux; this measurement runs there only")
    if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
        raise Stop(f"--timeout must be a positive number of seconds, not {timeout}")
    before, after = executable(before), executable(after)
    if score_dir:
        check_scores(score_dir)
    if synthetic_dir and not any(Path(synthetic_dir).glob("*.musicxml")):
        raise Stop(f"{synthetic_dir}: no MusicXML files")
    runs = cases(score_dir, synthetic_dir, private)
    if not runs:
        raise Stop("no cases: give --scores, --synthetic or --private")
    for path, _, _ in runs:
        if not Path(path).is_file():
            raise Stop(f"{path}: no such input file")
    # Taken before any run and checked again after the last, so that the
    # record describes the files that were actually run.
    files = fingerprints(sorted({before, after, *(path for path, _, _ in runs)}))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        helper = build_helper(tmp)
        floor = once(helper, "/bin/true", "-", "")[2] if Path("/bin/true").exists() else None
        for path, options, public in runs:
            rows.append(measure_case(helper, before, after, path, options, repeat, timeout))
            if public:
                rows[-1]["sha256"] = files[path]
    check_unchanged(files)
    record = dict(machine=machine(), repeat=repeat, timeout_s=timeout, rss_unit="KiB (ru_maxrss on Linux)",
                  rss_floor_kib=floor,
                  before=files[before], after=files[after], cases=rows)
    # One case per line, so that a new measurement shows as a readable diff.
    head = json.dumps({k: v for k, v in record.items() if k != "cases"}, ensure_ascii=False)
    lines = ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    Path(out).write_text(head[:-1] + ', "cases": [\n' + lines + "\n]}\n")
    return record


def summary(record):
    rows = record["cases"]
    solved = [r for r in rows if r["before"]["status"] == 0]
    new = [r for r in rows if r["before"]["status"] != 0 and r["after"]["status"] == 0]
    failing = [r for r in rows if r["before"]["status"] != 0 and r["after"]["status"] != 0]
    lines = [f"cases {len(rows)}, repeat {record['repeat']}, consistent "
             f"{sum(r['before']['consistent'] and r['after']['consistent'] for r in rows)}"]

    def ratio(group, key):
        values = [r["after"][key] / r["before"][key] for r in group if r["before"][key]]
        if not values:
            return "-"
        return f"median {statistics.median(values):.3f}, {min(values):.3f}..{max(values):.3f}"

    lines.append(f"solved before: {len(solved)}, same output after: {sum(r['same_output'] for r in solved)}, "
                 f"time after/before {ratio(solved, 'ms')}, peak RSS after/before {ratio(solved, 'rss_kib')}")
    for name, group in (("newly solved", new), ("failing both", failing)):
        if group:
            ms = [r["after"]["ms"] for r in group]
            rss = [r["after"]["rss_kib"] for r in group]
            extra = [r["after"]["ms"] - r["before"]["ms"] for r in group]
            lines.append(f"{name}: {len(group)}, after ms {min(ms)}..{max(ms)}, after - before ms "
                         f"{min(extra):.1f}..{max(extra):.1f}, peak RSS KiB {min(rss)}..{max(rss)}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["corpus", "measure"])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--scores")
    parser.add_argument("--synthetic")
    parser.add_argument("--private", action="append", default=[])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=600, help="seconds for one run")
    args = parser.parse_args(argv)
    if args.mode == "corpus":
        if len(args.paths) != 2:
            parser.error("corpus needs WHEEL and OUTDIR")
        return corpus(*args.paths)
    if len(args.paths) != 3:
        parser.error("measure needs BEFORE, AFTER and OUT.json")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    try:
        record = measure(*args.paths, args.scores, args.synthetic, args.private, args.repeat, args.timeout)
    except Stop as e:
        raise SystemExit(f"stopped: {e}")
    print(summary(record))


if __name__ == "__main__":
    main()
