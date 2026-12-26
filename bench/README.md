# Exact solver comparison

Windows NT 10.0.26300, Ryzen 7 3700X, rustc 1.100.1 (20ddd0171),
Cargo release, one solver thread, one piece per fresh process, no CPU affinity
or load isolation. From the root with Python 3, psutil and cached Cargo dependencies:

    python bench/paired.py ad33518db014812c274992b3d362424b23a5d383 439588fe253ee02e92bee8edb5a5ea1ef14cc545

The harness replaces the CLI entry point in temporary copies of each revision.
The CSV contains five alternating paired trials per condition. Kinds 0..5 are
scale, overlapping arpeggio, chromatic, repetition, chord and leaps from synth
(deterministic, no RNG). BEM uses 480 divisions and default tempo/weights.
Timing covers exact solve including BEM replay, excluding setup, I/O, and the
external classic check. Peak is Windows process peak working set through solve.
The optional `--timeout 60` is a single deadline in seconds per fresh driver sample
(first result header, peak query and process completion); a failure terminates the
child and does not publish partial CSV. The `--output` path defaults to
`bench/results.csv`; it is replaced only after all 240 rows have matched,
using a temporary file in the same directory. Both builds use a single copy of
the current harness driver, and even equal revisions get separate build dirs.
New CSV format v2 appends `build_role` (`base`/`candidate`) and `driver_sha256`
after the original nine columns. The hash is of the exact UTF-8 driver bytes
appended to both temporary sources (native newline translation, as before),
not just the Git revision. Equal-revision samples are explicitly distinguished.
Use `--csv-format v1` for the original nine-column format; historical raw CSV
is unchanged. Neither format proves complete toolchain/build-environment identity.
Build inputs include revision-specific build.rs, optional toolchain and .cargo
files and fixed BCNO_GIT_COMMIT, in addition to Cargo and src files. The
peak query is followed by a remaining-deadline check; it is not interrupted
by an independent watchdog.
The benchmark remains Windows-only for actual peak working-set data. Run
`python bench/test_paired.py` for platform-independent ASCII protocol and
publication regression tests; no psutil or real score data are needed.
Every pair matched in full path and cost within its model. Never compare costs
across models. The additional test uses seed 42, a separate exhaustive path
enumeration and interval checks, sharing BEM feature definitions.

Median BEM scale at 10k went from 311565 to 25933 us and 18030592 to
4837376 bytes. All 24 median timings and process peaks decreased in this
sample. The smallest timing improvement (BEM chords at 10k, 30229 to
29477 us) is small relative to trial variability. Inspect raw samples.
Earlier results at c649fd5 showed slower cases before buffer reuse.
No guarantee of speedup on other workloads, human accuracy, or end-to-end
latency. Reusing buffers retains high-water capacity until solve returns.

## Real-piece solver-only comparison

Run from the root with Python 3, psutil and the real example files supplied
through `--examples` (the command below reproduces the committed raw CSV;
`--revision HEAD` rebuilds that commit, `--revision WORKTREE` builds current
files including uncommitted changes). Run the harness checks with
`python bench/test_real.py`.

    python bench/real.py --examples PATH_TO_EXAMPLES --revision HEAD --trials 21 --output bench/real_results.csv

The harness copies build inputs (`Cargo.toml`, `Cargo.lock`, `build.rs`, optional
`.cargo/` and toolchain files, `src/`, `bench/real_driver.rs`) into a temporary
directory, appends `bench/real_driver.rs` to `src/main.rs`, and builds with
`BCNO_GIT_COMMIT` set to the resolved full revision. `WORKTREE` labels include
`-worktree` and `-dirty` when tracked files differ. The raw CSV records that
revision, input file names/SHA-256/sizes, OS, CPU, rustc, cargo and Python
versions on every row. New runs probe `rustc --version` and `cargo --version`
from the copied build directory with the same environment as `cargo build`;
these are command version probes, not proof of the compiler actually invoked
by Cargo when compiler overrides, wrappers or custom configuration are used.
The revision tested for the results below is
`67a24b525582d41d2e2d1b3af0f41d2a03aef4f1` (main including #76); the full 172-row raw evidence,
including exact per-hand paths and costs, is in `bench/real_results.csv`.

A separate `prepare` process parses each MusicXML/MXL piece and writes a compact
binary. Each fresh measured process loads that binary before timing, then times
only both-hand production solver calls: BEM-1 `bem::solve_detailed` (the same
search as `solve_diagnostic`) and BEM-2 `bem::context::solve` with four constant
context rows `[DEFAULT; 4]` (the BEM-1 default weights, not a trained model).
CLI startup, XML/MXL parsing, model loading and output writing are excluded.
Exact per-hand paths and costs are serialized outside the timed interval and
compared exactly between models and trials. Failure parity compares structured
hand, failure reason and tick; different wording in error details is allowed.
All four successful pieces matched in both hands on every trial (`cost_hand0`,
`cost_hand1`, `path_hand0`, `path_hand1`). Both failing pieces also matched in
structured failure: `scarlatti_k027` hand 0 `no_feasible` tick 38 and
`pachelbel_canon` hand 1 `no_feasible` tick 4052160.

Each protocol wait (init, solve completion, result and process exit) shares one
`--timeout` deadline (default 60 s), and hangs are killed and reported. Memory is
Windows process peak working set sampled with psutil before solve start and again
immediately after solve stops, before result formatting or path serialization.
`peak_wset_before` is the process high-water through startup and compact-data
decode (not a clean baseline); `peak_wset_after` includes that pre-solve
high-water; and `peak_wset_growth` is `after - before`, the additional high-water
above the pre-solve peak. None is an allocator-only or isolated solver RSS
measurement. Models alternated order across 21 fresh-process trials per piece
and model. Paired dispersion below is BEM-2 minus BEM-1 per trial (median and
inclusive quartiles).

Medians at `67a24b525582d41d2e2d1b3af0f41d2a03aef4f1`:

| piece | mode | notes | model | median ms | peak after MiB | pre-solve peak MiB | peak growth MiB |
|---|---|---:|---|---:|---:|---:|---:|
| bach_prelude | staff | 533 | BEM-1 | 12.851 | 5.324 | 4.777 | 0.547 |
| bach_prelude | staff | 533 | BEM-2 | 13.810 | 5.324 | 4.781 | 0.547 |
| mozart_sonfacile | two-parts | 1288 | BEM-1 | 32.895 | 5.336 | 4.805 | 0.531 |
| mozart_sonfacile | two-parts | 1288 | BEM-2 | 33.496 | 5.336 | 4.805 | 0.531 |
| bach_invention4 | two-parts | 443 | BEM-1 | 1.202 | 4.812 | 4.773 | 0.039 |
| bach_invention4 | two-parts | 443 | BEM-2 | 1.175 | 4.812 | 4.773 | 0.039 |
| mozart_fantasia | two-parts | 878 | BEM-1 | 13.384 | 5.105 | 4.777 | 0.328 |
| mozart_fantasia | two-parts | 878 | BEM-2 | 13.889 | 5.105 | 4.777 | 0.328 |

| piece | trials | paired ms diff median [Q1, Q3] | paired peak-growth diff MiB median [Q1, Q3] |
|---|---:|---:|---:|
| bach_prelude | 21 | +0.686 [-0.321, +1.419] | 0.000 [0.000, +0.004] |
| mozart_sonfacile | 21 | +0.782 [-0.787, +2.077] | 0.000 [0.000, 0.000] |
| bach_invention4 | 21 | +0.026 [-0.059, +0.061] | 0.000 [0.000, 0.000] |
| mozart_fantasia | 21 | +0.200 [-0.091, +0.937] | 0.000 [0.000, 0.000] |

The solver-only medians exclude startup, parsing and output. Paired time
difference quartiles include zero in all four pieces, and the small growth
differences are at 4 KiB page granularity; no speed or memory advantage is
established. Inspect the raw CSV before drawing conclusions from individual
trials.
