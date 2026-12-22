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
through `--examples` (the command below writes the raw CSV; `--revision HEAD`
rebuilds that commit, `--revision WORKTREE` builds current files):

    python bench/real.py --examples PATH_TO_EXAMPLES --revision HEAD --trials 21 --output bench/real_results.csv

The harness builds the revision in a temporary directory by appending
`bench/real_driver.rs` to `src/main.rs`, like `paired.py`. A separate `prepare`
process parses each MusicXML/MXL piece and writes a compact binary. Each fresh
measured process loads that binary before timing, then times only the production
solver calls for both hands: BEM-1 `bem::solve_diagnostic` and BEM-2
`bem::context::solve` with four constant context rows `[DEFAULT; 4]` (the BEM-1
default weights, not a trained model). CLI startup, XML/MXL parsing, model
loading and output writing are excluded. BEM-1 and BEM-2 matched in cost and path
fingerprint on every trial for the four successful pieces.

Memory is the Windows process peak working set sampled with psutil through solve.
`peak_mib` is the peak after solving, `base_mib` is the peak before solving after
data load, and `peak_delta_mib` is their difference. The delta approximates solver
growth, but includes the process and input baseline in the absolute peak; it is
not an allocator-only measurement. Models alternated order across 21 trials per
piece and model, one fresh process per trial. `scarlatti_k027` (tick 38) and
`pachelbel_canon` (tick 4052160) failed identically in both models; the CSV
records them as errors and does not time them.

Medians at `a880cc83fb709ba2ab6b4207b949b2ccc11d4ab0` on the machine above:

| piece | mode | notes | BEM-1 ms | BEM-2 ms | BEM-1 peak MiB | BEM-2 peak MiB | BEM-1 delta MiB | BEM-2 delta MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bach_prelude | staff | 533 | 11.151 | 11.574 | 5.332 | 5.332 | 0.543 | 0.547 |
| mozart_sonfacile | two-parts | 1288 | 26.269 | 28.110 | 5.336 | 5.340 | 0.527 | 0.531 |
| bach_invention4 | two-parts | 443 | 1.028 | 1.020 | 4.832 | 4.828 | 0.055 | 0.051 |
| mozart_fantasia | two-parts | 878 | 11.366 | 11.377 | 5.109 | 5.109 | 0.324 | 0.328 |

The solver-only medians are smaller than the full CLI timings because startup,
parsing and output are excluded. Models differ by only a small fraction of the
medians in both time and memory in this sample; no speed or memory advantage is
established. Inspect the raw CSV before drawing conclusions from individual
trials or the 4 KiB scale differences in peak working set.
