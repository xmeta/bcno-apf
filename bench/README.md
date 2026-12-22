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
