# Exact solver comparison

Windows NT 10.0.26300, Ryzen 7 3700X, rustc 1.100.1 (20ddd0171),
Cargo release, one solver thread, one piece per fresh process, no CPU affinity
or load isolation. From the root with Python 3, psutil and cached Cargo dependencies:

    python bench/paired.py ad33518db014812c274992b3d362424b23a5d383 10735980306816023732c3f6d499c61766dbe1da

The harness replaces the CLI entry point in temporary copies of each revision.
The CSV contains five alternating paired trials per condition. Kinds 0..5 are
scale, overlapping arpeggio, chromatic, repetition, chord and leaps from synth
(deterministic, no RNG). BEM uses 480 divisions and default tempo/weights.
Timing covers exact solve including BEM replay, excluding setup, I/O, and the
external classic check. Peak is Windows process peak working set through solve.
Every pair matched in full path and cost within its model. Never compare costs
across models. The additional test uses seed 42, a separate exhaustive path
enumeration and interval checks, sharing BEM feature definitions.

Median BEM scale at 10k went from 321720 to 25263 us and 18010112 to
4853760 bytes. All 12 long-case median peaks decreased. Timing is mixed:
10k BEM chords went from 29979 to 32722 us and classic repetitions from
43987 to 54473 us. Check individual trials for variance. This does not
establish non-regression, human accuracy, or end-to-end latency. Profile
these slower cases under controlled load before accepting the change.
