# Bounded hand-assignment repair (research prototype)

Related to #25. This is a standalone, geometry-only research experiment, not a production solver or a new CLI option. The normal Rust crate does not import these modules. It uses only the standard library; no datasets, scores, models, audio, or external dependencies are needed.

## Contract

Inputs are abstract interval constraints, ordered by (onset, pitch): 0 <= onset < release, original integer pitch in [21, 108], no overlapping duplicates of the same physical key, finite f32 hand logit, and a caller-provided initial hand assignment. The sign of the logit selects the preferred hand (positive = left); zero prefers right. Loss is the exact sum of absolute logits for changed preferred hands. It is represented in units of 2^-149 by five u64 limbs: the largest possible finite f32 magnitude uses 277 bits, and the sum of 100,000 such terms fits within 294 bits. No f64 rounding or approximate equal-cost comparison is used.

First decide whether the given hand vector has a geometrically feasible finger assignment; if so, return it unchanged, even when another vector has lower model loss. Only a proven geometrically infeasible baseline triggers repair. Enumerate subsets of flipped preferred-hand decisions in nondecreasing exact additive loss, using a heap ordered by (loss, subset). The two children add the next index, or replace the last index with the next index. A hand vector is reconstructed after each pop. Both sides share one transition budget. Prefix states for one hand contain the identities of currently occupied fingers; intervals are half-open. Remove released entries and deduplicate distinct active states. Left-hand pitch is reflected (124 - pitch) and sorted by the reflected pitch for simultaneous onset. Existence is enough: a complete geometrically legal path proves feasibility without enumerating other final states.

The practical pair-span predicate is the positive-distance projection of the BEM span table from main 3e14b31d31c4e61f7cf1b0cdcacde68ae18e08cb, src/bem.rs blob 7c45e7dad528ccbbfb09b4400b4fab832e23bb35. The independent test oracle enumerates full finger paths and checks each overlapping pair rather than reusing the frontier algorithm. The prototype's predicate was also compared against that revision's extracted Rust span function for all 920 ordered finger-pair/distance cases (10 pairs, positive distances 1..92). This does not prove equivalence to the full BEM solver, or to future revisions of its geometry.

## Result status

- Preserved: initial hand vector has a witness under this geometry; returned exactly unchanged.
- Optimal: a geometrically feasible hand vector has been found; all equal/lower-loss candidates have been resolved. At equal loss choose lexicographically smallest hand vector (right before left). This is not the native BEM finger tie-break or movement objective.
- FeasibleUnproven: a feasible hand vector was found but no optimality proof was completed.
- Infeasible: the geometry baseline and all candidates have been conclusively ruled out.
- Limit: cannot establish feasibility or infeasibility within logical search limits.
- Invalid / Allocation: invalid input/limits or allocation failure; neither is infeasibility. A partial incumbent after allocation failure is not an accepted result.

Both geometry layers have a pre-insertion distinct-state limit; the heap has separate pre-insertion queued-entry and queued-subset-index limits. The latter counts indices retained in the heap, not the popped subset, scratch vectors, allocator overhead, or bytes. Candidate attempts include the baseline. A transition is a candidate finger trial in either hand; invalid inputs consume none. In these tests, the user-chosen logical maxima are restricted to 100,000 states, 100,000 candidates, 100,000 queue entries, 5,000,000 retained subset indices and 100,000,000 transitions. These are not whole-process time or RSS bounds. Vector insertion and sorting are not charged as transitions. Allocation error handling is not fault-injection-tested.

## Reproduce

From the repository root, with the configured Rust toolchain (tested with Rust 1.94.0 x86_64 Linux):

```sh
rustc --edition=2021 --test -O research/hand_repair/controller.rs -o /tmp/hand-repair-research-tests
/tmp/hand-repair-research-tests
```

Eight tests exercise exact f32 arithmetic, one-hand held/interval boundaries, full hand/finger enumeration of 164 deterministic small legal inputs, multiple logical limits, zero/subnormal tie cases, invalid inputs, an eleven-concurrent-constraint impossible example versus budget exhaustion, and 200 deterministic 5–7-row stress inputs. Inputs are generated as integer constraint tuples, not musical files or a real repertory distribution. The stress panel uses seed 214, a fixed 32-bit LCG, and an attack-only count/span baseline; state cap 1,000, shared transition cap 20,000, candidate cap 256, queue entry cap 1,000, queued index cap 100,000.

On this panel: 73 initial vectors preserved, 125 geometry-only repairs proved optimal, and 2 geometry-only infeasible. Independently enumerate all hand vectors and possible fingers for each of these 200 cases. The result cannot be interpreted as a real-piece repair rate or a learned model quality gain. No performance claim is made from this panel. The geometry-only proof can avoid much of the objective-aware finger search, so its transition counts are not a native solver time comparison.

## Actual native replay regression

A separate opt-in command compiles the **current checkout's unmodified BEM core** in a temporary directory, preserving its source module tree; no Cargo dependencies or production installation are needed.

```sh
python3 -B research/hand_repair/run_native_replay.py
```

The runner copies the repository's regular Rust source files from `src/bem.rs` and `src/bem/`, plus the research sources. Only the exact `Note` type and `x` coordinate function definitions are extracted from `src/main.rs` to complete the standalone crate; if those definitions are missing, ambiguous, or changed, the harness fails closed instead of approximating a newer API. The temporary files and executable are removed automatically. The usual application does not use this runner or the research code.

On the fixed seed panel, compare 2,292 artificial one-hand constraints (pins, reflected coordinates, holds, touching endpoints, and pair spans) between the current native `bem::solve_detailed` strict search with no beam, default weights and constant clock, the geometry proof, and full finger assignment enumeration. At main 71331d9b1fe15e520517bd86384f91002ac36b9b all agree: 779 feasible and 1,513 infeasible, no unknown results. Only an untruncated typed `NoFeasibleState` is accepted as an infeasibility proof; other errors fail the regression. Every successful native path is checked for exact length, pins, practical overlapping-pair constraints and no relaxations.

For the same 200 fixed stress cases, the 198 preserved or repaired hand vectors are converted to normalized one-hand slices (including reflected left pitch and stable sorting), replayed through the actual strict solver, and checked with synthetic source IDs. All 396 slices are strictly feasible without relaxations; 1,198 artificial IDs are restored without omissions, duplicates, or wrong-hand associations. The two geometry-infeasible cases do not attempt replay. This checks the **test adapter's** binding, not the production MusicXML/MIDI parser, merged/tied attacks, or native ID scattering.

The replay uses default BEM weights, no learned history, and unbounded native strict search separate from the research controller's bounded geometry search. It does not establish an end-to-end resource budget, a production hand-assignment API, physical playability, or real-piece accuracy/speed/RSS. These remain adoption gates below.

## Production adoption gates (not implemented)

1. Baseline: never run repair to replace a valid native strict result. A native relaxed result, budget exhaustion, or verification error is not a proof of infeasibility.
2. Binding: connect the exact source attack IDs, normalized intervals, hand markers, true coordinate transforms, tied/merged attacks, duplicate-key policy and caller-supplied fixed fingers/hand locks. This controller accepts no pinned inputs; the one-hand helper alone supports pins. Do not discard a user's pins or scatter a repaired hand vector across coalesced source rows without an explicit validated map.
3. Geometry: establish parity with all production hard constraints, not just positive pair spans, including inter-hand physical collision/crossing rules and history-sensitive constraints where applicable.
4. Native replay: pass the same normalized source events, assigned hands, model/history and fixed-finger constraints to the native strict solver and validate every original result. Do not use the geometry witness to replace the native objective; there is no finger witness in this controller. Reject a geometry candidate which cannot be validated. Budget faults remain unknown. Account for all actual native replay work before calling a shared budget a production resource bound.
5. Evaluation: compare identical input panels, model versions and exact hand/finger coverage, strict/relaxed/unknown/failure counts, CPU time and physical peak RSS against the baseline under fair time/resource caps. Establish real-data rights and isolate held-out evaluation. The present experiment uses no real repertoire or learned model and makes no claim about playability, SOTA, real latency, or memory.
