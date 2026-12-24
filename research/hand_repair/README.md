# Bounded hand-assignment repair (research prototype)

Related to #25. This is a standalone, geometry-only research experiment, not a production solver or a new CLI option. The normal Rust crate does not import these modules. It uses only the standard library; no datasets, scores, models, audio, or external dependencies are needed.

## Contract

Inputs are abstract interval constraints, ordered by (onset, pitch): 0 <= onset < release, original integer pitch in [21, 108], no overlapping duplicates of the same physical key, finite f32 hand logit, optional digit pins and explicit hand locks, and a caller-provided initial hand assignment that respects the locks. The sign of the logit selects the preferred hand (positive = left); zero prefers right. Loss is the exact sum of absolute logits for changed preferred hands. It is represented in units of 2^-149 by five u64 limbs: the largest possible finite f32 magnitude uses 277 bits, and the sum of 100,000 such terms fits within 294 bits. No f64 rounding or approximate equal-cost comparison is used.

First decide whether the given hand vector has a geometrically feasible finger assignment; if so, return it unchanged, even when another vector has lower model loss. Only a proven geometrically infeasible baseline triggers repair. Enumerate subsets of flipped unlocked preferred-hand decisions in nondecreasing exact additive loss (including constant forced loss from explicit locks), using a heap ordered by (loss, subset). The two children add the next index, or replace the last index with the next index. A hand vector is reconstructed after each pop. Both sides share one transition budget. Prefix states for one hand contain the identities of currently occupied fingers; intervals are half-open. Remove released entries and deduplicate distinct active states. Left-hand pitch is reflected (124 - pitch) and sorted by the reflected pitch for simultaneous onset. Existence is enough: a complete geometrically legal path proves feasibility without enumerating other final states.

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

The original eight tests exercise exact f32 arithmetic, one-hand held/interval boundaries, full hand/finger enumeration of 164 deterministic small legal inputs, multiple logical limits, zero/subnormal tie cases, invalid inputs, an eleven-concurrent-constraint impossible example versus budget exhaustion, and 200 deterministic 5–7-row stress inputs. Inputs are generated as integer constraint tuples, not musical files or a real repertory distribution. The stress panel uses seed 214, a fixed 32-bit LCG, and an attack-only count/span baseline; state cap 1,000, shared transition cap 20,000, candidate cap 256, queue entry cap 1,000, queued index cap 100,000.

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

## Canonical attack binding, fixed fingers and explicit hand locks

The research adapter accepts unordered abstract source rows with unique integer source IDs, raw true pitch, onset and release, optional digit pin (0–4), and optional **explicit** hand lock. A finger pin constrains the digit on whichever hand is assigned; only an explicit lock constrains the hand. Staff or pitch does not imply a hand lock. Simultaneous same-key rows are coalesced once, with release = maximum release, a single compatible digit pin/hand lock, and a map back to every original ID in the original input order. The canonical attack vector and ID mapping are private; callers can inspect the attack slice read-only. Conflicting pins or locks and duplicate IDs are rejected. Same-key overlap at a different onset is classified as unsupported, not silently coalesced or certified infeasible. This is deliberately narrower than any production re-attack/normalization policy.

Bind a supplied ordered score vector one-to-one with the exact normalized attack including its release, pin and lock; reject changed keys, missing/extra scores, order mismatches, non-finite logits or a baseline that contradicts an explicit lock. This is structural matching, not proof of actual model provenance. An attack has one logit and one decision even if it came from several source rows. The repair controller enumerates flips only over unlocked attacks, enforces digit pins in one-hand geometry, and includes the forced loss of a locked hand contradicting its preferred logit as a constant *exact* part of every candidate's total loss. Existing geometry-feasible baseline vectors respecting the locks are still preserved. Distinguish input conflict/unsupported/invalid, resource unknown, proven geometric infeasibility, and a feasible hand vector with or without an optimality proof.

For a test-only final replay, maintain the ordered normalized attack identity when partitioning/reflecting each hand, call the same actual native strict BEM with its digit pins, verify that the resulting path is complete, pin-consistent, geometrically valid, and not relaxed, and structurally scatter to each original ID. The scatter function checks ordered attack identity, expected hand, pin, lock and digit; it does **not** itself prove a native result's feasibility or provenance. The production parser, actual source IDs/ties/merged attack policy, history and learned odds are not connected.

The standalone research tests now also include the adapter's three tests (eleven in total): 500 deterministic abstract coalescence/mapping panels, 7,111 synthetic source rows, plus mismatch/invalid/conflict/overlap/lock/pin/empty examples. The native replay runner adds 840 deterministic locked/pinned canonical examples, with an independent full hand/finger enumeration reference: 509 preserved, 240 geometry-optimal, 91 geometry-infeasible. At three reduced logical budgets per example (2,520 runs), 1,138 are limits and 36 feasible but not proved optimal, with no false optimal/infeasible or cap violations. All 749 successful full-budget hand vectors replayed through native strict BEM and restored 3,923 source IDs, including 586 digit pins and 616 explicit source-row hand locks. Additional checks show total forced lock cost 7 + repair cost 1 = 8, an all-locked conflict versus budget exhaustion, and a maximum-f32 forced loss plus a distinguishing subnormal unit (which a floating total could round away). These are not real-piece figures.

## Production adoption gates (not implemented)

1. Baseline: never run repair to replace a valid native strict result. A native relaxed result, budget exhaustion, or verification error is not a proof of infeasibility.
2. Binding: connect the exact source attack IDs, normalized intervals, hand markers, true coordinate transforms, tied/merged attacks, duplicate-key policy and caller-supplied fixed fingers/hand locks. The research adapter supports explicit locks and digit pins; the application has not yet bound its actual source metadata to this adapter. Do not discard a user's pins or scatter a repaired hand vector across coalesced source rows without an explicit validated map.
3. Geometry: establish parity with all production hard constraints, not just positive pair spans, including inter-hand physical collision/crossing rules and history-sensitive constraints where applicable.
4. Native replay: pass the same normalized source events, assigned hands, model/history and fixed-finger constraints to the native strict solver and validate every original result. Do not use the geometry witness to replace the native objective; there is no finger witness in this controller. Reject a geometry candidate which cannot be validated. Budget faults remain unknown. Account for all actual native replay work before calling a shared budget a production resource bound.
5. Evaluation: compare identical input panels, model versions and exact hand/finger coverage, strict/relaxed/unknown/failure counts, CPU time and physical peak RSS against the baseline under fair time/resource caps. Establish real-data rights and isolate held-out evaluation. The present experiment uses no real repertoire or learned model and makes no claim about playability, SOTA, real latency, or memory.
