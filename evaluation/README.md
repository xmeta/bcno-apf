# PIG evaluation

Use Python 3.10+ from the repository root.

    python evaluation/pig.py estimate.txt reference1.txt reference2.txt
    python -B -m unittest discover -s evaluation

Input is aligned eight-column PIG text with unique IDs, positive durations,
spelled pitches and signed finger labels. IDs, order, pitch spelling and
times must match exactly. No implicit alignment or dropping failed notes.
Output is per-piece fractions. General compares full fingering strings.
Other scores compare key presses, split by predicted hand, with the published
switch penalties. Highest can select different references for each hand.

Reference: Nakamura, Saito and Yoshii, [Statistical Learning and Estimation of
Piano Fingering](https://doi.org/10.1016/j.ins.2019.12.068), 2020.
For differential testing obtain the [official software](https://statpianofingering.github.io/demo.html)
SourceCode_v190921.zip (SHA256 e2c15638794a71ab8e4aed0ffaa89d38bf86b56f6c64c602b54531673eeaf26c).
From the extracted SourceCode directory on Linux:

    mkdir -p Binary
    g++ -O2 Code/Evaluate_MultipleGroundTruth.cpp -o Binary/Evaluate_MultipleGroundTruth
    g++ -O2 Code/FingeringHMM1_Run_v181122.cpp -o Binary/FingeringHMM1_Run
    export PIG_SOURCE="$PWD"

Run the unittest command again from the repository. The optional check
uses 32 synthetic two-hand scores (seed 42), including one first-order HMM
prediction with the supplied parameters. The official evaluator assumes
both hands are populated. No dataset or external code is bundled. The
[PIG dataset](https://beam.kisarazu.ac.jp/saito/research/PianoFingeringDataset/)
is restricted to nonprofit academic use. These tests establish no held-out
accuracy, training split, or pianist preference.

## Frozen paired comparison

    python evaluation/compare.py split.json baseline/ candidate/ > result.json

For input provenance, explicitly add `--prediction-digests` before the three
paths. This adds `prediction_sha256` keyed by piece ID and `baseline`/`candidate`,
computed from the same exact file bytes read once and parsed for that comparison
(including original BOM/newline bytes). Different predictions with equal scores
remain distinguishable. It does not copy predictions, authenticate their origin,
prove a model produced them, or change the scores/intervals; the default report
and comparison path remain unchanged.

Example manifest structure (supply actual hashes and at least two test pieces):

    {"version":1, "dataset":"name-and-version", "pieces":[
      {"id":"001", "split":"test", "references":[{"file":"001-1.txt","sha256":"..."}]}
    ]}

List all train, validation and test pieces once, with every reference grouped
by piece. Freeze and record the manifest hash before evaluating. Both prediction
folders must contain ID.txt for every test piece. Missing or misaligned files
stop the comparison. Report inference failures separately. Output includes
per-piece scores in baseline, candidate order and unweighted mean differences
(candidate minus baseline) with paired percentile intervals from 10000 piece
resamples, seed 42. Repeat for each training seed. Hashes detect identical
files and changes relative to the manifest. They cannot detect different
editions of the same composition or guarantee ThumbSet disjointness.

## Hand and split policy

We require channel 0 for a positive press (right), 1 for a negative press
(left), matching the sign-to-channel conversion in the published
PianoFingering_v170101_2.hpp. This input check is stricter than the official
scorer. Only the first finger determines the press hand for substitutions.
By default both commands require the same hand on every aligned note.
For hand prediction use pig.py --predict-hands. This permits channel differences
between files, retaining signed labels and grouping by the predicted hand
as in FingeringEvaluation_v190306.hpp. Report these tasks separately.

The manifest rejects the same sorted multiset of numeric onset, offset and
spelled pitch under different piece IDs across or within splits. This ignores
IDs, row order, velocities, hands and finger labels. Different timing,
enharmonic spelling or editions can evade this check. Audit aliases separately.

    python evaluation/compare.py --audit-aliases split.json

This optional diagnostic reports matching relative parsed-float decimal times
and MIDI pitches under distinct IDs, ignoring row order, hand and labels but
retaining note multiplicity. It separates all matching groups from the
cross-split subset and count. It does not identify compositions, detect
all editions, tempo changes or transpositions, or establish split disjointness.
Times have already been parsed as floats, not exact source decimals.

## Fixed-hand inference

From the repository root, with a PIG file you may use:

    cargo build --locked --release
    python evaluation/predict.py piece.txt bem.txt --binary target/release/bcno-apf
    python evaluation/predict.py piece.txt classic.txt --binary target/release/bcno-apf --classic
    python evaluation/pig.py bem.txt piece.txt
    python evaluation/pig.py classic.txt piece.txt

Append .exe to the binary path on Windows. BCNO_BIN enables the CLI test
when running unittest discovery. The input must pass the labeled PIG reader.
Only relative timing, spelling, order and the supplied hand enter inference.
The adapter builds temporary MusicXML without finger annotations, using
generated row IDs. It restores original IDs and emits placeholder velocities
80 and 64 for scoring. Do not use this output for velocity evaluation.
The fixed-hand protocol excludes hand prediction. Compare against references
with identical hands. No reference file is modified.

Times are parsed as seconds. Relative times after float parsing must fit
integer microseconds within 2147.483647 seconds from the first attack.
Unsupported timing, infeasible fingerings or invalid output fail the command.
Record these failures in the denominator and keep prediction files separate
per run. Output creation is exclusive. The bridge includes file conversion
and process startup, so its runtime is distinct from solver-only timing.

## Batch inference and failure accounting

Build the release binary and prepare the frozen manifest described above.
Run from the repository root, adding .exe to the binary path on Windows.

    python evaluation/batch.py split.json --binary target/release/bcno-apf > results.json
    python evaluation/batch.py split.json --binary target/release/bcno-apf --weights model.txt > trained.json

The second command supplies a BEM-1 weight file to the candidate only.
The single-piece predict.py command also accepts --weights instead of --classic.
Record the training split and seed separately. Never train on test pieces.

The runner checks all splits, then uses the first reference per test piece as
fixed-hand input. All references must align including hands. Invalid manifests,
misaligned references and file access errors abort the run. A rejected score,
invalid prediction or nonzero solver exit counts as a failure for that model.
The JSON includes each failure and the full test denominator. Exit status 1
after a complete report signals at least one failed prediction. Inspect stderr
for CLI diagnostics. Do not interpret a missing report as a completed run.

Only successes common to both models enter the paired bootstrap (classic,
BEM order). Fewer than two pairs yield null. Report coverage alongside the
conditional intervals. Each model's p50 and p95 are nearest-rank wall times
over its own successful pieces, one process per piece, alternating model
order. Timing includes parsing, conversion, process startup, weight loading,
inference and output, excluding scoring. These populations can differ.
`paired_timing_ms` additionally reports the same p50/p95 summaries for each
model on the intersection of all models' successful pieces (`paired_count`).
No common pieces produce empty timing maps; one produces equal percentiles.
These are marginal latency summaries, not paired differences or speed ratios.
The run records binary, manifest and optional weight hashes. Keep the inputs
immutable. This is a single-pass diagnostic without warmup, peak RSS or
matched-quality controls. It cannot establish a speed ranking.

## Development protocol v1 (Issue #11)

    python evaluation/develop.py dev.json --binary target/release/bcno-apf --model fresh.weights > dev-results.json

Use a separate manifest with only train and validation entries. The loader
rejects test entries before opening any referenced file. Do not use batch.py
for tuning. Audit aliases and overlaps before creating manifests. Never add
private data, predictions or derived weights to the repository.

Training uses every aligned training annotation in piece ID then manifest
reference order, five deterministic passes with the existing BEM-1 trainer.
A substitution or infeasible training reference aborts training. The model
path must be new. The runner compares Classic, default BEM-1 and that model
on validation only. General is primary. Report the three other metrics too.
Common scores use only pieces all three solved. Sensitivity assigns all four
scores zero for any failed model-piece pair, retaining other models' scores.
Each comparison reports candidate minus default BEM, equally weighted pieces,
10000 paired resamples, seed 42. Timing limitations from batch.py apply.
A complete report with any prediction failure exits 1.

Synthetic regression: run test_develop.py via unittest discovery with BCNO_BIN
set. One training piece and three validation pieces include a deliberately
unplayable A0/C8 chord. All three models solve two pieces and reject that
chord. The sensitivity means equal two thirds of the common means. Changing
validation labels leaves the training weight digest unchanged.

Access status, 2026-12-22: [PIG 1.12](https://beam.kisarazu.ac.jp/saito/research/PianoFingeringDataset/)
permits only nonprofit academic use. Eligibility is unconfirmed. No corpus
was obtained, split frozen or test results produced. The
[ArGNN repository](https://github.com/PRamoneda/Automatic-Piano-Fingering/tree/d0d2f433c926be5e89540cbafe38bf43820ad2d2)
lists MIT for code. Weight and data permissions and ThumbSet overlap still
need verification. Real-data baselines, solver timing and RSS remain open.

## Constraint audit v2 (Issue #12)

    python evaluation/oracle.py dev.json > bounds.json

Use only a development manifest. This label-aware diagnostic maximizes
exact signed string agreement over feasible one-finger assignments. Each
attack earns one vote per matching annotation. A substitution cannot match
a single label. Its press alone participates in the conflict diagnostic.
The solver orders attacks by onset and reflected key position within each
hand, with ties broken by original index. States retain the occupied
fingers, positions and release times. Once released, no history contributes
to feasibility or future votes. Equal optima prefer the lexicographically
first finger sequence in attack order.

Each individual bound may use a different path. General requires one path
for all references. For two conflicting labels on one note the individual
bounds are both 1 and General is 0.5. Highest, Soft and Recombination are independently optimized using the
official press-label evaluator penalties (including finite 10000 switches).
The product DP follows original per-hand row order, retaining prior assignments
until their last overlapping future row. This also handles unsorted attacks.
Overlap preprocessing sweeps valid finite positive-duration intervals and
stores their overlaps, which can still be quadratic for dense input. Ordinary
nonnegative integer reference-switch penalties use grouped minima per held
state rather than all reference pairs. The product audit may still grow
exponentially with frontier width; it is not a production inference path. Null denotes an empty feasible set or a resource-limited product metric; consult the metric resource status to distinguish them. Check timing
and keyboard exclusions before interpreting coverage. Bad labels and hand
misalignment reject the input. Press conflicts count overlapping pairs,
with occupancy checked before order and span. Counts can overlap across
pairs. They do not measure human comfort.

The diagnostic uses the MusicXML classic span rule in 14-unit keyboard
coordinates and the BEM-1 Parncutt practical maxima in semitones (Issue #33).
Relaxed adds two semitones to each BEM maximum, preserving occupancy, order
and the positive minimum. This sensitivity check never changes inference.
For right-hand fingers 1/5, a C4/D5 chord spans 14 semitones (16 classic
units) and passes all three rules. C4/E5 spans 16 semitones (18 classic
units) and exceeds both the BEM maximum of 15 and the classic maximum of
16; relaxed allows it. A single-hand A0/C8 chord is infeasible under all
three diagnostic rules. Inspect wide chords before tuning weights.

Reproduce the synthetic case with a new destination directory:

    python evaluation/test_develop.py toy
    python evaluation/oracle.py toy/dev.json > bounds.json
    python evaluation/develop.py toy/dev.json --binary target/release/bcno-apf --model toy.weights > baselines.json

The last command exits 1 after reporting the intentional wide-chord failure.
The committed synthetic example records the bounds only. Do not commit
results derived from restricted files.

Product metrics report peak frontier states and exact/infeasible/resource_limit
status separately. The default cap is 100000 states per hand; audit callers
can override max_states. This cap does not cover overlap preprocessing or
the legacy General solver. In a synthetic 80-note comparison of monophonic
and two-note chord streams with 2, 5 and 20 references (Python 3.12.16,
Linux; seven alternating trials, baseline 906aa457 and grouped candidate
bb166a52), the grouped version was faster but traced Python allocations
had a slightly larger peak. This is not real-piece latency or process RSS;
real-corpus runtime and RSS profiling remain follow-up work.

### Masked single-reference diagnostic (Issue #12)

`oracle.masked_reference_bound(rows, rule="bem", max_states=100000)` is
an in-memory diagnostic for independently supplied fixed hands on permitted
development inputs. Rows have fields (on, off, MIDI pitch, hand, target):
nonnegative integer ticks with on < off, MIDI 21–108, hand "L" or "R" (or
None for unknown), and signed finger −5..−1 or 1..5 (or None for unobserved).
It does not derive the hand from the target or inspect a dataset/split.

Every row stays in the per-hand occupancy/order/span constraints. Only
observed labels count in the denominator; observed labels on the opposite
hand count but cannot match. The zero sentinel is never an allowed press
finger, so the existing one-reference exact product DP with both switch
penalties zero counts every masked/opposite-hand row as a constant
mismatch. The maximum number of observed matches is notes minus the exact
mismatch cost. Dropping an unobserved row would be unsound: a lower
overlapping key on the same hand can prevent an observed upper key from
using finger 1.

Read status separately: exact returns matches and an upper_bound, with
upper_bound null when the observed count is zero; infeasible and
resource_limit leave both null. Unknown fixed hand returns unsupported_hand
without attempting the DP. The existing per-hand logical frontier limit
and peak count apply, not a wall-clock or RSS limit. A resource-limited
hand prevents an exact result. No cross-hand collision, native solver
parity, physical comfort or human-accuracy claim follows from this
diagnostic. No data adapter or held-out evaluation is invoked; actual
development use requires a separately verified split and fixed-hand
policy. No model selection may use held-out human labels.

## Exact CRF training (Issue #13)

    bcno-apf train-crf model.weights ref1.xml ref2.xml --next other.xml
    python evaluation/develop.py dev.json --binary target/release/bcno-apf --model perceptron.weights --crf-model crf.weights

Each group denotes one score; complete alternatives are deduplicated and
combined as whole-piece paths, not independent hand alternatives. A single
partially annotated reference uses a constrained partition. Multiple partial
references and infeasible annotations are rejected. Forward-backward retains
parallel edges after state merging. Training uses mean negative log likelihood
with L2 coefficient 0.01, projected weights in [0,10], and at most 30 descent
iterations. Export rounds weights multiplied by 100 to BEM-1-semitone-v2 integers;
this preserves the intended MAP scale approximately, not calibrated probabilities.
The training graph is materialized; memory and runtime on real scores remain
unverified. No PIG corpus or SOTA result is claimed.

Weight files now require the BEM-1-semitone-v2 header. Retrain using the original training-only references (train or train-crf); do not relabel old weights. Use the original binary/commit for historical results.

## PianoVAM v1.2 research corpus

PIG acquisition is not a prerequisite for further development. Existing PIG
format evaluators remain supported. PianoVAM is CC BY-NC 4.0; keep source
files and derived weights outside the repository pending redistribution review.

Run `python evaluation/pianovam.py LOCAL_ROOT` on the pinned release
bf69587774aa67d034664eed8f27fde33d7943ac. The audit records per-record
official split, conservative training eligibility, annotation coverage,
and SHA-256 hashes. Only solo official train recordings with no normalized
composer/title match to non-train or human-annotated recordings are eligible.
This is not canonical composition deduplication or performer isolation.
Inventory counts and local hashes do not establish source authenticity.
Human agreement is conditional on automatic coverage; report both denominators.
Missing hand/finger labels must not be silently removed from a full-score metric.

The performer overlap audit reports aggregate metadata-name overlap between
eligible training recordings and official validation/test or human-labelled
recordings. It does not export names or establish canonical identities.
The official composition-filtered protocol is not performer-independent.
A separate performer-group holdout protocol is needed for that claim;
do not tune or select groups using held-out fingering outcomes.

Use `pianovam.py ROOT --export-training DEST` with a new destination outside Git. On Windows, secure the parent ACL before exporting; POSIX output directories use mode 0700. Only a completed manifest marks a usable export. Do not redistribute corpus-derived files.

`bcno-apf check-context REF.xml` checks the free partitions first, then the annotated partitions (unlabelled fingers remain free). It reports the first failure only, with hand 1 right and hand 2 left, under the shared default transition budget and per-partition limits. Resource exhaustion is distinct from infeasibility. Passing this check does not guarantee full optimization will succeed.

For the exported PianoVAM training cohort, run `python evaluation/pianovam_pilot.py PRIVATE_EXPORT BINARY --check-only --count 11551 --timeout 10` (adjust count to manifest size). Default count is 32. The report includes all selected windows and notes by status and recording; no failure is silently excluded. Keep reports private.

### Full training-window feasibility audit (2026-12-23 JST)

Noncommercial research, pinned PianoVAM revision `bf69587774aa67d034664eed8f27fde33d7943ac`.
Rust source base `a778ae3870a2d1cd43aaf1635a912486148680ff`;
audit script commit `9d5d46a8034378f177cfc613ac348934b87e42e7`.
Manifest SHA256: `51685f7b8314d4cf39c59b400afe36da7a4b2284f50310d7aea692f684867ed5`.
Binary SHA256: `8c723948db0bdfca30df708042c6778e23b05ccd9ac6fa3ffb25c9ee89a5f664`.
All 11,551 windows checked with 10-second per-window timeout, elapsed 259.47 s.
Manifest and report reconciled by unique filename and note count.

| Status | Windows | Notes |
|---|---:|---:|
| Feasible | 9992 | 64519 |
| Reference infeasible | 1018 | 15104 |
| Free infeasible | 540 | 9503 |
| Invalid training input | 1 | 4 |
| Total | 11551 | 89130 |

First failure hand counts: reference right 653, left 365; free right 358, left 182.
No timeouts or resource limits reported. These are model-relative checks,
not evidence of physical impossibility or annotation error. The feasible
subset is 72.39% of exported notes, not a representative sample or a
final filtering policy. Raw corpus, per-record reports and weights remain private.
Next: diagnose free failures and test partial-label recovery on training only;
freeze validation before tuning. No accuracy or SOTA claim.

The optional failure_event records the first empty frontier: zero-based half-open normalized hand-note indices [start,end), onset in score ticks, prior reachable states and candidate assignments before transition filtering. Missing diagnostics remain null; this is not a root-cause classification.

Rejection counts classify the first failed predicate per attempted transition, in evaluation order. Occupied means a finger is already held; geometry includes pitch ordering and pair span. Counts are not independent root causes. At an empty frontier their sum equals prior states times candidates.


### Minimum label release diagnostic

Run `bcno-apf release-context REF.xml` for one reference. The input is
unchanged. The version-1 CONTEXT_RELEASE JSON contains both hands (1=right,
2=left), normalized attack-note counts, observed labels, minimum release
counts and zero-based indices within each normalized hand, not XML node
indices. Ties retain the first minimum in deterministic traversal order.
Each hand has a one-million attempted-transition budget and a bounded trace;
resource failures are errors, not approximate results. A release is a
model-relative incompatibility, not proof of annotation error.

### Partial context teacher export

`bcno-apf export-partial-context REF.xml OUTPUT.xml` writes a new plain XML file, never overwriting an existing destination. It removes only technical fingering elements selected by the minimum-release witness; normalized same-key attacks can map to multiple XML marks, so mark counts need not equal normalized release counts. Ties are rejected. Invalid input, infeasible schedules, resource limits and references with no retained labels fail without publishing output. This is model-relative masking, not correction of human fingering.


### Full PianoVAM minimum-release recovery (private research corpus)

The pinned 11,551-window export (89,130 notes) was rechecked after the reflected-keyboard fix: 9,993 feasible windows (64,523 notes), 1,018 reference-infeasible (15,104), and 540 free-infeasible (9,503). The v3 audit agrees with v2 on every window status and note count. First reference rejection classes: 586 occupied-only, 316 geometry-only, 116 zero candidates. Free rejection classes: 6 occupied-only, 4 geometry-only, 530 mixed. These are first-rejection diagnostics, not causal attribution.

Minimum-release witness audit at revision `45fb3c1fe67f6b3f637e09486693b878bd46a112`: all 1,018 reference-infeasible windows completed in 20.288 s, releasing 1,596 of 15,104 labels and retaining 13,508. Export at revision `df5db3291c3ca2226ceb49c766dc5bcf71491b44` recovered 996 windows (15,031 notes, 13,508 retained labels) in 47.536 s including separate check-context subprocesses and XML structural comparison after removing fingering elements. All 22 rejected windows (73 notes) had zero retained labels. Source hashes were checked against the manifest and source bytes remained unchanged. Output files and reports are private.

| Candidate training set | Windows | Notes | Observed labels |
|---|---:|---:|---:|
| Fully feasible | 9993 | 64523 | 64523 |
| Added partial teachers | 996 | 15031 | 13508 |
| Combined | 10989 | 79554 | 78031 |

SHA-256 provenance:
- Original manifest: `51685f7b8314d4cf39c59b400afe36da7a4b2284f50310d7aea692f684867ed5`
- Feasibility v3 report: `652bd1edcb7fe8aa1b5a1e806f4483ccdb40196778a750eb7f929b89dc906eb5`
- Minimum-release report: `0b35d5f9889e3a9b9de30cee60ee0c7acf89555b7061827379f099c1a0af7e7f`
- Partial export binary: `a6bddc0fa77399a9ffc24b289376c88b169e0e2b204b0e1aa04420267d3d7e02`
- Partial export manifest: `13d8c4ed7fc7fb2cad432657b1179a6385ba68bfe3bdd3f1d44e6ab3757f94e5`

The 20.94% increase in observed training labels is not a measured accuracy improvement. No full-corpus training or held-out comparison has yet been performed. Timings are single Windows runs, not comparative benchmarks. No corpus or derived weights are redistributed.

Context training accepts `train-context OUTPUT.model --budget TRANSITIONS --score-list FILE` (or explicit reference paths). The positive integer budget limits optimization transitions; default 20,000,000. Local state/transition caps and separate quantized evaluation budget remain unchanged. The CONTEXT diagnostic reports training_budget. Budget exhaustion is not convergence.

Use `--iterations COUNT` before score inputs to set the positive optimization iteration cap (default 30), independently of `--budget`. Both options may appear in either order. CONTEXT reports iteration_limit; reaching it does not imply convergence.

External systems and the penalized fallback: see [external.md](external.md).
Label-keeping data augmentation on synthetic scores: see [augment.md](augment.md).
Default `--cross-weight` of `--auto-hands` against one performer, seven solvable public scores and 100 synthetic ones: see [cross_weight.md](cross_weight.md).

### PianoVAM human fixed-hand evaluation
The evaluator uses all 11 human-annotated recordings with human hand assignment at labelled notes and automatic hand elsewhere. Unknown-hand boundaries are conservative; no finger labels are passed to inference. This is an oracle-assisted fixed-hand diagnostic, not joint hand inference. All-label accuracy counts excluded and failed labels as incorrect. The human subset is not a tuning set or a claim of official test-only performance. Model hashes alone cannot prove training provenance: before reporting held-out results, reconcile model hashes, training diagnostics/data_id, frozen score lists and source/export manifests against the composition-excluded training split. The report explicitly marks training provenance unverified. Keep detailed reports outside Git; publish only permitted aggregate evidence.

### Terminal search rejection audit

BEM-1 sparse search reports first-rejection counts for occupied fingers and pair geometry at the terminal failed layer. For an exhausted frontier, their sum equals previous states times finger combinations, including zero candidates. A beam-limited frontier is relative to the retained states; neither exact nor beam failure establishes physical impossibility outside the model. Counts depend on predicate order and are not causal attribution.

An exploratory human fixed-hand diagnostic (PianoVAM pinned revision, evaluator 1701b02, diagnostic binary d444048) reproduced six failed windows containing 898 human labels. All six had mixed rejection reasons: 31 occupied and 44 geometry out of 75 terminal candidates. Five other windows covered 900 labels; two labels were outside retained windows. Source and binary hashes were checked in the private diagnostic report. No individual recordings, raw notes or weights are published. Training provenance remains unverified; this is not a final held-out accuracy or SOTA claim. Do not tune on this human subset.

### Verify original training exports

Run `python evaluation/pianovam_provenance.py ROOT EXPORT_DIRECTORY` to audit the pinned upstream source and regenerate each original training window in memory. The current manifest must contain the exact source hash mapping and license. Legacy manifests lacking these fields are rejected; the earlier exploratory byte comparison did not authenticate these missing fields. This read-only check does not establish partial-export provenance, actual training execution or data_id. Keep all source and export files private.

## PianoMotion10M motion research (issue #85)

Source: https://zenodo.org/records/13297386 (v1); upstream implementation:
https://github.com/agnJason/PianoMotion10M/tree/86539e5a16d10ba462005f1f2bd9d72459ac2000 .
Consult upstream datasets/PianoPose.py, datasets/show.py and train.py.
The dataset uses MANO parameters, not directly observed fingertip coordinates.
The 62 columns represent validity, translation (3), global orientation (3),
articulated pose (45), and shape (10). The upstream renderer mirrors left-hand
vertices along x; do not assume identical signed camera coordinates for both hands.
The training normalization [1.5, 1.5, 25] is not a physical unit conversion.

Run the exact-byte split audit with:
```sh
python evaluation/pianomotion_split.py /path/to/private/dataset
```
Keep source archives and derived motion statistics private pending license review.
Verify source checksums against the versioned Zenodo record before analysis.
Exclude training records sharing exact MIDI hashes with validation or test.
The audit reports prospective exclusions, not a filtered manifest; it does not
establish composition or performer independence.

For motion analysis, use adjacent finite translations with both validity flags
equal to 1, within a segment, multiplied by its positive FPS. Never bridge
missing frames or segment boundaries. Separate camera axes and establish
keyboard geometry and MIDI synchronization before converting to semitone/s.
Native-coordinate speed quantiles alone cannot calibrate BEM speed thresholds.
MANO reconstruction requires separately authorized model assets.
Pose estimates are not human fingering labels. Tune on training/validation only;
evaluate on frozen independent human labels, including coverage and runtime.
No performance gain is established by this protocol.

### MIDI timeline for motion research

Run `bcno-apf midi-timeline INPUT.mid OUTPUT.json` to export version 1
note timestamps in seconds and ticks without fingering inference.
The timeline integrates tempo changes from tick zero (default 120 BPM).
End times represent MIDI Note Off, not pedal-extended acoustic duration.
These timestamps alone do not establish synchronization with video or pose data.

### Exact onset-group pitch fingerprint

The dependency-free pitch_fingerprint helper accepts MIDI timeline notes.
It hashes sorted unique pitches at each distinct onset tick, in onset order.
It ignores timing distances, duration, velocity, track and channel. This
detects exact pitch-group sequence matches, not composition identity.
Use alongside byte hashes to exclude cross-split matches before training;
reject unparseable records and retain a private exclusion manifest.
Transposition, ornamentation and changed onset grouping can evade detection.
Do not use held-out notes to tune models. Keep record-level hashes private.

### Instrument mechanics research (issue #127)

key_mechanics.py provides idealized SI-unit conversions from nonnegative
downweight/upweight gram-force readings to balance and friction forces,
and rigid-lever reflected mass I/r^2. The latter assumes perpendicular
force and a fixed pivot. These are not calibrated piano action dynamics.
Negative upweight and reversed readings are outside this helper's domain.
No instrument defaults or BEM cost changes are introduced. A key-only
additive cost cannot distinguish fingerings of a fixed note sequence.

The touchweight decomposition assumes symmetric quasi-static friction.
Inputs are converted to finite binary64 scalars; unrepresentable inputs,
overflow and positive results rounded to zero are rejected with ValueError.
Subnormal results may have reduced relative precision. These numerical
checks are not physical calibration or a validated instrument range.

The ideal downstroke energy helper separates constant resistance work
(balance plus friction times travel) from final kinetic energy (mv^2/2).
Assumes monotonic travel from rest, fixed effective mass, no damping or
escapement. It does not predict peak force, metabolic fatigue, or key
return time. No physical defaults are supplied; extreme intermediate
floating-point products may be rejected.

The ideal return-time helper solves constant positive net return force
from rest with fixed effective mass and no damping. The caller supplies
the travel required for the hypothetical return, not necessarily full
key travel. Actual grand action repetition can occur before full return;
this helper is not a maximum repetition rate or a fingering constraint.

key_profile.py provides an immutable sparse lookup of paired static
touchweight observations for MIDI pitches 21 through 108. Duplicate
pitches are rejected; missing pitches are not interpolated. This is
an in-memory research primitive, not a calibrated instrument file
format. Measurement provenance, uncertainty, contact position and
dynamic action parameters require separate future schema design.

For paired motion summaries, pianomotion_paired.py requires matching
observation indices and uses only jointly valid pairs. The median of
paired differences is distinct from the difference of marginal medians.
The caller must establish shared recording, timestamps, units, joint
representation and validity masks. This descriptive statistic does not
control musical role, establish anatomical asymmetry or infer fingering.

pianomotion_rotation_aggregate.json reports exploratory recording-level
aggregate rotation statistics from PianoMotion10M v1
(https://zenodo.org/records/13297386, source CC BY-NC-ND 4.0).
No recording identifiers, individual rows, poses or learned weights
are included. Generate each summary with
python evaluation/pianomotion_aggregate.py MODE PRIVATE_SUMMARY.json. MODE is individual_support or common_support; hands are ordered left, right by the private pipeline. Private summary and pipeline SHA-256 hashes identify inputs; hashes do not establish independent reproduction or license clearance.
Both cohorts use the previous exact-MIDI-byte exclusion, not a proven
composition-independent split. The 100-pair cutoff is exploratory.
Common support does not control musical role or missingness selection.
Raw MANO parameter rotation distances are not anatomical calibration.
The aggregate exporter is not a complete raw-corpus processing pipeline.

PianoMotion synchronization comparison (exploratory v7): 879 train candidates,
737 complete matched recordings. All four scores use the same final pose
interval and validity mask; v6 uses 12-second gaps between thirds for
a +/-6-second lag search. v5 does not guarantee disjoint MIDI support.
Fixed lag is -0.5 seconds. Correlation of onset density with pooled local
rotation speed is a proxy, not ground-truth synchronization. The screened
subset uses fit margin >=0.05 and empirical circular-shift fraction <=0.1
with at least 10 shifts; thresholds are exploratory, not calibrated p-values.
Recording bootstrap ignores composition/performer dependence.
Generate aggregate with python evaluation/pianomotion_sync_summary.py PRIVATE_V7.json
(Python standard library only; seeded MT19937 bootstrap). No raw observations or record identifiers are published.
Source: PianoMotion10M v1, https://zenodo.org/records/13297386.
The exporter does not reproduce the private raw-corpus pipeline.

Exploratory PianoMotion10M onset-density analysis: 250 ms bins in the
guarded final interval, total MIDI onset count (not hand-specific),
v6 selected lag, common valid adjacent pose pairs, mean local rotation
parameter speed across 15 joints per hand. Each recording contributes
a median per stratum with at least 20 valid bins. The paired statistic
is the median of within-bin left-minus-right speeds, not the difference
of marginal medians. Common-four cohort requires all four lower strata;
no recording met the minimum for the >=8 stratum. The highest stratum
uses an exclusive upper sentinel of 1000000. These are descriptive
parameter-space results, not calibrated anatomical speeds or causal
evidence. No raw observations or recording identifiers are published.
Source: https://zenodo.org/records/13297386.
Aggregate exporter: python evaluation/pianomotion_density.py PRIVATE_SUMMARY.json PRIVATE_PIPELINE.py

Within-recording contrasts subtract each recording's zero-onset stratum
median from its other stratum medians. Units are raw rotation parameter
rad/s. Bootstrap resamples recordings (10000 replicates, seed 42,
order statistics 250 and 9750); composition/performer dependence and
multiple comparisons are not adjusted. Hashes identify private inputs,
not independently verified provenance.

The percentile bootstrap interval is for the arithmetic mean of
recording-level contrasts, not their median. Recording resampling
is not performer- or composition-cluster resampling.

### Density alignment sensitivity

Compare estimated, zero and fixed -0.5 s lag summaries in that order using pianomotion_density_sensitivity.py. Private inputs must use the same inventory and density protocol. The public aggregate contains no recording identifiers. Common four-stratum cohort: 315 of 879. All three conditions show increasing mean paired contrasts; this does not establish alignment accuracy, causal effects or fingering accuracy. No performer-cluster inference.

### Translation-origin projection audit

PianoMotion10M train candidate inventory (879): final interval, estimated lag, common pose support, 0.25 s bins, at least 80% adjacent-frame support and 40 bins for correlations. Use signed x/z (left negated following upstream renderer) averaged across adjacent frames and bins; correlate with mean MIDI onset pitch. This is a translation-origin proxy, not a wrist or fingertip position. No camera or keyboard calibration. The 707 complete recordings show mean center correlation 0.237 and mean left-before-right fraction 0.900. Neither identifies note-to-hand assignment. No raw records published. Run pianomotion_projection.py PRIVATE_SUMMARY PRIVATE_PIPELINE to regenerate the aggregate.

### Motion prediction audit

Exploratory PianoMotion10M train candidates: per-record ordinary least squares fitted on the first guarded interval, evaluated on the final guarded interval, 0.25 s bins, common valid pose support >=80%, >=40 bins per fit/test. Target is sum of left/right mean local rotation speeds (rad/s proxy). Compare intercept, onset count, and onset count plus within-bin pitch range and adjacent-bin mean pitch absolute difference (missing adjacent pitch treated as zero shift). Lag selected on fit only. Recording-level MSE (squared rad/s proxy), equal recording weights; paired bootstrap resamples recordings, not independent compositions or performers. No multiplicity adjustment. This is within-recording prediction, not fingering accuracy or calibrated biomechanical effort. Run pianomotion_prediction.py PRIVATE_SUMMARY PRIVATE_PIPELINE. No raw records or coefficients published.

The prediction bootstrap interval estimates the mean paired recording-level MSE difference. NumPy lstsq with rcond=None uses its numerical rank threshold and minimum-norm solution for rank-deficient designs. The original private run took 283.68 s on the development machine; this is not inference latency. The summary records final support counts only; fit counts are not recoverable from this summary. Hashes identify supplied private files, not independently verified provenance.

Motion feature ablation: compare density alone, density plus span, density plus shift, and all three using the same guarded intervals and OLS protocol. Run pianomotion_ablation.py ORIGINAL_SUMMARY ABLATION_SUMMARY ABLATION_PIPELINE. Require identical inventory, statuses and final support counts; shared MSE tolerance rel=1e-10, abs=1e-12 (array layout changed in regression implementation). Runtime 346.10 s. The four paired intervals are exploratory, unadjusted for multiple comparisons and composition/performer dependence. Pitch range within a bin is not chord span; adjacent-bin mean pitch change is not wrist displacement. Neither is a candidate-dependent fingering cost.

### Exploratory nonlinear motion sweep

The aggregate in `motion_training_aggregate.json` records one private PianoVAM
automatic-label training-only run of `score::motion_training_sweep` at the
specified commit. Set BCNO_MOTION_TRAIN_LIST to the audited complete training
XML list, then run cargo test --release --locked --offline
score::motion_training_sweep -- --ignored --nocapture.
Variants 0/1/2/3 mean baseline/additive/remove speed excess/remove speed
excess and displacement. All 64523 normalized notes were solved in all
configurations. Best observed training agreement was 41210/64523 versus
40767/64523 baseline (+443 notes, +0.687 percentage points).
This is exploratory, not independent accuracy or evidence of SOTA.
The list hash identifies the private list bytes, not XML content or binary.
No work-level uncertainty, held-out validation, or zero-weight ablation
controls were collected. The selected complete-label cohort is not
representative of infeasible scores. Timings are single-pass accumulated
search durations in fixed variant order, excluding parsing, not a speedup
benchmark. No raw labels or individual results are published.

The follow-up `motion_training_controls_aggregate.json` adds zero-weight removal controls. All 13 previous match counts reproduced exactly. Removing speed excess lost 138 matches; removing both displacement and speed excess lost 3288. Adding nonlinear weight 4 to the speed-removed model recovered 567 matches; adding weight 8 to the both-removed model recovered 2983. These are descriptive training contrasts, not held-out effects. The list digest refers to the prior run; XML and binary hashes were not captured.

The motion provenance audit regenerated all 11551 training windows from locally audited source TSVs using the pinned exporter and compared each manifest row and XML byte sequence. The legacy manifest lacks source hashes and license fields; this is a local regeneration check, not fresh upstream verification. The selected list contains 9993 distinct canonical paths, 64523 notes, 30 recordings and 91 excess identical XML hashes. The ordered XML digest hashes concatenated lowercase ASCII SHA-256 hex strings in list order. The selection helper validates a previously regenerated manifest; it does not establish upstream provenance itself. The audit was retrospective and does not prove the exact bytes or binary used in earlier sweeps. Identical XML may reflect legitimate repetition; retain both frequency-weighted and deduplicated sensitivity analyses. No recording identifiers or raw XML are published.

The deduplicated exploratory sweep retains the first occurrence of each identical XML SHA-256 in the audited list. See motion_dedup_aggregate.json. All 15 configurations lost exactly 41 matches on removing 91 one-note windows; the best candidate retains a 443-match gain on 64432 notes. This is a training-cohort sensitivity check, not work-disjoint evaluation. The single-pass elapsed time is not comparable to earlier runs (different environment/cache state not controlled). Binary hashes were not captured.

The exploratory work-grouped sweep partitions the same training cohort into 13 conservative metadata groups, merging Beethoven concerto 5 and Mozart K.545 spelling variants and pooling improvisations. The fixed previously selected variant 1 weight 4 improves 10 groups and worsens 3. The aggregate records a descriptive group bootstrap, not an independent confidence guarantee: groups may share performers and 32 identical XML hash groups cross work boundaries. No group identities or per-group counts are published. This is not leave-one-work-out model selection, and the cohort was already explored. Binary SHA-256 was captured before the sweep, not after it.

### FurElise duration coverage (research, #165)

Run from the repository root after a release build:

    python evaluation/elise_sync.py PRIVATE_DATASET_ROOT target/release/bcno-apf.exe

The audit uses MIDI timeline v1 and visualizer metadata only, assuming
60000/1001 fps and a common zero origin. No pickle is loaded. The aggregate
in evaluation/elise_sync_aggregate.json covers 152 parsed performances
and one rejected input. All 337881 parsed notes fall within the nominal
frame duration. The maximum duration surplus is 161.1 seconds; do not
rescale timelines to equal total duration. This is coverage, not proof
of synchronization, contact, or fingering accuracy. The dataset revision
and source file checksums remain unverified. The local dataset README
reports CC BY-NC 4.0; no raw data or per-performance results are published.
The rejected input requires separate diagnosis.

### FürElise pieces and earlier use (research, #165)

FürElise can no longer serve as an independent test: #171 trained on 99 of its pieces and
scored 52 others. The owner's holdback of 142 pieces, decided on 2026-12-23 after #171 had
fixed its split, was lifted the same day for that reason.

The rules of `elise_labels.py` are set on pieces 5, 81, 146, 147 and 148 only. The other
pieces serve to compare its labels with those of #171, without changing the rules.

### Check of the FürElise finger labels (research, #165)

    python evaluation/elise_compare.py COMPACT out.json

[for_elise.py](for_elise.py), behind the second test, and [elise_labels.py](elise_labels.py)
were written separately. The second also uses the recorded key presses, gives struck and
held keys different fingers, and measures from the frames after the onset. Its constants
were fixed on five pieces before this comparison. Historical greedy-matching results on regenerated compact, quantized fingertips (not the original frozen labels):

| Pieces | Labelled by `for_elise.py` | Labelled by both | Same finger | Same finger where `sure` |
|---|---:|---:|---:|---:|
| All 153 | 81.9% of 339,987 notes | 275,279 | 98.9% | 99.7% |
| 52 of the second test | 80.1% of 101,204 | 80,212 | 98.9% | 99.7% |
| 5 development pieces | 83.0% of 18,767 | 15,447 | 98.9% | 99.7% |

By pianist, agreement is 97.9% to 99.5%. Another 6.5% of all notes get a sure label only
from `elise_labels.py`. Counts are in
[elise_compare_aggregate.json](elise_compare_aggregate.json).

- Agreement is conditional on both regenerated methods assigning a label and the historical greedy matcher finding a pair. The first method ignores the compact validity mask. The 52-piece subset contains 81,026 regenerated labels versus 80,968 historically scored labels; the difference of 58 remains unresolved. This comparison does not validate the original frozen labels.
- The current code uses ordered maximum-cardinality matching per pitch, not minimum total time error. The archived aggregate predates this change and must not be interpreted as its output. New runs report unmatched presses and notes, matched counts and summed absolute offsets. The new run is recorded separately in [elise_compare_ordered_aggregate.json](elise_compare_ordered_aggregate.json). All 338,821 presses matched, 1,166 of 339,987 MIDI rows did not; 272,173 of 275,279 jointly labelled rows agree. Mean absolute matched offset is 8.35 ms. The 15 pianist groups map one-to-one to local metadata subject IDs (separate audit). No historical system was rescored.
- This is not accuracy. Both rules read the same fitted hands, so an error of the motion
  is shared, and no human has checked these labels.
- The unlabelled fifth of the notes may be harder, and is not scored in the second test.
- No system was scored again.


### Reproduce the reduced comparison export

    python evaluation/elise_compare_export.py PRIVATE_FULL PRIVATE_METADATA PUBLIC_OUT

The full private output is retained separately. The exporter explicitly allowlists only three cohort aggregates and 13 numeric
fields, preventing per-pianist details and unexpected private keys from leaking.
It checks count invariants, derives unmatched press counts, checks the 153-piece
metadata membership and the one-to-one mapping of 15 pianist groups, and records
the historical discrepancy of 58 labels. Source SHA-256 hashes are checked
against raw, LF or CRLF byte representations; unrelated hashes are rejected.
The three count dictionaries were verified against the archived ordered aggregate.
The original full private output and metadata remain local and are never
included in the export. This is a provenance check, not a new scoring run.

The exporter is restricted to one archived comparison input by raw SHA-256
(`61d82344e95a5af52506d946c0b20754069f8e24e6f765a070c721a92990d255`)
and pinned F?rElise revision `ea14b581cbc33d8f2d0aca8e609e3e5c62423e50`.
The historical difference of 58 is documented for that archive only. The exporter
uses the Python standard library only, checks that per-pianist count sums equal
the all-cohort counts, and bounds the second-test counts by its four performer
groups (excluding piece 46 cannot be reconstructed from aggregated totals).
Missing fields are rejected except explicit sparse Counter zero fields. Source
hashes may match known LF/CRLF normalization, which is *not* proof of exact byte
identity. The complete archived input and metadata remain private.
