# SKY-Piano full-release inventory audit (#84)

Run with Python 3 (standard library only):

    python evaluation/sky_release_audit.py SKY_ROOT
    python -m unittest discover -s evaluation -p "test_sky_release_audit.py"

The wider SKY-Piano tests require their own dependencies, including POSIX fcntl
for the older frozen evaluator.

The audit reads authorized local metadata and imputed fingering CSVs. It emits
aggregate counts and the SHA-256 of the download manifest, not note sequences,
participant IDs or source paths. The manifest digest identifies the manifest
only; it is not verification of every downloaded file.

Observed on the v0.4.8 local release, manifest SHA-256
`7dea93a1eaa16f83452570bdcaf07e6999314df01108bec3f4e27270184629d6`:

- 1,111 labelled performance paths, 220 source takes, 17 participants,
  119,521 pseudo-labels: A 89,110; B 13,419; C 16,992.
- 100 clipped intervals overlap an earlier interval by more than 1 ms,
  across 33 source takes. These are not proven duplicate notes.
- 3 human-labelled files, 3 participants, 3 exact piece IDs.
- 5 performance paths have missing piece IDs.
- After excluding human-reference participants, exact human-reference piece IDs
  and missing piece IDs, the preliminary candidate pool has 76,619 pseudo-labels
  (A 53,768; B 8,051; C 14,800).

## Decision

Do not create random file/note-level train/test splits. Group by source
recording first; keep participants and canonical works separate when testing
generalization. Exact piece IDs are insufficient to resolve aliases, variants
of exercises, cross-corpus duplicates or same-work recordings. The preliminary
pool is **not** a frozen training split; it still needs canonical work mapping,
source-overlap deduplication and a split audit. Three human-reference files
have already informed development diagnostics, so they are not an untouched
final test. Issue #11's independent test remains protected.

Technique exercises account for 82,510 of the 119,521 labels; do not assume
that improvements on repetitive exercises generalize to repertoire. Compare
tier-filtered and confidence-aware learning against unchanged baseline on
human-reference development data before expanding training. Keep any final
test untouched, report coverage and failures, and report pseudo-label
agreement separately. No model is trained or accuracy improvement claimed here.
