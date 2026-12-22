# BCNO-APF 0.2.0
Rust 2021, no dependencies. Right-hand simplified model, unchanged v0.1 objective and synthetic generator. Input assumes sorted onset and positive durations. Exact DP merges equal future-relevant states; beam truncates after merging. Beam widths are not guaranteed monotone. Exact DP has no state cap and can consume substantial memory for other scores. The final layer collapses all states because there is no future cost. Trace storage is O(sum retained states); no full prefix copies. Prefix ranks preserve deterministic lexicographic tie breaking. The verifier independently recomputes interval constraints and cost, but shares keyboard geometry. No anatomical validation.

Run:
```
cargo test --release
cargo run --release > results-v020.csv
```
CSV includes exact DP as width=exact, peak retained states, and merged candidate count. Five runs per condition, median microseconds, excluding verification and reference solve. Compare same kind,n,width against v0.1, noting merged beam can return different costs. Exact DP provides the reference for all lengths, but small-case tests compare against frozen v0.1 exhaustive search. No Rust compiler available in authoring container; compilation and runtime not verified.
