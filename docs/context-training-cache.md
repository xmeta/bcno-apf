# BEM-2 contextual CRF topology cache (#13, #14)

The exact contextual trainer revisits the same immutable constrained inputs many times during weight optimization and quantized-objective evaluation. The valid transition topology and integer BEM features do not depend on the weights. They are now recorded during the first successful evaluation and replayed in exactly the old edge and merge order for subsequent complete evaluations.

This is the BEM-2 contextual expectation-semiring trainer, not BEM-1's separate CRF graph, not the learned BiLSTM/Transformer history or hand model, and not inference. The existing contextual DP remains the source of truth for recording and for fallback. Reusing an independently rebuilt BEM-1 graph would not preserve contextual weights, the old partial-failure counters, or the old merge order.

## Contract and costs

- One cache belongs to one immutable prepared score slice. Each slot denotes the free or reference partition for a particular hand in deterministic objective traversal order. Another prepared slice (even equal length) uses uncached evaluation. No cache survives a training call; timings/clock, pins, labels and ordered intervals are unchanged.
- Cache only fully successful partitions. Convert integer features and state indices to compact unsigned integers with checked conversion; an unrepresentable edge or allocation/cap failure drops the whole unfinished recording and disables that slot. Normal evaluation continues. No graph may certify a new feasible path.
- Total retained capacities of the slot vector and graph edge/layer vectors are capped at 16 MiB per training call, including the actual retained vector capacities. The unfinished candidate gets only the remaining cap and is checked after growth. This is not a strict transient allocation or process RSS limit: reallocation can temporarily hold both old/new buffers; allocator overhead, prepared input, DP values and other process memory are outside the cap.
- Replays charge all the same logical attempted transitions (including rejected ones), distinct-state counts and peak state count. A successful graph already satisfied the per-partition transition/state caps. If there is not enough remaining trial budget to replay it completely, evaluate through the original path so the partial failure order and counters stay exact. Witness/release trace logic is unchanged. Quantized-objective evaluation retains its separate default logical budget. The public training API, returned objective/gradient, stop reasons, fixed weights, and model format are unchanged.

## Reproduce and measured scope

The deterministic tests compare repeated weights, 108 objective/gradient and exact remaining-budget cases, capacity fallback, prepared identity mismatch, failed/overflowing recording, and 126 small plus one larger full training outcomes. Run:

    cargo test --locked --release cache_tests

The optional ignored test is a timing-only panel of four abstract interval-constraint inputs, with eight accepted optimization iterations, including cold recording and quantized evaluation. Use separate process invocations, varying order. For example (POSIX):

    BCNO_CRF_CACHE_MODE=old cargo test --locked --release cache_training_profile -- --ignored --nocapture
    BCNO_CRF_CACHE_MODE=new cargo test --locked --release cache_training_profile -- --ignored --nocapture

On the isolated Linux x86_64 test executable built with Rust 1.94.0 -O, five alternating fresh processes for each mode gave no cache 355.11 ms vs cache 78.95 ms median whole-training time (4.50x), including cold recording. Linux process VmHWM medians were 2868 vs 3668 KiB (+800 KiB); this is actual whole test-process peak RSS, not isolated solver memory. Both modes returned identical objective and fixed weights, stop IterationLimit, transitions 1,281,878, states 251,472, peak states 25; quantized evaluation transitions 49,303, states 9,672, peak 25. The earlier direct isolated executable with the same algorithm and panel measured 331.2 vs 77.6 ms and 1432 vs 2488 KiB; process sizes and timings differ by executable and run. The recorded graph capacity in that run was 1,185,264 bytes. A separate untouched original training-source executable also returned the same output.

Earlier profiling with a larger uncompressed graph representation showed the repeated geometry/state work is substantial on these abstract panels: 12 weight evaluations on 128 and 512 single-interval panels took 70.5/223.8 ms without reuse and 13.2/42.9 ms for warm reuse; cold graph build alone took 5.4/22.6 ms. These profiling numbers are not the final compact-cache implementation timings.

There is no timing threshold in CI. The gain depends on reuse frequency, state topology and the cache cap; an uncached or capacity-limited case need not speed up. There is no practical data/score/model training, human accuracy, end-to-end inference or SOTA claim from this synthetic benchmark. Existing production user data were not used.
