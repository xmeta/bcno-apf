# Fixed-hand native MIDI/MusicXML clock and attack comparison

The read-only diagnostic for #200 compares the native parser results used by fixed-hand BEM inference:

```sh
bcno-apf compare-timeline input.mid input.mxl --split-midi 60
bcno-apf compare-timeline input.mid input.musicxml --left
```

The XML input must be one score-partwise part and use supported staff numbers (1 or 2 for an explicit split; `--left` is the existing single-staff rule and does not override staff 2). A supplied split chooses the hand by pitch, not the original staff, in both formats. Use the same explicit hand rule for both formats. The diagnostic does not infer a human hand assignment or generate an output score. It does not use a learned assignment, a BPM override, or repair options.

- **ALIGNED:** identical integer PPQN/divisions; complete effective native tempo change-point map equal (native binary64 BPM bits, implicit 120 BPM normalized at tick 0); and identical sorted one-to-one physical attack tuples, by true pitch, onset/end ticks and fixed hand. Only aggregate JSON status, PPQN, tempo entry count, attack count and left/right counts are printed.
- **MISMATCH:** comparable PPQN but unequal native clock or physical attack tuples; diagnostic exits with failure and an aggregate category, not individual notes.
- **INCOMPARABLE:** unsupported/parsing input, different PPQN/divisions (not rescaled), tempo conflict, BEM-2 unsupported tempo, overlapping copies of the same physical key, ignored pedal controls, ties, grace notes or fixed-finger/previous learned-hand metadata on the XML side. These cannot establish the same simple fixed-hand contract. Diagnostic exits with failure; it does not change or reject files in the ordinary solver.

The existing single-part parser's ordinary tempo policy is not changed. In diagnostic mode conflicting tempos at the same tick are rejected; the existing MusicXML offset and divisions parser is used, not an independent parser. MIDI uses the existing strict SMF parser and rejects piano pedal controllers for this comparison. The same key touching at a half-open release boundary is not an overlap. Simultaneous copies, including across channels/hands, are rejected rather than normalized away. A redundant explicit tempo event after tick 0 conservatively differs; do not treat equal note-endpoint seconds as proof of equal clocks.

This establishes only equal **native parsed** timing, clock, and fixed-hand physical attack tuples under the stated restrictions; not identical notation, track/channel/velocity, expressive performance, repeating structures, actual fingering, relaxed behavior, model parity, or real accuracy. Use the same model and strict inference separately. No input is changed, no personal or individual note data is emitted by the comparator.
