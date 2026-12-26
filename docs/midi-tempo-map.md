# Exact effective SMF tempo metadata

The existing `midi-timeline INPUT.mid OUTPUT.json` version-1 JSON is unchanged. To include the authoritative native parser's effective tempo map, use:

```sh
bcno-apf midi-timeline input.mid output.json --tempo-map
```

The extra `tempo_map` array contains ascending absolute integer PPQN ticks and original integer microseconds per quarter note from effective Set Tempo metadata:

- `tick`, `microseconds_per_quarter`, and `explicit` (true for an actual tempo event).
- If there is no explicit tempo at tick 0, include `{"tick":0,"microseconds_per_quarter":500000,"explicit":false}` for the SMF default of 120 BPM.
- Include all effective tempo events, even outside the range of exported note endpoints. Identical events at a tick collapse into one effective entry.
- Without `--repair-midi`, conflicting tempo values at the same tick and other existing parser errors still fail. With the existing explicit repair flag, the parser's existing traversal/override rule selects the effective raw integer value; the existing `midi_repairs.tempo_overrides` counts conflicting overrides. Discarded conflicting values are not reconstructed or listed. Both flags may be specified in either order, once each.
- The existing note rows, PPQN, optional repair report, and default output are unchanged. Output is still written to a new file atomically and never overwrites an existing target.

Two different intermediate tempo maps can yield the same elapsed seconds at the note endpoints. Use the integer map, not inferred microsecond-rounded endpoint seconds, when validating equal-clock MIDI/MusicXML representations. The timeline map alone does not establish MIDI/MusicXML parity, context-model eligibility, or accuracy. It makes no claim about real repertoire or reconstructed notation.
