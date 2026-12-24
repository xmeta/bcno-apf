use super::*;
use midly::{Format, MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy)]
struct Event {
    note: Note,
    track: usize,
    channel: u8,
    velocity: u8,
}

pub(super) fn is_midi(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("mid") || s.eq_ignore_ascii_case("midi"))
}

/// Counts of `--repair-midi` normalizations. Without the option the parser
/// rejects these inputs instead (#28); with it every change is counted.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct Repairs {
    /// Note-ons while the same key was still sounding in that track and channel.
    overlapping_note_ons: u32,
    /// Earlier notes cut at the onset of a later strike of the same key.
    retriggered_notes: u32,
    /// Struck again at the same tick as an earlier strike of the same key.
    duplicate_notes: u32,
    unmatched_note_offs: u32,
    zero_length_notes: u32,
    /// Still open at the end of the track: closed at the track's last event, or
    /// also counted in `zero_length_notes` when that leaves no duration.
    unclosed_notes: u32,
    /// Tempo events replaced by a later different tempo at the same tick
    /// (later track, or later in the same track).
    tempo_overrides: u32,
    percussion_notes: u32,
    out_of_range_notes: u32,
}

impl Repairs {
    fn json(&self) -> String {
        format!(
            r#"{{"overlapping_note_ons":{},"retriggered_notes":{},"duplicate_notes":{},"unmatched_note_offs":{},"zero_length_notes":{},"unclosed_notes":{},"tempo_overrides":{},"percussion_notes":{},"out_of_range_notes":{}}}"#,
            self.overlapping_note_ons,
            self.retriggered_notes,
            self.duplicate_notes,
            self.unmatched_note_offs,
            self.zero_length_notes,
            self.unclosed_notes,
            self.tempo_overrides,
            self.percussion_notes,
            self.out_of_range_notes
        )
    }
}

fn parse(bytes: &[u8], repair: bool) -> Result<(Vec<Event>, bem::Clock, Repairs)> {
    let smf = Smf::parse(bytes).map_err(|e| e.to_string())?;
    if smf.header.format == Format::Sequential {
        return Err("MIDI type 2 unsupported".into());
    }
    let Timing::Metrical(ppqn) = smf.header.timing else {
        return Err("SMPTE timing unsupported".into());
    };
    if ppqn.as_int() == 0 {
        return Err("zero PPQN".into());
    }
    let mut clock = bem::Clock {
        divisions: i32::from(ppqn.as_int()),
        ..Default::default()
    };
    let mut repairs = Repairs::default();
    let mut events = vec![];
    for (track, ts) in smf.tracks.iter().enumerate() {
        let mut tick = 0i32;
        // Open strikes per (channel, key), oldest first. Without repair at
        // most one strike is open per key.
        let mut active: BTreeMap<(u8, u8), VecDeque<(i32, u8)>> = BTreeMap::new();
        let mut track_events = vec![];
        for ev in ts {
            tick = tick
                .checked_add(ev.delta.as_int() as i32)
                .ok_or("MIDI tick overflow")?;
            match ev.kind {
                TrackEventKind::Meta(MetaMessage::Tempo(t)) => {
                    if t.as_int() == 0 {
                        return Err("zero MIDI tempo".into());
                    }
                    let bpm = 60_000_000. / f64::from(t.as_int());
                    if clock
                        .changes
                        .insert(tick, bpm)
                        .is_some_and(|old| old != bpm)
                    {
                        if !repair {
                            return Err("conflicting MIDI tempos".into());
                        }
                        repairs.tempo_overrides += 1;
                    }
                }
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    let (key, vel, on) = match message {
                        MidiMessage::NoteOn { key, vel } => {
                            (key.as_int(), vel.as_int(), vel.as_int() != 0)
                        }
                        MidiMessage::NoteOff { key, .. } => (key.as_int(), 0, false),
                        _ => continue,
                    };
                    if ch == 9 || !(21..=108).contains(&key) {
                        if !repair {
                            return Err("non-piano-range or percussion note".into());
                        }
                        if on && ch == 9 {
                            repairs.percussion_notes += 1;
                        } else if on {
                            repairs.out_of_range_notes += 1;
                        }
                        continue;
                    }
                    let open = active.entry((ch, key)).or_default();
                    if on {
                        if !open.is_empty() {
                            if !repair {
                                return Err("overlapping MIDI note-on".into());
                            }
                            repairs.overlapping_note_ons += 1;
                        }
                        open.push_back((tick, vel));
                        continue;
                    }
                    // Pair with the oldest strike that began before this tick;
                    // a strike at this very tick is a zero-length note.
                    let Some(i) = open
                        .iter()
                        .position(|&(start, _)| start < tick)
                        .or((!open.is_empty()).then_some(0))
                    else {
                        if !repair {
                            return Err("unmatched MIDI note-off".into());
                        }
                        repairs.unmatched_note_offs += 1;
                        continue;
                    };
                    let (start, velocity) = open.remove(i).expect("index in range");
                    if tick <= start {
                        if !repair {
                            return Err("nonpositive MIDI note duration".into());
                        }
                        repairs.zero_length_notes += 1;
                        continue;
                    }
                    track_events.push(Event {
                        note: Note {
                            p: i32::from(key),
                            on: start,
                            off: tick,
                        },
                        track,
                        channel: ch,
                        velocity,
                    });
                }
                _ => {}
            }
        }
        for (&(ch, key), open) in &active {
            for &(start, velocity) in open {
                if !repair {
                    return Err("unclosed MIDI note".into());
                }
                repairs.unclosed_notes += 1;
                if tick <= start {
                    repairs.zero_length_notes += 1;
                    continue;
                }
                track_events.push(Event {
                    note: Note {
                        p: i32::from(key),
                        on: start,
                        off: tick,
                    },
                    track,
                    channel: ch,
                    velocity,
                });
            }
        }
        if repair {
            // One key cannot sound twice: a later strike ends the earlier one.
            // Only notes of the same track and channel are compared; the same
            // key sounding in two tracks or channels is left as it is.
            // Strikes at one tick merge into one note with the longest end
            // and the highest velocity.
            track_events.sort_by_key(|e| (e.channel, e.note.p, e.note.on, e.note.off));
            let mut kept: Vec<Event> = Vec::with_capacity(track_events.len());
            for e in track_events {
                if let Some(prev) = kept.last_mut() {
                    if prev.channel == e.channel
                        && prev.note.p == e.note.p
                        && e.note.on < prev.note.off
                    {
                        if e.note.on == prev.note.on {
                            repairs.duplicate_notes += 1;
                            prev.note.off = prev.note.off.max(e.note.off);
                            prev.velocity = prev.velocity.max(e.velocity);
                            continue;
                        }
                        repairs.retriggered_notes += 1;
                        prev.note.off = e.note.on;
                    }
                }
                kept.push(e);
            }
            track_events = kept;
        }
        events.extend(track_events);
    }
    events.sort_by_key(|e| (e.note.on, e.note.p, e.track, e.channel));
    if events.is_empty() {
        return Err("no MIDI notes".into());
    }
    Ok((events, clock, repairs))
}

fn read_events(input: &str, model: &Model) -> Result<(Vec<Event>, bem::Clock, Repairs)> {
    use std::io::Read;
    let mut bytes = vec![];
    fs::File::open(input)
        .map_err(|e| e.to_string())?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("MIDI input exceeds 16 MiB".into());
    }
    let (events, mut clock, repairs) = parse(&bytes, model.repair_midi)?;
    clock.override_bpm = model.bpm;
    Ok((events, clock, repairs))
}

pub(super) fn joint(
    input: &str,
    output: &str,
    model: Model,
    width: usize,
    reattack: bool,
    cross_weight: i64,
    adaptive: bool,
) -> Result<()> {
    if !output.to_ascii_lowercase().ends_with(".json") {
        return Err("MIDI output must be JSON".into());
    }
    let (events, clock, repairs) = read_events(input, &model)?;
    let notes: Vec<_> = events.iter().map(|e| e.note).collect();
    let JointPlan {
        physical,
        map,
        path,
        fields,
        details,
    } = solve_joint(
        &notes,
        &vec![None; notes.len()],
        &clock,
        &model,
        width,
        reattack,
        cross_weight,
        adaptive,
    )?;
    let rows = events.iter().zip(map).map(|(e,j)| {
        let (h,f)=path[j];
        format!(r#"{{"pitch":{},"onset_tick":{},"end_tick":{},"physical_end_tick":{},"track":{},"channel":{},"velocity":{},"hand":"{}","finger":{}{}}}"#,
            e.note.p,e.note.on,e.note.off,physical[j].off,e.track,e.channel,e.velocity,["right","left"][h],f+1,candidate_field(&details,j))
    }).collect::<Vec<_>>().join(",");
    let repair = if model.repair_midi {
        format!(r#""midi_repairs":{},"#, repairs.json())
    } else {
        String::new()
    };
    let json = format!(
        r#"{{{fields},"ppqn":{},{repair}"notes":[{rows}]}}"#,
        clock.divisions
    );
    write_new_atomic(output, json.as_bytes())
}

// Keep one shared MIDI output representation for old and opt-in inference.
fn fingering_row(e: &Event, left: bool, finger: usize) -> (i32, i32, usize, u8, String) {
    (e.note.on,e.note.p,e.track,e.channel,format!(
        r#"{{"pitch":{},"onset_tick":{},"end_tick":{},"track":{},"channel":{},"velocity":{},"hand":"{}","finger":{}}}"#,
        e.note.p,e.note.on,e.note.off,e.track,e.channel,e.velocity,if left{"left"}else{"right"},finger+1))
}

pub(super) fn run(
    input: &str,
    output: &str,
    left: bool,
    width: Option<usize>,
    model: Model,
    report_file: Option<&String>,
) -> Result<()> {
    if !output.to_ascii_lowercase().ends_with(".json") {
        return Err("MIDI output must be JSON".into());
    }
    if !left && model.split.is_none() && model.hands.is_none() {
        return Err(
            "MIDI requires --left, --split-midi N, --hand-model FILE or --auto-hands".into(),
        );
    }
    if model.classic {
        return Err("MIDI supports BEM only".into());
    }
    let (events, clock, repairs) = read_events(input, &model)?;
    if model.context_model.is_some() {
        // Contextual MIDI inference uses the same tempo range as MusicXML.
        if clock
            .changes
            .values()
            .any(|bpm| !(1.0..=1000.0).contains(bpm))
        {
            return Err("context MIDI tempo outside 1..1000 BPM".into());
        }
        // Strict SMF pairing is per track/channel. Reject overlapping copies
        // of the same physical key across them instead of silently collapsing
        // or shortening events before contextual inference.
        let mut ends = BTreeMap::new();
        for e in &events {
            if ends
                .insert(e.note.p, e.note.off)
                .is_some_and(|end| end > e.note.on)
            {
                return Err("context MIDI overlapping copies of the same key".into());
            }
        }
    }
    if let Some(budget) = model.learned_repair_budget {
        super::learned_repair::mode(model.hands.is_some(), !model.relaxed, width)?;
        if report_file.is_some() {
            return Err("learned-hand repair does not support a relaxation report".into());
        }
        let learned = model.hands.as_ref().ok_or("missing hand model")?;
        let inputs = events.iter().map(|e| super::learned_repair::Input {
            note: e.note, pin: None,
        }).collect::<Vec<_>>();
        super::learned_repair::validate_midi(&inputs)?;
        let (choices, diagnostic) = super::learned_repair::solve(
            &inputs, learned, model.history, &clock,
            model.weights.unwrap_or(bem::DEFAULT), budget,
        )?;
        if choices.len() != events.len() {
            return Err("hand repair event count mismatch".into());
        }
        let mut rows = events.iter().zip(choices).map(|(e, choice)|
            fingering_row(e, choice.left, choice.finger)).collect::<Vec<_>>();
        rows.sort();
        let text = format!(
            r#"{{"ppqn":{},{}"notes":[{}]}}"#,
            clock.divisions,
            if model.repair_midi {
                format!(r#""midi_repairs":{},"#, repairs.json())
            } else {
                String::new()
            },
            rows.into_iter().map(|r| r.4).collect::<Vec<_>>().join(",")
        ) + "\n";
        super::write_new_atomic(output, text.as_bytes())?;
        eprintln!("{}", diagnostic.line());
        return Ok(());
    }
    let mut report = super::RelaxationReport {
        divisions: clock.divisions,
        ..Default::default()
    };
    let played: Vec<_> = events.iter().map(|e| e.note).collect();
    let lefts = match &model.hands {
        Some(learned) => super::learned_hands(&played, learned, &clock)?,
        None => played
            .iter()
            .map(|n| left || model.split.is_some_and(|s| n.p < s))
            .collect(),
    };
    let mut rows = vec![];
    let groups = [0, 1].map(|hand| {
        let mut group: Vec<_> = events
            .iter()
            .zip(&lefts)
            .filter(|(_, &l)| usize::from(l) == hand)
            .map(|(e, _)| {
                let mut n = e.note;
                if hand == 1 {
                    n.p = 124 - n.p;
                }
                (e, n)
            })
            .collect();
        group.sort_by_key(|(_, n)| (n.on, n.p));
        group
    });
    let parts = [0, 1].map(|hand| groups[hand].iter().map(|(_, n)| *n).collect::<Vec<_>>());
    for (hand, group) in groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let notes = &parts[hand];
        let pins = vec![None; notes.len()];
        let (path, relaxed) = if let Some(weights) = model.context_model {
            bem::context::solve_with(notes, &pins, &clock, width, weights, model.relaxed)
                .map(|p| (p.path, p.relaxed))
                .map_err(|e| format!("MIDI hand {hand}: BEM-2: {e}"))?
        } else {
            let plan = bem::solve_history(
                notes,
                &pins,
                &clock,
                width,
                model.weights.unwrap_or(bem::DEFAULT),
                model.relaxed,
                model.history.map(|h| (h, &parts[1 - hand][..])),
            )
            .map_err(|e| format!("MIDI hand {hand}: no fingering (or beam exhausted): {e}"))?;
            (plan.path, plan.relaxed)
        };
        report.add(hand, notes, &path, &relaxed);
        for ((e, _), f) in group.iter().zip(path) {
            rows.push(fingering_row(e, hand == 1, f));
        }
    }
    rows.sort();
    let mut file = fs::File::create_new(output).map_err(|e| e.to_string())?;
    writeln!(
        file,
        r#"{{"ppqn":{},{}{}"notes":[{}]}}"#,
        clock.divisions,
        if model.repair_midi {
            format!(r#""midi_repairs":{},"#, repairs.json())
        } else {
            String::new()
        },
        if report.is_empty() {
            String::new()
        } else {
            format!(r#""relaxation":{{{}}},"#, report.fields())
        },
        rows.into_iter().map(|r| r.4).collect::<Vec<_>>().join(",")
    )
    .map_err(|e| e.to_string())?;
    if let Some(path) = report_file {
        report.write(path, input, output)?;
    }
    Ok(())
}

#[cfg(test)]
const SINGLE_EVENT_FIXTURE: &[u8] = b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x60MTrk\x00\x00\x00\x0c\x00\x90\x3c\x40\x60\x90\x3c\x00\x00\xff\x2f\x00";

#[test]
fn learned_repair_preserves_midi_json_and_refuses_failed_output() {
    // Reuse the existing opaque single-event SMF parser test fixture bytes.
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("bcno-hand-repair-{}-{stamp}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("input.mid");
    fs::write(&input, SINGLE_EVENT_FIXTURE).unwrap();
    let old = root.join("old.json");
    let new = root.join("new.json");
    let failed = root.join("failed.json");
    let run_test = |path: &std::path::Path, repair| run(
        input.to_str().unwrap(), path.to_str().unwrap(), false, None,
        Model { hands: Some(super::learned_repair::test_model()),
                learned_repair_budget: repair, relaxed: false, ..Default::default() },
        None
    );
    run_test(&old, None).unwrap();
    run_test(&new, Some(1000)).unwrap();
    let expected = fs::read(&old).unwrap();
    assert_eq!(fs::read(&new).unwrap(), expected);
    assert!(run_test(&failed, Some(1)).is_err());
    assert!(!failed.exists());
    assert!(run_test(&new, Some(1000)).is_err());
    assert_eq!(fs::read(&new).unwrap(), expected);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn parse_velocity_zero() {
    let bytes=SINGLE_EVENT_FIXTURE;
    let (events, clock, _) = parse(bytes, false).unwrap();
    assert_eq!(clock.divisions, 96);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].note.off, 96);
    assert!(parse(&bytes[..10], false).is_err());
}

/// Absolute elapsed seconds without the ergonomic duration clamp.
fn timeline_seconds(clock: &bem::Clock, ticks: &[i32]) -> Vec<f64> {
    let mut changes = clock.changes.iter().peekable();
    let mut pos = 0;
    let mut bpm = 120.;
    let mut seconds = 0.;
    let mut result = Vec::with_capacity(ticks.len());
    for &tick in ticks {
        while let Some(&(&at, &next)) = changes.peek() {
            if at > tick {
                break;
            }
            seconds += f64::from(at - pos) * 60. / (bpm * f64::from(clock.divisions));
            pos = at;
            bpm = next;
            changes.next();
        }
        seconds += f64::from(tick - pos) * 60. / (bpm * f64::from(clock.divisions));
        pos = tick;
        result.push(seconds);
    }
    result
}

#[test]
fn absolute_timeline_is_not_clamped() {
    let mut clock = bem::Clock {
        divisions: 480,
        ..Default::default()
    };
    clock.changes.insert(480, 60.);
    let actual = timeline_seconds(&clock, &[0, 480, 480, 960, 48000]);
    assert_eq!(actual, vec![0., 0.5, 0.5, 1.5, 99.5]);
}

pub(super) fn export_timeline(input: &str, output: &str, repair: bool) -> Result<()> {
    use std::io::Read;
    let mut bytes = Vec::new();
    fs::File::open(input)
        .map_err(|e| e.to_string())?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("MIDI input exceeds 16 MiB".into());
    }
    let (events, clock, repairs) = parse(&bytes, repair)?;
    let mut ticks: Vec<_> = events
        .iter()
        .flat_map(|e| [e.note.on, e.note.off])
        .collect();
    ticks.sort_unstable();
    ticks.dedup();
    let seconds = timeline_seconds(&clock, &ticks);
    let times: BTreeMap<_, _> = ticks.into_iter().zip(seconds).collect();
    let rows: Vec<_> = events.iter().map(|e| format!(
        r#"{{"pitch":{},"onset_tick":{},"end_tick":{},"onset_seconds":{},"end_seconds":{},"track":{},"channel":{},"velocity":{}}}"#,
        e.note.p, e.note.on, e.note.off, times[&e.note.on], times[&e.note.off],
        e.track, e.channel, e.velocity
    )).collect();
    let json = format!(
        r#"{{"version":1,"ppqn":{},{}"notes":[{}]}}"#,
        clock.divisions,
        if repair {
            format!(r#""midi_repairs":{},"#, repairs.json())
        } else {
            String::new()
        },
        rows.join(",")
    );
    super::write_new_atomic(output, json.as_bytes())
}

#[test]
fn timeline_integrates_multiple_fractional_tempo_intervals() {
    let mut clock = bem::Clock {
        divisions: 480,
        ..Default::default()
    };
    clock.changes.insert(0, 90.);
    clock.changes.insert(120, 120.);
    clock.changes.insert(240, 60.);
    let actual = timeline_seconds(&clock, &[0, 60, 360, 480]);
    let expected = [
        0.,
        1. / 12.,
        1. / 6. + 1. / 8. + 1. / 4.,
        1. / 6. + 1. / 8. + 1. / 2.,
    ];
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[cfg(test)]
mod repair_tests {
    use super::*;

    fn vlq(mut n: u32) -> Vec<u8> {
        let mut b = vec![(n & 0x7f) as u8];
        n >>= 7;
        while n > 0 {
            b.push((n & 0x7f) as u8 | 0x80);
            n >>= 7;
        }
        b.reverse();
        b
    }

    /// An SMF with PPQN 480; each track is a list of (delta, raw event).
    fn smf(format: u16, tracks: &[&[(u32, &[u8])]]) -> Vec<u8> {
        let mut out = b"MThd\x00\x00\x00\x06".to_vec();
        out.extend(format.to_be_bytes());
        out.extend((tracks.len() as u16).to_be_bytes());
        out.extend(480u16.to_be_bytes());
        for track in tracks {
            let mut body = vec![];
            for (delta, ev) in *track {
                body.extend(vlq(*delta));
                body.extend(*ev);
            }
            body.extend(b"\x00\xff\x2f\x00");
            out.extend(b"MTrk");
            out.extend((body.len() as u32).to_be_bytes());
            out.extend(body);
        }
        out
    }

    const ON60: &[u8] = b"\x90\x3c\x40";
    const OFF60: &[u8] = b"\x80\x3c\x00";
    const ON62: &[u8] = b"\x90\x3e\x40";
    const OFF62: &[u8] = b"\x80\x3e\x00";
    const T120: &[u8] = b"\xff\x51\x03\x07\xa1\x20";
    const T100: &[u8] = b"\xff\x51\x03\x09\x27\xc0";

    fn notes(bytes: &[u8]) -> (Vec<(i32, i32, i32)>, Repairs) {
        let (events, _, repairs) = parse(bytes, true).unwrap();
        (
            events
                .iter()
                .map(|e| (e.note.p, e.note.on, e.note.off))
                .collect(),
            repairs,
        )
    }

    fn check(bytes: &[u8], strict_error: &str, expected: &[(i32, i32, i32)], repairs: Repairs) {
        assert_eq!(parse(bytes, false).err().as_deref(), Some(strict_error));
        assert_eq!(notes(bytes), (expected.to_vec(), repairs));
    }

    #[test]
    fn restrike_while_held_cuts_the_earlier_note() {
        let bytes = smf(0, &[&[(0, ON60), (240, ON60), (240, OFF60), (240, OFF60)]]);
        check(
            &bytes,
            "overlapping MIDI note-on",
            &[(60, 0, 240), (60, 240, 720)],
            Repairs {
                overlapping_note_ons: 1,
                retriggered_notes: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn note_on_before_note_off_at_the_same_tick_pairs_oldest_first() {
        let bytes = smf(0, &[&[(0, ON60), (480, ON60), (0, OFF60), (480, OFF60)]]);
        check(
            &bytes,
            "overlapping MIDI note-on",
            &[(60, 0, 480), (60, 480, 960)],
            Repairs {
                overlapping_note_ons: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn duplicate_strikes_at_one_tick_become_one_note() {
        let bytes = smf(0, &[&[(0, ON60), (0, ON60), (240, OFF60), (240, OFF60)]]);
        check(
            &bytes,
            "overlapping MIDI note-on",
            &[(60, 0, 480)],
            Repairs {
                overlapping_note_ons: 1,
                duplicate_notes: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn duplicate_strikes_keep_the_longest_end_and_highest_velocity() {
        let soft = b"\x90\x3c\x20";
        let loud = b"\x90\x3c\x70";
        let bytes = smf(0, &[&[(0, soft), (0, loud), (240, OFF60), (240, OFF60)]]);
        let (events, _, repairs) = parse(&bytes, true).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!((events[0].note.on, events[0].note.off), (0, 480));
        assert_eq!(events[0].velocity, 0x70);
        assert_eq!(repairs.duplicate_notes, 1);
    }

    #[test]
    fn same_key_in_other_tracks_or_channels_is_not_repaired() {
        let other_channel = smf(
            0,
            &[&[
                (0, ON60),
                (0, b"\x91\x3c\x40"),
                (480, OFF60),
                (0, b"\x81\x3c\x00"),
            ]],
        );
        let other_track = smf(
            1,
            &[&[(0, ON60), (480, OFF60)], &[(240, ON60), (480, OFF60)]],
        );
        for bytes in [other_channel, other_track] {
            let (events, _, repairs) = parse(&bytes, true).unwrap();
            assert_eq!(events.len(), 2);
            assert_eq!(repairs, Repairs::default());
            let (strict, _, _) = parse(&bytes, false).unwrap();
            assert_eq!(strict.len(), 2);
        }
    }

    #[test]
    fn mixed_malformed_events_are_each_repaired_and_counted() {
        let bytes = smf(
            1,
            &[
                &[(0, T120)],
                &[
                    (0, T100),
                    (0, OFF62),
                    (0, ON60),
                    (240, ON60),
                    (0, b"\x99\x24\x40"),
                    (0, ON62),
                    (0, OFF62),
                    (240, OFF60),
                    (240, OFF60),
                    (0, b"\x89\x24\x00"),
                    (0, ON62),
                    (240, b"\xb0\x40\x00"),
                ],
            ],
        );
        assert_eq!(
            parse(&bytes, false).err().as_deref(),
            Some("conflicting MIDI tempos")
        );
        let (events, clock, repairs) = parse(&bytes, true).unwrap();
        assert_eq!(clock.changes.get(&0), Some(&100.));
        assert_eq!(
            events
                .iter()
                .map(|e| (e.note.p, e.note.on, e.note.off))
                .collect::<Vec<_>>(),
            [(60, 0, 240), (60, 240, 720), (62, 720, 960)]
        );
        assert_eq!(
            repairs,
            Repairs {
                overlapping_note_ons: 1,
                retriggered_notes: 1,
                duplicate_notes: 0,
                unmatched_note_offs: 1,
                zero_length_notes: 1,
                unclosed_notes: 1,
                tempo_overrides: 1,
                percussion_notes: 1,
                out_of_range_notes: 0,
            }
        );
    }

    #[test]
    fn later_tempo_at_the_same_tick_wins() {
        let across = smf(1, &[&[(0, T120)], &[(0, T100), (0, ON60), (480, OFF60)]]);
        let within = smf(0, &[&[(0, T120), (0, T100), (0, ON60), (480, OFF60)]]);
        for bytes in [across, within] {
            assert_eq!(
                parse(&bytes, false).err().as_deref(),
                Some("conflicting MIDI tempos")
            );
            let (_, clock, repairs) = parse(&bytes, true).unwrap();
            assert_eq!(clock.changes.get(&0), Some(&100.));
            assert_eq!(repairs.tempo_overrides, 1);
        }
        // An identical repeated tempo is not a conflict and is not counted.
        let same = smf(1, &[&[(0, T120)], &[(0, T120), (0, ON60), (480, OFF60)]]);
        assert_eq!(parse(&same, true).unwrap().2, Repairs::default());
    }

    #[test]
    fn unmatched_note_off_is_ignored() {
        let bytes = smf(0, &[&[(0, OFF62), (0, ON60), (480, OFF60)]]);
        check(
            &bytes,
            "unmatched MIDI note-off",
            &[(60, 0, 480)],
            Repairs {
                unmatched_note_offs: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn zero_length_note_is_dropped() {
        let bytes = smf(0, &[&[(0, ON60), (0, OFF60), (0, ON62), (480, OFF62)]]);
        check(
            &bytes,
            "nonpositive MIDI note duration",
            &[(62, 0, 480)],
            Repairs {
                zero_length_notes: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn unclosed_note_ends_with_its_track() {
        // The track ends 240 ticks after the open strike: it is closed there.
        let closed = smf(
            0,
            &[&[(0, ON60), (480, OFF60), (0, ON62), (240, b"\xb0\x40\x00")]],
        );
        check(
            &closed,
            "unclosed MIDI note",
            &[(60, 0, 480), (62, 480, 720)],
            Repairs {
                unclosed_notes: 1,
                ..Default::default()
            },
        );
        // The track ends at the strike itself: nothing remains to keep.
        let empty = smf(0, &[&[(0, ON60), (480, OFF60), (0, ON62)]]);
        check(
            &empty,
            "unclosed MIDI note",
            &[(60, 0, 480)],
            Repairs {
                unclosed_notes: 1,
                zero_length_notes: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn percussion_and_out_of_range_notes_are_dropped() {
        let bytes = smf(
            1,
            &[
                &[(0, ON60), (480, OFF60)],
                &[
                    (0, b"\x99\x24\x40"),
                    (120, b"\x89\x24\x00"),
                    (0, b"\x90\x14\x40"),
                    (120, b"\x80\x14\x00"),
                ],
            ],
        );
        check(
            &bytes,
            "non-piano-range or percussion note",
            &[(60, 0, 480)],
            Repairs {
                percussion_notes: 1,
                out_of_range_notes: 1,
                ..Default::default()
            },
        );
    }

    #[test]
    fn repair_keeps_rejecting_type_2_smpte_and_empty_input() {
        let type2 = smf(2, &[&[(0, ON60), (480, OFF60)]]);
        assert_eq!(
            parse(&type2, true).err().as_deref(),
            Some("MIDI type 2 unsupported")
        );
        let mut smpte = smf(0, &[&[(0, ON60), (480, OFF60)]]);
        smpte[12] = 0xe7; // -25 fps
        smpte[13] = 40;
        assert_eq!(
            parse(&smpte, true).err().as_deref(),
            Some("SMPTE timing unsupported")
        );
        let drums_only = smf(0, &[&[(0, b"\x99\x24\x40"), (120, b"\x89\x24\x00")]]);
        assert_eq!(
            parse(&drums_only, true).err().as_deref(),
            Some("no MIDI notes")
        );
    }

    #[test]
    fn valid_input_is_identical_with_and_without_repair() {
        let bytes = smf(
            1,
            &[
                &[(0, T120)],
                &[
                    (0, ON60),
                    (0, ON62),
                    (480, OFF60),
                    (0, OFF62),
                    (0, ON60),
                    (240, OFF60),
                ],
            ],
        );
        let (strict, strict_clock, _) = parse(&bytes, false).unwrap();
        let (repaired, repaired_clock, repairs) = parse(&bytes, true).unwrap();
        let key = |e: &Event| {
            (
                e.note.p, e.note.on, e.note.off, e.track, e.channel, e.velocity,
            )
        };
        assert_eq!(
            strict.iter().map(key).collect::<Vec<_>>(),
            repaired.iter().map(key).collect::<Vec<_>>()
        );
        assert_eq!(strict_clock.changes, repaired_clock.changes);
        assert_eq!(repairs, Repairs::default());
    }
}
