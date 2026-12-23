use super::*;
use midly::{Format, MetaMessage, MidiMessage, Smf, Timing, TrackEventKind};
use std::collections::BTreeMap;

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

fn parse(bytes: &[u8]) -> Result<(Vec<Event>, bem::Clock)> {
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
    let mut events = vec![];
    for (track, ts) in smf.tracks.iter().enumerate() {
        let mut tick = 0i32;
        let mut active = BTreeMap::new();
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
                        return Err("conflicting MIDI tempos".into());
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
                        return Err("non-piano-range or percussion note".into());
                    }
                    if on {
                        if active.insert((ch, key), (tick, vel)).is_some() {
                            return Err("overlapping MIDI note-on".into());
                        }
                    } else {
                        let (start, velocity) =
                            active.remove(&(ch, key)).ok_or("unmatched MIDI note-off")?;
                        if tick <= start {
                            return Err("nonpositive MIDI note duration".into());
                        }
                        events.push(Event {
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
                _ => {}
            }
        }
        if !active.is_empty() {
            return Err("unclosed MIDI note".into());
        }
    }
    events.sort_by_key(|e| (e.note.on, e.note.p, e.track, e.channel));
    if events.is_empty() {
        return Err("no MIDI notes".into());
    }
    Ok((events, clock))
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
    if !left && model.split.is_none() {
        return Err("MIDI requires --left or --split-midi N".into());
    }
    if model.classic {
        return Err("MIDI supports BEM only".into());
    }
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
    let (events, mut clock) = parse(&bytes)?;
    clock.override_bpm = model.bpm;
    let mut report = super::RelaxationReport {
        divisions: clock.divisions,
        ..Default::default()
    };
    let mut rows = vec![];
    for hand in 0..2 {
        let mut group: Vec<_> = events
            .iter()
            .filter(|e| usize::from(left || model.split.is_some_and(|s| e.note.p < s)) == hand)
            .map(|e| {
                let mut n = e.note;
                if hand == 1 {
                    n.p = 124 - n.p;
                }
                (e, n)
            })
            .collect();
        group.sort_by_key(|(_, n)| (n.on, n.p));
        if group.is_empty() {
            continue;
        }
        let notes: Vec<_> = group.iter().map(|(_, n)| *n).collect();
        let plan = bem::solve_history(
            &notes,
            &vec![None; notes.len()],
            &clock,
            width,
            model.weights.unwrap_or(bem::DEFAULT),
            model.relaxed,
            model.history,
        )
        .map_err(|e| format!("MIDI hand {hand}: no fingering (or beam exhausted): {e}"))?;
        report.add(hand, &notes, &plan.path, &plan.relaxed);
        for ((e, _), f) in group.iter().zip(plan.path) {
            rows.push((e.note.on,e.note.p,e.track,e.channel,format!(
                r#"{{"pitch":{},"onset_tick":{},"end_tick":{},"track":{},"channel":{},"velocity":{},"hand":"{}","finger":{}}}"#,
                e.note.p,e.note.on,e.note.off,e.track,e.channel,e.velocity,if hand==0{"right"}else{"left"},f+1)));
        }
    }
    rows.sort();
    let mut file = fs::File::create_new(output).map_err(|e| e.to_string())?;
    writeln!(
        file,
        r#"{{"ppqn":{},{}"notes":[{}]}}"#,
        clock.divisions,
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

#[test]
fn parse_velocity_zero() {
    let bytes=b"MThd\x00\x00\x00\x06\x00\x00\x00\x01\x00\x60MTrk\x00\x00\x00\x0c\x00\x90\x3c\x40\x60\x90\x3c\x00\x00\xff\x2f\x00";
    let (events, clock) = parse(bytes).unwrap();
    assert_eq!(clock.divisions, 96);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].note.off, 96);
    assert!(parse(&bytes[..10]).is_err());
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

pub(super) fn export_timeline(input: &str, output: &str) -> Result<()> {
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
    let (events, clock) = parse(&bytes)?;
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
        r#"{{"version":1,"ppqn":{},"notes":[{}]}}"#,
        clock.divisions,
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
