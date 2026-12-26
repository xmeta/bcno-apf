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

// Note events with tick and second timing, for `bcno-apf motion`.
pub(crate) struct TimedNote {
    pub pitch: i32,
    pub on_tick: i32,
    pub off_tick: i32,
    pub on_s: f64,
    pub off_s: f64,
    pub velocity: u8,
}

pub(crate) fn read_notes(input: &str, bpm: Option<f64>) -> Result<(Vec<TimedNote>, bem::Clock)> {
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
    clock.override_bpm = bpm;
    let notes = events
        .iter()
        .map(|e| TimedNote {
            pitch: e.note.p,
            on_tick: e.note.on,
            off_tick: e.note.off,
            on_s: clock.seconds(e.note.on),
            off_s: clock.seconds(e.note.off),
            velocity: e.velocity,
        })
        .collect();
    Ok((notes, clock))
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
        let plan = bem::solve(
            &notes,
            &vec![None; notes.len()],
            &clock,
            width,
            model.weights.unwrap_or(bem::DEFAULT),
        )
        .ok_or_else(|| format!("MIDI hand {hand}: no fingering (or beam exhausted)"))?;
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
        r#"{{"ppqn":{},"notes":[{}]}}"#,
        clock.divisions,
        rows.into_iter().map(|r| r.4).collect::<Vec<_>>().join(",")
    )
    .map_err(|e| e.to_string())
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
