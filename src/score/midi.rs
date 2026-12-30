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
    let (events, mut clock, _repairs) = parse(&bytes, false)?;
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
    parse_with_tempos(bytes, repair, None)
}

// Optional metadata observer uses the same validated native event loop. It
// stores only effective raw tempo values, not reconstructed BPM or lost data.
fn parse_with_tempos(
    bytes: &[u8],
    repair: bool,
    effective_tempos: Option<&mut BTreeMap<i32, u32>>,
) -> Result<(Vec<Event>, bem::Clock, Repairs)> {
    parse_native(bytes, repair, effective_tempos, false)
}

// Within a track ticks only advance, and each open queue is appended in
// that order. If the front began before this tick, it is the oldest eligible
// strike; otherwise all open strikes began at this tick. Either way the old
// search selected the front (same-tick strikes are handled as zero-length
// by the caller). Avoid rescanning a same-tick queue for every note-off.
fn take_open(open: &mut VecDeque<(i32, u8)>) -> Option<(i32, u8)> {
    open.pop_front()
}

fn parse_native(
    bytes: &[u8],
    repair: bool,
    mut effective_tempos: Option<&mut BTreeMap<i32, u32>>,
    reject_pedal: bool,
) -> Result<(Vec<Event>, bem::Clock, Repairs)> {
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
                    if let Some(tempos) = effective_tempos.as_deref_mut() {
                        tempos.insert(tick, t.as_int());
                    }
                }
                TrackEventKind::Midi { channel, message } => {
                    let ch = channel.as_int();
                    let (key, vel, on) = match message {
                        MidiMessage::NoteOn { key, vel } => {
                            (key.as_int(), vel.as_int(), vel.as_int() != 0)
                        }
                        MidiMessage::NoteOff { key, .. } => (key.as_int(), 0, false),
                        MidiMessage::Controller { controller, .. }
                            if reject_pedal && matches!(controller.as_int(), 64 | 66 | 67 | 69) =>
                        {
                            return Err("pedal controller in fixed-hand comparison".into());
                        }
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
                    let Some((start, velocity)) = take_open(open) else {
                        if !repair {
                            return Err("unmatched MIDI note-off".into());
                        }
                        repairs.unmatched_note_offs += 1;
                        continue;
                    };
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

// Strict native parsed attack/clock snapshot for read-only paired comparison.
// No repair, no BPM override, and no alternate note parser.
pub(super) fn comparison_snapshot(
    input: &str,
    left: bool,
    split: Option<i32>,
) -> Result<super::timeline_compare::Snapshot> {
    use super::timeline_compare::{incomparable, snapshot, Attack};
    use std::io::Read;
    let mut bytes = Vec::new();
    fs::File::open(input)
        .map_err(|_| incomparable("cannot read MIDI input"))?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| incomparable("cannot read MIDI input"))?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err(incomparable("MIDI input size limit"));
    }
    let (events, clock, _) =
        parse_native(&bytes, false, None, true).map_err(|e| match e.as_str() {
            "conflicting MIDI tempos" => incomparable("conflicting MIDI tempos"),
            "pedal controller in fixed-hand comparison" => incomparable("MIDI pedal controller"),
            _ => incomparable("native strict MIDI parser rejected input"),
        })?;
    let attacks = events
        .into_iter()
        .map(|e| Attack {
            on: e.note.on,
            off: e.note.off,
            pitch: e.note.p,
            left: left || split.is_some_and(|s| e.note.p < s),
        })
        .collect();
    snapshot(&clock, attacks)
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
    let json = joint_events(
        (events, clock, repairs),
        model,
        width,
        reattack,
        cross_weight,
        adaptive,
    )?;
    write_new_atomic(output, json.as_bytes())
}

/// The joint search takes at most this many attacks at once (#362).
const SEGMENT_ATTACKS: usize = 4096;
/// A longer piece is solved in at most this many parts, one search each, so
/// the whole piece uses at most this many times one search's limits.
const MAX_SEGMENTS: usize = 64;

fn joint_events(
    parsed: (Vec<Event>, bem::Clock, Repairs),
    model: Model,
    width: usize,
    reattack: bool,
    cross_weight: i64,
    adaptive: bool,
) -> Result<String> {
    let (events, clock, repairs) = parsed;
    let notes: Vec<_> = events.iter().map(|e| e.note).collect();
    let solve = |notes: &[Note], rolls: &mut Vec<String>| {
        solve_rolling(
            notes,
            &clock,
            &model,
            (width, reattack, cross_weight, adaptive),
            rolls,
        )
    };
    let mut rolls = Vec::new();
    let mut rows = Vec::with_capacity(events.len());
    let mut overlaps = 0;
    let head = match solve(&notes, &mut rolls) {
        Ok(plan) => {
            overlaps += plan.overlaps.len();
            push_rows(&mut rows, &events, &plan);
            format!("{},", plan.fields)
        }
        // Too many attacks for one search: solve the piece in parts (#362).
        Err(e)
            if model.relaxed
                && notes.len() > SEGMENT_ATTACKS
                && e.message == "joint preflight: Budget" =>
        {
            let starts = segment_starts(&notes, SEGMENT_ATTACKS)
                .ok_or("同じ時刻の打鍵が多すぎて、曲を区間に分けられません")?;
            if starts.len() > MAX_SEGMENTS {
                return Err(format!(
                    "曲が長すぎます: {}区間になり、上限の{MAX_SEGMENTS}区間（1区間{SEGMENT_ATTACKS}打鍵まで）を超えます",
                    starts.len()
                ));
            }
            let mut parts = Vec::new();
            let mut cut_releases = Vec::new();
            for (k, &start) in starts.iter().enumerate() {
                let end = starts.get(k + 1).copied().unwrap_or(notes.len());
                let until = notes.get(end).map(|n| n.on);
                let mut part = notes[start..end].to_vec();
                // A note still sounding where the next part starts is let go
                // there, so the parts never hold a key the next one strikes.
                if let Some(cut) = until {
                    for n in &mut part {
                        if n.off > cut {
                            cut_releases.push(format!(
                                r#"{{"pitch":{},"onset_tick":{},"previous_end_tick":{},"release_tick":{cut}}}"#,
                                n.p, n.on, n.off
                            ));
                            n.off = cut;
                        }
                    }
                }
                let plan = solve(&part, &mut rolls).map_err(|e| midi_located(e, &clock))?;
                overlaps += plan.overlaps.len();
                push_rows(&mut rows, &events[start..end], &plan);
                parts.push(format!(
                    r#"{{"start_tick":{},"end_tick":{},"attacks":{},{}}}"#,
                    notes[start].on,
                    until.map_or("null".to_string(), |t| t.to_string()),
                    end - start,
                    plan.fields
                ));
            }
            eprintln!(
                "注意: 打鍵が{}を超えるため、曲を{}区間に分けて解きました（境目で{}音を離しました）",
                SEGMENT_ATTACKS,
                parts.len(),
                cut_releases.len()
            );
            // The tempo fields every reader of one search's output also needs.
            format!(
                r#""schema":"joint-attack-v1","status":"feasible","divisions":{},"default_bpm":120,"override_bpm":{},"tempo_changes":[{}],"segments":[{}],"segment_releases":[{}],"#,
                clock.divisions,
                clock
                    .override_bpm
                    .map_or("null".to_string(), |b| b.to_string()),
                clock
                    .changes
                    .iter()
                    .map(|(t, b)| format!("[{t},{b}]"))
                    .collect::<Vec<_>>()
                    .join(","),
                parts.join(","),
                cut_releases.join(",")
            )
        }
        Err(e) => return Err(midi_located(e, &clock)),
    };
    if let Some(notice) = overlap_notice(overlaps, "") {
        eprintln!("{notice}");
    }
    let rolled = if rolls.is_empty() {
        String::new()
    } else {
        eprintln!(
            "注意: 左右どちらにどう分けても同時には弾けない和音{}個を、下から順にずらして（アルペジオとして）解きました",
            rolls.len()
        );
        format!(r#""rolled_chords":[{}],"#, rolls.join(","))
    };
    let repair = if model.repair_midi {
        format!(r#""midi_repairs":{},"#, repairs.json())
    } else {
        String::new()
    };
    Ok(format!(
        r#"{{{head}{rolled}"ppqn":{},{repair}"notes":[{}]}}"#,
        clock.divisions,
        rows.join(",")
    ))
}

fn push_rows(rows: &mut Vec<String>, events: &[Event], plan: &JointPlan) {
    rows.extend(events.iter().zip(&plan.map).map(|(e, &j)| {
        let (h, f) = plan.path[j];
        // A rolled note sounds later than written; others leave the field out.
        let on = plan.physical[j].on;
        let rolled = if on == e.note.on {
            String::new()
        } else {
            format!(r#","physical_onset_tick":{on}"#)
        };
        format!(r#"{{"pitch":{},"onset_tick":{},"end_tick":{},"physical_end_tick":{}{rolled},"track":{},"channel":{},"velocity":{},"hand":"{}","finger":{}{}}}"#,
            e.note.p, e.note.on, e.note.off, plan.physical[j].off, e.track, e.channel, e.velocity, ["right", "left"][h], f + 1, candidate_field(&plan.details, j))
    }));
}

/// Solves the attacks; when relaxed, a chord that no split of the hands can
/// play at once is rolled upward, as a notated roll is, and solved again (#362).
fn solve_rolling(
    notes: &[Note],
    clock: &bem::Clock,
    model: &Model,
    (width, reattack, cross_weight, adaptive): (usize, bool, i64, bool),
    rolls: &mut Vec<String>,
) -> std::result::Result<JointPlan, bem::SolveError> {
    let mut notes = notes.to_vec();
    let pins = vec![None; notes.len()];
    // Only the preflight reports a chord no split can play, before any search,
    // so a retry costs one preflight and the search itself runs once. Each roll
    // moves at least one note of the chord later; stop after one per attack.
    let limit = notes.len();
    for _ in 0..=limit {
        let error = match solve_joint(
            &notes,
            &pins,
            &[],
            clock,
            model,
            width,
            reattack,
            cross_weight,
            adaptive,
        ) {
            Ok(plan) => return Ok(plan),
            Err(e) => e,
        };
        let Some(tick) = error.tick.filter(|_| model.relaxed && error.unsplittable) else {
            return Err(error);
        };
        let mut group: Vec<usize> = (0..notes.len()).filter(|&i| notes[i].on == tick).collect();
        group.sort_by_key(|&i| (notes[i].p, i));
        // The roll ends before the next onset and the chord's shortest note.
        let next = notes.iter().map(|n| n.on).filter(|&on| on > tick).min();
        let room = group
            .iter()
            .map(|&i| notes[i].off - tick)
            .chain(next.map(|on| on - tick))
            .min()
            .unwrap_or(1);
        if group.len() < 2 || room < 2 {
            return Err(error);
        }
        let before: Vec<Note> = group.iter().map(|&i| notes[i]).collect();
        let squeezed = stagger(&mut notes, &group, (clock.divisions / 24).max(1), room)?;
        rolls.push(format!(
            r#"{{"onset_tick":{tick},"pitches":{:?},"physical_onset_ticks":{:?},"squeezed":{squeezed}}}"#,
            before.iter().map(|n| n.p).collect::<Vec<_>>(),
            group.iter().map(|&i| notes[i].on).collect::<Vec<_>>()
        ));
    }
    Err(format!("和音をずらす試し直しが{limit}回を超えました").into())
}

/// Where a part starts: at most `limit` attacks each, about equal in size, cut
/// where nothing sounds (the longest silence first), else where the fewest
/// notes sound. `notes` are sorted by onset. None when one onset alone has
/// more than `limit` attacks.
fn segment_starts(notes: &[Note], limit: usize) -> Option<Vec<usize>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    // For each first attack of an onset: notes still sounding there, and the
    // silence before it.
    let mut held = vec![usize::MAX; notes.len()];
    let mut silence = vec![0; notes.len()];
    let mut sounding = BinaryHeap::new();
    let mut last_off = i32::MIN;
    for (i, n) in notes.iter().enumerate() {
        if i > 0 && n.on != notes[i - 1].on {
            while sounding.peek().is_some_and(|&Reverse(off)| off <= n.on) {
                sounding.pop();
            }
            held[i] = sounding.len();
            silence[i] = n.on.saturating_sub(last_off).max(0);
        }
        sounding.push(Reverse(n.off));
        last_off = last_off.max(n.off);
    }
    let mut starts = vec![0];
    let mut start = 0;
    while notes.len() - start > limit {
        let remaining = notes.len() - start;
        let target = start + remaining.div_ceil(remaining.div_ceil(limit));
        let low = start + (target - start) / 2;
        let best = |from: usize| {
            (from..=start + limit)
                .filter(|&i| held[i] != usize::MAX)
                .min_by_key(|&i| (held[i], Reverse(silence[i]), i.abs_diff(target)))
        };
        // Near the middle first; else any onset that keeps the part short enough.
        let cut = best(low.max(start + 1)).or_else(|| best(start + 1))?;
        starts.push(cut);
        start = cut;
    }
    Some(starts)
}

/// A joint failure on MIDI, with where it stopped: the tick and the time.
fn midi_located(error: bem::SolveError, clock: &bem::Clock) -> String {
    let detail = error.message;
    let Some(tick) = error.tick else {
        return detail;
    };
    if detail.starts_with("同じ鍵") {
        return detail;
    }
    let seconds = timeline_seconds(clock, &[tick])[0];
    let hint = if error.unsplittable {
        "左右どちらにどう分けても、この打鍵は手の制約を満たせません。"
    } else if detail.contains("TransitionLimit") || detail.contains("Budget") {
        "探索の上限に達しました。"
    } else {
        ""
    };
    format!("両手: tick {tick}（{seconds:.1} 秒付近）で止まりました。{hint}詳細: {detail}")
}

// Keep one shared MIDI output representation for old and opt-in inference.
fn fingering_row(e: &Event, left: bool, finger: usize) -> (i32, i32, usize, u8, String) {
    (
        e.note.on,
        e.note.p,
        e.track,
        e.channel,
        format!(
            r#"{{"pitch":{},"onset_tick":{},"end_tick":{},"track":{},"channel":{},"velocity":{},"hand":"{}","finger":{}}}"#,
            e.note.p,
            e.note.on,
            e.note.off,
            e.track,
            e.channel,
            e.velocity,
            if left { "left" } else { "right" },
            finger + 1
        ),
    )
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
        let inputs = events
            .iter()
            .map(|e| super::learned_repair::Input {
                note: e.note,
                pin: None,
            })
            .collect::<Vec<_>>();
        super::learned_repair::validate_midi(&inputs)?;
        let (choices, diagnostic) = super::learned_repair::solve(
            &inputs,
            learned,
            model.history,
            &clock,
            model.weights.unwrap_or(bem::DEFAULT),
            budget,
        )?;
        if choices.len() != events.len() {
            return Err("hand repair event count mismatch".into());
        }
        let mut rows = events
            .iter()
            .zip(choices)
            .map(|(e, choice)| fingering_row(e, choice.left, choice.finger))
            .collect::<Vec<_>>();
        rows.sort();
        let text = format!(
            r#"{{{}"ppqn":{},{}"notes":[{}]}}"#,
            span_model_field(),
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
            let weights = model.weights.unwrap_or(bem::DEFAULT);
            let plan = match model.recovery {
                Some(recovery) => bem::solve_recovery_located(
                    notes,
                    &pins,
                    &clock,
                    width,
                    weights,
                    model.relaxed,
                    recovery,
                )
                .map_err(|e| e.message),
                None => bem::solve_history(
                    notes,
                    &pins,
                    &clock,
                    width,
                    weights,
                    model.relaxed,
                    model.history.map(|h| (h, &parts[1 - hand][..])),
                ),
            }
            .map_err(|e| format!("MIDI hand {hand}: no fingering (or beam exhausted): {e}"))?;
            (plan.path, plan.relaxed)
        };
        report.add(hand, notes, &path, &relaxed, &[]);
        for ((e, _), f) in group.iter().zip(path) {
            rows.push(fingering_row(e, hand == 1, f));
        }
    }
    rows.sort();
    let mut file = fs::File::create_new(output).map_err(|e| e.to_string())?;
    writeln!(
        file,
        r#"{{{}"ppqn":{},{}{}"notes":[{}]}}"#,
        span_model_field(),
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
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root =
        std::env::temp_dir().join(format!("bcno-hand-repair-{}-{stamp}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let input = root.join("input.mid");
    fs::write(&input, SINGLE_EVENT_FIXTURE).unwrap();
    let old = root.join("old.json");
    let new = root.join("new.json");
    let failed = root.join("failed.json");
    let run_test = |path: &std::path::Path, repair| {
        run(
            input.to_str().unwrap(),
            path.to_str().unwrap(),
            false,
            None,
            Model {
                hands: Some(super::learned_repair::test_model()),
                learned_repair_budget: repair,
                relaxed: false,
                ..Default::default()
            },
            None,
        )
    };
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
    let bytes = SINGLE_EVENT_FIXTURE;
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

// Same-tick duplicates have already been resolved by the existing parser.
// Include the implicit SMF default only if no explicit tempo exists at tick 0.
fn tempo_map_field(tempos: &BTreeMap<i32, u32>) -> String {
    let mut rows = Vec::new();
    if !tempos.contains_key(&0) {
        rows.push(r#"{"tick":0,"microseconds_per_quarter":500000,"explicit":false}"#.to_string());
    }
    rows.extend(tempos.iter().map(|(tick, tempo)| {
        format!(r#"{{"tick":{tick},"microseconds_per_quarter":{tempo},"explicit":true}}"#)
    }));
    format!(r#""tempo_map":[{}],"#, rows.join(","))
}

pub(super) fn export_timeline(
    input: &str,
    output: &str,
    repair: bool,
    include_tempo_map: bool,
) -> Result<()> {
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
    let mut effective_tempos = BTreeMap::new();
    let (events, clock, repairs) = parse_with_tempos(
        &bytes,
        repair,
        include_tempo_map.then_some(&mut effective_tempos),
    )?;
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
        r#"{{"version":1,"ppqn":{},{}{}"notes":[{}]}}"#,
        clock.divisions,
        if repair {
            format!(r#""midi_repairs":{},"#, repairs.json())
        } else {
            String::new()
        },
        if include_tempo_map {
            tempo_map_field(&effective_tempos)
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

    #[test]
    fn fifo_open_queue_matches_old_tick_selection() {
        // Abstract ordered timestamp/payload queues only; no MIDI material.
        fn old(open: &mut VecDeque<(i32, u8)>, tick: i32) -> Option<(i32, u8)> {
            let i = open
                .iter()
                .position(|&(start, _)| start < tick)
                .or((!open.is_empty()).then_some(0))?;
            open.remove(i)
        }
        fn check(values: &[(i32, u8)], tick: i32) {
            let mut a: VecDeque<_> = values.iter().copied().collect();
            let mut b = a.clone();
            loop {
                let x = old(&mut a, tick);
                let y = take_open(&mut b);
                assert_eq!(x, y);
                assert_eq!(a, b);
                if x.is_none() {
                    break;
                }
            }
        }
        fn enumerate(buf: &mut Vec<(i32, u8)>, first: i32, count: &mut usize) {
            for tick in first..=4 {
                check(buf, tick);
                *count += 1;
            }
            if buf.len() == 6 {
                return;
            }
            for t in first..=4 {
                buf.push((t, buf.len() as u8));
                enumerate(buf, t, count);
                buf.pop();
            }
        }
        let mut count = 0;
        enumerate(&mut vec![], 0, &mut count);
        assert_eq!(count, 791);

        // Interleaved push/pop makes the deque wrap and reuse storage; the
        // timestamp invariant and exact pair identity must still hold.
        let mut a = VecDeque::with_capacity(5);
        let mut b = VecDeque::with_capacity(5);
        for tick in 0..100 {
            for tag in 0..3 {
                a.push_back((tick, tag));
                b.push_back((tick, tag));
            }
            for _ in 0..2 {
                assert_eq!(old(&mut a, tick), take_open(&mut b));
            }
            assert_eq!(a, b);
        }
        while !a.is_empty() {
            assert_eq!(old(&mut a, 100), take_open(&mut b));
        }
        assert_eq!(take_open(&mut b), None);
    }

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

    // Keep the preexisting valid one-event technical fixture's note track
    // exactly (ON60 at 0, OFF60 at 480). Only prepend tempo metadata tracks.
    fn tempo_fixture(tempo_tracks: &[&[(u32, &[u8])]]) -> Vec<u8> {
        let existing = [(0, ON60), (480, OFF60)];
        let mut tracks = tempo_tracks.to_vec();
        tracks.push(&existing);
        smf(1, &tracks)
    }

    #[test]
    fn comparison_rejects_pedal_metadata_without_changing_ordinary_parser() {
        let source = tempo_fixture(&[&[(0, b"\xb0\x40\x7f")]]);
        let (ordinary, _, _) = parse(&source, false).unwrap();
        assert_eq!(ordinary.len(), 1);
        assert_eq!(
            parse_native(&source, false, None, true).err().as_deref(),
            Some("pedal controller in fixed-hand comparison")
        );
    }

    #[test]
    fn raw_effective_tempos_distinguish_equal_endpoint_seconds() {
        // Both use the same preexisting technical note track; only the tempo metadata differs.
        const T80: &[u8] = b"\xff\x51\x03\x0b\x71\xb0"; // 750000 us
        const T96: &[u8] = b"\xff\x51\x03\x09\x89\x68"; // 625000 us
        let a = tempo_fixture(&[&[(0, T120), (240, T80), (240, T100)]]);
        let b = tempo_fixture(&[&[(0, T96), (480, T100)]]);
        let mut ma = BTreeMap::new();
        let mut mb = BTreeMap::new();
        let (na, ca, _) = parse_with_tempos(&a, false, Some(&mut ma)).unwrap();
        let (nb, cb, _) = parse_with_tempos(&b, false, Some(&mut mb)).unwrap();
        assert_eq!(na.len(), 1);
        assert_eq!(nb.len(), 1);
        assert_eq!((na[0].note.on, na[0].note.off, na[0].note.p), (0, 480, 60));
        assert_eq!((nb[0].note.on, nb[0].note.off, nb[0].note.p), (0, 480, 60));
        let left = timeline_seconds(&ca, &[0, 480]);
        let right = timeline_seconds(&cb, &[0, 480]);
        assert!((left[1] - right[1]).abs() < 1e-12);
        assert!((left[1] - 0.625).abs() < 1e-12);
        assert_eq!(
            ma,
            BTreeMap::from([(0, 500000), (240, 750000), (480, 600000)])
        );
        assert_eq!(mb, BTreeMap::from([(0, 625000), (480, 600000)]));
        assert_ne!(tempo_map_field(&ma), tempo_map_field(&mb));
        assert_eq!(
            tempo_map_field(&ma),
            r#""tempo_map":[{"tick":0,"microseconds_per_quarter":500000,"explicit":true},{"tick":240,"microseconds_per_quarter":750000,"explicit":true},{"tick":480,"microseconds_per_quarter":600000,"explicit":true}],"#
        );
    }

    #[test]
    fn tempo_map_default_duplicate_conflict_and_raw_extremes() {
        // Tempo inputs differ only in metadata on the unchanged fixture.
        const MIN: &[u8] = b"\xff\x51\x03\x00\x00\x01";
        const MAX: &[u8] = b"\xff\x51\x03\xff\xff\xff";
        let bytes = tempo_fixture(&[&[(123, MIN), (1, MAX)]]);
        let mut tempos = BTreeMap::new();
        let (_, _, _) = parse_with_tempos(&bytes, false, Some(&mut tempos)).unwrap();
        assert_eq!(tempos, BTreeMap::from([(123, 1), (124, 16777215)]));
        assert_eq!(
            tempo_map_field(&tempos),
            r#""tempo_map":[{"tick":0,"microseconds_per_quarter":500000,"explicit":false},{"tick":123,"microseconds_per_quarter":1,"explicit":true},{"tick":124,"microseconds_per_quarter":16777215,"explicit":true}],"#
        );
        assert_eq!(
            tempo_map_field(&BTreeMap::new()),
            r#""tempo_map":[{"tick":0,"microseconds_per_quarter":500000,"explicit":false}],"#
        );

        tempos.clear();
        let equal = tempo_fixture(&[&[(0, T120)], &[(0, T120)]]);
        let (_, _, repairs) = parse_with_tempos(&equal, false, Some(&mut tempos)).unwrap();
        assert_eq!(repairs.tempo_overrides, 0);
        assert_eq!(tempos, BTreeMap::from([(0, 500000)]));
        tempos.clear();
        let clash = tempo_fixture(&[&[(0, T120)], &[(0, T100)]]);
        assert_eq!(
            parse_with_tempos(&clash, false, Some(&mut tempos))
                .err()
                .as_deref(),
            Some("conflicting MIDI tempos")
        );
        tempos.clear();
        let (_, _, repairs) = parse_with_tempos(&clash, true, Some(&mut tempos)).unwrap();
        assert_eq!(repairs.tempo_overrides, 1);
        assert_eq!(tempos, BTreeMap::from([(0, 600000)]));
        const ZERO: &[u8] = b"\xff\x51\x03\x00\x00\x00";
        let zero = tempo_fixture(&[&[(0, ZERO)]]);
        for repair in [false, true] {
            tempos.clear();
            assert_eq!(
                parse_with_tempos(&zero, repair, Some(&mut tempos))
                    .err()
                    .as_deref(),
                Some("zero MIDI tempo")
            );
        }
    }

    #[test]
    fn timeline_tempo_map_is_opt_in_not_new_default() {
        let root = std::env::temp_dir().join(format!(
            "bcno-tempo-meta-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let input = root.join("metadata.mid");
        let old = root.join("old.json");
        let new = root.join("new.json");
        // Retain the original "no MIDI notes" refusal for metadata-only
        // input, no matter whether the optional report is requested.
        fs::write(&input, smf(0, &[&[(123, T100)]])).unwrap();
        for include in [false, true] {
            assert_eq!(
                export_timeline(
                    input.to_str().unwrap(),
                    old.to_str().unwrap(),
                    false,
                    include
                )
                .err()
                .as_deref(),
                Some("no MIDI notes")
            );
            assert!(!old.exists());
        }
        // Reuse the unchanged one-event technical fixture, adding tempo metadata only.
        fs::write(&input, tempo_fixture(&[&[(123, T100)]])).unwrap();
        export_timeline(input.to_str().unwrap(), old.to_str().unwrap(), false, false).unwrap();
        export_timeline(input.to_str().unwrap(), new.to_str().unwrap(), false, true).unwrap();
        let baseline = r#"{"version":1,"ppqn":480,"notes":[{"pitch":60,"onset_tick":0,"end_tick":480,"onset_seconds":0,"end_seconds":0.574375,"track":1,"channel":0,"velocity":64}]}"#;
        assert_eq!(fs::read_to_string(&old).unwrap(), baseline);
        let field = r#""tempo_map":[{"tick":0,"microseconds_per_quarter":500000,"explicit":false},{"tick":123,"microseconds_per_quarter":600000,"explicit":true}],"#;
        let expected = baseline.replacen(r#""notes":"#, &format!(r#"{field}"notes":"#), 1);
        assert_eq!(fs::read_to_string(&new).unwrap(), expected);
        assert!(
            export_timeline(input.to_str().unwrap(), new.to_str().unwrap(), false, true).is_err()
        );
        assert_eq!(fs::read_to_string(&new).unwrap(), expected);
        fs::remove_dir_all(root).unwrap();
    }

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

#[cfg(any(test, target_arch = "wasm32"))]
fn browser_joint_budget(attacks: usize) -> usize {
    attacks.saturating_mul(20_000).clamp(5_000_000, 20_000_000)
}

#[test]
fn browser_joint_budget_bounds() {
    for (n, expected) in [
        (0, 5_000_000),
        (250, 5_000_000),
        (251, 5_020_000),
        (999, 19_980_000),
        (1000, 20_000_000),
        (4096, 20_000_000),
    ] {
        assert_eq!(browser_joint_budget(n), expected);
    }
}

#[cfg(target_arch = "wasm32")]
const BROWSER_ATTACKS: usize = 65536;

#[cfg(target_arch = "wasm32")]
pub(super) fn browser_joint(bytes: &[u8], mut model: Model, options: u32) -> Result<String> {
    model.repair_midi = options & 1024 != 0;
    let (events, clock, repairs) = parse(bytes, model.repair_midi)?;
    // Longer MIDI is solved in parts of at most SEGMENT_ATTACKS (#362); this
    // keeps a long piece within the page's time limit.
    if events.len() > BROWSER_ATTACKS {
        return Err(format!(
            "ブラウザ版で変換できる打鍵は{BROWSER_ATTACKS}までです（この MIDI は{}）。CLI を使ってください",
            events.len()
        ));
    }
    // Scale only non-diverse adaptive attempts, at most 20M each.
    // Four ordinary attempts, one diverse attempt and two releasing attempts
    // give a conservative aggregate ceiling of 140M transitions.
    model.browser_adaptive_budget = Some(browser_joint_budget(events.len()));
    joint_events(
        (events, clock, repairs),
        model,
        16,
        options & 512 != 0,
        DEFAULT_CROSS_WEIGHT,
        options & 2048 != 0,
    )
}

#[cfg(test)]
#[test]
fn the_browser_lets_go_of_blocking_notes_as_the_cli_does() {
    // The browser's MIDI path: joint_events at width 16 with a history model.
    let zero = |n: usize| vec!["0"; n].join(" ");
    let text = format!(
        "BEM-1-history-v1\n{}\n{}\n",
        zero(5 * 5 * 4 * bem::history::STEPS),
        zero(5 * 5 * 5 * bem::history::STEPS)
    );
    let learned: &'static _ = Box::leak(Box::new(
        bem::history::Learned::decode(text.as_bytes()).unwrap(),
    ));
    let bytes = super::midi_of(&super::held_into_a_leap());
    let model = || Model {
        history: Some(learned),
        relaxed: true,
        ..Default::default()
    };
    let json = joint_events(
        parse(&bytes, false).unwrap(),
        super::browser_midi_model(model()),
        16,
        false,
        DEFAULT_CROSS_WEIGHT,
        false,
    )
    .unwrap();
    assert!(
        json.contains(r#""blocked_releases":[{"pitch":53,"onset_tick":240,"previous_end_tick":557,"release_tick":480},"#),
        "{json}"
    );
    assert!(json.contains(r#""blocked_release_beams":[16],"#), "{json}");
    // Without it, the same search stops.
    assert!(joint_events(
        parse(&bytes, false).unwrap(),
        model(),
        16,
        false,
        DEFAULT_CROSS_WEIGHT,
        false
    )
    .is_err());
}

#[cfg(test)]
mod long_and_rolled {
    use super::*;

    fn note(p: i32, on: i32, off: i32) -> Note {
        Note { p, on, off }
    }

    fn solve(notes: &[Note], model: Model, adaptive: bool) -> Result<String> {
        joint_events(
            parse(&super::super::midi_of(notes), false).unwrap(),
            model,
            16,
            false,
            DEFAULT_CROSS_WEIGHT,
            adaptive,
        )
    }

    fn relaxed() -> Model {
        Model {
            relaxed: true,
            release_blocked: true,
            ..Default::default()
        }
    }

    #[test]
    fn parts_start_where_nothing_sounds_and_stay_within_the_limit() {
        // Eighth notes, legato, with a rest after the 7th and the 13th note.
        let mut notes = vec![];
        let mut on = 0;
        for i in 0..20 {
            notes.push(note(60 + (i % 5), on, on + 240));
            on += if i == 6 || i == 12 { 480 } else { 240 };
        }
        assert_eq!(segment_starts(&notes, 20), Some(vec![0]));
        // Ten at most: the rest after the 7th note, then after the 13th.
        assert_eq!(segment_starts(&notes, 10), Some(vec![0, 7, 13]));
        // With no rest, the cut falls where the fewest notes sound.
        let held: Vec<_> = (0..8)
            .map(|i| note(60 + i, i * 240, i * 240 + if i == 3 { 240 } else { 480 }))
            .collect();
        assert_eq!(segment_starts(&held, 6), Some(vec![0, 4]));
        // The only onset that keeps the first part short enough is before the
        // middle: one note, then an 8-note chord, at most 8 a part.
        let late: Vec<_> = std::iter::once(note(48, 0, 240))
            .chain((0..8).map(|i| note(60 + i, 240, 480)))
            .collect();
        assert_eq!(segment_starts(&late, 8), Some(vec![0, 1]));
        // One onset with more attacks than a part takes cannot be cut.
        let chord: Vec<_> = (0..5).map(|i| note(60 + i, 0, 240)).collect();
        assert_eq!(segment_starts(&chord, 4), None);
    }

    #[test]
    fn a_piece_longer_than_one_search_is_solved_in_parts() {
        // 4100 notes up and down a fifth, the last of each four held over the next.
        let notes: Vec<_> = (0..4100)
            .map(|i| {
                let on = i * 120;
                note(
                    60 + [0, 2, 4, 5, 7, 5, 4, 2][i as usize % 8],
                    on,
                    on + if i % 4 == 3 { 180 } else { 120 },
                )
            })
            .collect();
        let json = solve(&notes, relaxed(), false).unwrap();
        assert_eq!(
            json.matches(r#""onset_tick":"#).count(),
            4100 + json.matches(r#""release_tick":"#).count()
        );
        assert!(
            json.starts_with(
                r#"{"schema":"joint-attack-v1","status":"feasible","divisions":480,"default_bpm":120,"override_bpm":null,"tempo_changes":[],"segments":[{"start_tick":0,"#
            ),
            "{}",
            &json[..200]
        );
        assert_eq!(json.matches(r#""start_tick":"#).count(), 2);
        assert!(json.contains(r#""end_tick":null,"attacks":"#));
        assert!(json.contains(r#""segment_releases":[],"#));
        // --strict keeps the old stop.
        let strict = Model {
            relaxed: false,
            ..Default::default()
        };
        assert_eq!(
            solve(&notes, strict, false).unwrap_err(),
            "joint preflight: Budget"
        );
    }

    #[test]
    fn a_part_lets_go_of_a_note_still_sounding_where_the_next_part_starts() {
        // Every note is held over the next onset, so each cut releases one.
        let notes: Vec<_> = (0..4100)
            .map(|i| note(60 + (i % 3) * 2, i * 120, i * 120 + 150))
            .collect();
        let json = solve(&notes, relaxed(), false).unwrap();
        let releases = &json[json.find(r#""segment_releases":["#).unwrap()..];
        assert!(
            releases.starts_with(r#""segment_releases":[{"pitch":"#),
            "{}",
            &releases[..80]
        );
        // The released note ends where the next part starts.
        let cut = json.split(r#""end_tick":"#).nth(1).unwrap();
        let cut: i32 = cut[..cut.find(',').unwrap()].parse().unwrap();
        assert!(releases.contains(&format!(r#""release_tick":{cut}}}"#)));
        assert!(json.contains(&format!(r#""physical_end_tick":{cut},"#)));
    }

    #[test]
    fn a_chord_no_split_of_the_hands_can_play_is_rolled() {
        // F2 C3 A3 F5 at once: the left hand cannot reach a tenth and the right
        // hand cannot take A3 and F5, so it is played upward as a roll.
        let notes = [
            note(48, 0, 480),
            note(41, 480, 960),
            note(48, 480, 960),
            note(57, 480, 960),
            note(77, 480, 960),
            note(60, 960, 1440),
        ];
        let json = solve(&notes, relaxed(), false).unwrap();
        assert!(
            json.contains(r#""rolled_chords":[{"onset_tick":480,"pitches":[41, 48, 57, 77],"physical_onset_ticks":[480, 500, 520, 540],"squeezed":false}],"#),
            "{json}"
        );
        // Each note sounds at its place in the roll and, but the last, is let
        // go at the next note of the roll. The first keeps its written onset.
        assert!(
            json.contains(
                r#""pitch":41,"onset_tick":480,"end_tick":960,"physical_end_tick":500,"track""#
            ),
            "{json}"
        );
        for (p, on, end) in [(48, 500, 520), (57, 520, 540), (77, 540, 960)] {
            assert!(
                json.contains(&format!(
                    r#""pitch":{p},"onset_tick":480,"end_tick":960,"physical_end_tick":{end},"physical_onset_tick":{on},"#
                )),
                "{p} {json}"
            );
        }
        assert_eq!(json.matches(r#""physical_onset_tick":"#).count(), 3);
        // --strict stops, naming the time.
        let strict = Model {
            relaxed: false,
            ..Default::default()
        };
        let error = solve(&notes, strict, false).unwrap_err();
        assert!(
            error.starts_with("両手: tick 480（0.5 秒付近）で止まりました。左右どちらにどう分けても、この打鍵は手の制約を満たせません。詳細: joint preflight: IntrinsicAttack"),
            "{error}"
        );
    }

    #[test]
    fn a_piece_too_long_for_the_parts_stops() {
        // One attack more than the parts can take.
        let notes: Vec<_> = (0..(MAX_SEGMENTS * SEGMENT_ATTACKS) as i32 + 1)
            .map(|i| note(60 + i % 5, i * 120, i * 120 + 120))
            .collect();
        let error = solve(&notes, relaxed(), false).unwrap_err();
        assert!(
            error.starts_with("曲が長すぎます: 65区間になり、上限の64区間"),
            "{error}"
        );
    }

    #[test]
    fn an_adaptive_search_that_runs_out_goes_on_to_the_next_beam() {
        // Each ordinary adaptive beam stops at once on its transition limit;
        // the retry that keeps each way to hold the keys has its own budget.
        let notes: Vec<_> = (0..16)
            .map(|i| note(60 + (i % 5), i * 240, i * 240 + 240))
            .collect();
        let starved = |relaxed| Model {
            relaxed,
            browser_adaptive_budget: Some(1),
            ..Default::default()
        };
        let json = solve(&notes, starved(true), true).unwrap();
        assert!(json.contains(r#""diverse_beam":16,"#), "{json}");
        assert!(
            json.contains(r#""attempted_beams":[16, 32, 64, 128],"#),
            "{json}"
        );
        let error = solve(&notes, starved(false), true).unwrap_err();
        assert!(error.contains("TransitionLimit"), "{error}");
        assert!(error.contains("attempted beams [16]"), "{error}");
    }
}
