//! Parser-neutral bridge into the opt-in strict-first internal API.
use crate::{bem, Note};

pub(super) const MAX_TRANSITIONS: u64 = 100_000_000;

pub(super) fn budget(text: &str) -> Result<u64, String> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err("--repair-learned-hands requires integer 1..100000000".into());
    }
    text.parse::<u64>()
        .ok()
        .filter(|n| (1..=MAX_TRANSITIONS).contains(n))
        .ok_or_else(|| "--repair-learned-hands requires integer 1..100000000".into())
}

pub(super) fn mode(has_model: bool, strict: bool, beam: Option<usize>) -> Result<(), String> {
    if !has_model || !strict || beam.is_some() {
        return Err(
            "--repair-learned-hands requires --hand-model and --strict without --beam".into(),
        );
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Input {
    /// Original true pitch, not the reflected left-hand coordinate.
    pub(super) note: Note,
    pub(super) pin: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Choice {
    pub(super) left: bool,
    pub(super) finger: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Diagnostic {
    repaired: bool,
    usage: bem::hand_repair::Usage,
}

impl Diagnostic {
    #[cfg(test)]
    pub(super) fn used_transitions(&self) -> u64 {
        self.usage.baseline + self.usage.geometry + self.usage.replay
    }
    pub(super) fn line(&self) -> String {
        format!(
            r#"HAND_REPAIR {{"version":1,"status":"{}","baseline_transitions":{},"geometry_transitions":{},"replay_transitions":{},"remaining":{}}}"#,
            if self.repaired {
                "repaired_optimal"
            } else {
                "preserved"
            },
            self.usage.baseline,
            self.usage.geometry,
            self.usage.replay,
            self.usage.remaining
        )
    }
}

fn allocate<T>(n: usize) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|e| e.to_string())?;
    Ok(v)
}

pub(super) fn solve(
    events: &[Input],
    hands: &bem::hands::Hands,
    history: Option<&bem::history::Learned>,
    clock: &bem::Clock,
    weights: bem::Features,
    transitions: u64,
) -> Result<(Vec<Choice>, Diagnostic), String> {
    let mut source = allocate(events.len())?;
    for (id, e) in events.iter().enumerate() {
        let id = u64::try_from(id).map_err(|_| "hand repair source index overflow")?;
        let pin = e
            .pin
            .map(u8::try_from)
            .transpose()
            .map_err(|_| "invalid finger pin")?;
        source.push(bem::hand_repair::Source {
            id,
            p: e.note.p,
            on: e.note.on,
            off: e.note.off,
            pin,
            lock: None,
        });
    }
    let r = bem::hand_repair::solve(
        &source,
        hands,
        history,
        clock,
        weights,
        bem::hand_repair::RepairLimits {
            transitions,
            states: 100_000,
            trace: 1_000_000,
            candidates: 4096,
            queue: 8192,
            indices: 500_000,
        },
    );
    // Never make a partial or unproven assignment available to a writer.
    let (repaired, verified) = match r.verdict {
        bem::hand_repair::Verdict::Preserved(v) => (false, v),
        bem::hand_repair::Verdict::RepairedOptimal(v) => (true, v),
        bem::hand_repair::Verdict::Rejected(error) => {
            return Err(format!(
                "learned-hand repair: {error:?}; baseline={} geometry={} replay={} remaining={}",
                r.usage.baseline, r.usage.geometry, r.usage.replay, r.usage.remaining
            ));
        }
    };
    if verified.output.len() != events.len() {
        return Err("hand repair source count mismatch".into());
    }
    let mut choices = allocate(events.len())?;
    for ((s, e), o) in source.iter().zip(events).zip(verified.output) {
        if o.id != s.id || o.finger >= 5 || e.pin.is_some_and(|p| p != usize::from(o.finger)) {
            return Err("hand repair source identity or finger mismatch".into());
        }
        choices.push(Choice {
            left: o.hand,
            finger: usize::from(o.finger),
        });
    }
    Ok((
        choices,
        Diagnostic {
            repaired,
            usage: r.usage,
        },
    ))
}

/// Native MIDI sends distinct source events to the old strict solver, rather
/// than MusicXML's same-onset coalescing. Do not silently change that contract.
/// The parser's existing, explicitly requested repairs happen before this check.
pub(super) fn validate_midi(events: &[Input]) -> Result<(), String> {
    let mut ends = [-1; 88];
    let mut last = None;
    for e in events {
        let n = e.note;
        if !(21..=108).contains(&n.p)
            || n.on < 0
            || n.off <= n.on
            || last.is_some_and(|p| p > (n.on, n.p))
        {
            return Err("invalid MIDI hand-repair event order or interval".into());
        }
        let end = &mut ends[(n.p - 21) as usize];
        if *end > n.on {
            return Err(
                "learned-hand repair does not accept overlapping MIDI copies of the same key"
                    .into(),
            );
        }
        *end = n.off;
        last = Some((n.on, n.p));
    }
    Ok(())
}

/// XML coalesces compatible simultaneous aliases. Ensure all original IDs
/// agree with the normalized-note index and none are missing before editing.
pub(super) fn normalized_path(
    notes: usize,
    mapping: &[usize],
    per_event: &[usize],
) -> Result<Vec<usize>, String> {
    if mapping.len() != per_event.len() {
        return Err("hand repair alias count mismatch".into());
    }
    let mut path = allocate(notes)?;
    path.resize(notes, None);
    for (&i, &f) in mapping.iter().zip(per_event) {
        let slot = path.get_mut(i).ok_or("invalid hand repair alias index")?;
        if f >= 5 || slot.is_some_and(|p| p != f) {
            return Err("hand repair alias finger conflict".into());
        }
        *slot = Some(f);
    }
    path.into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "hand repair missing alias".into())
}

#[cfg(test)]
pub(super) fn test_model() -> bem::hands::Hands {
    tests::model()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn note(p: i32, on: i32, off: i32, pin: Option<usize>) -> Input {
        Input {
            note: Note { p, on, off },
            pin,
        }
    }
    pub(super) fn model() -> bem::hands::Hands {
        // A tiny opaque coefficient fixture, not a trained model or score.
        let z = |n| vec!["0"; n].join(" ");
        let mut rows = vec!["BEM-1-hands-v1".into(), "1 1 1".into()];
        rows.extend([
            z(98 * 96),
            z(96),
            z(96 * 4),
            z(4),
            z(4),
            z(96 * 4),
            z(4),
            z(4),
            z(2),
            "-1".into(),
        ]);
        bem::hands::Hands::decode(rows.join("\n").as_bytes()).unwrap()
    }
    #[test]
    fn flag_and_mapping_contract() {
        for s in [
            "",
            "0",
            "-1",
            "1.5",
            "100000001",
            "18446744073709551616",
            " 1",
        ] {
            assert!(budget(s).is_err(), "{s}");
        }
        assert_eq!(budget("1"), Ok(1));
        assert_eq!(budget("100000000"), Ok(MAX_TRANSITIONS));
        for (has, strict, beam) in [
            (false, true, None),
            (true, false, None),
            (true, true, Some(1)),
        ] {
            assert!(mode(has, strict, beam).is_err());
        }
        assert!(mode(true, true, None).is_ok());
        assert_eq!(normalized_path(2, &[1, 0, 1], &[3, 2, 3]), Ok(vec![2, 3]));
        for (map, f) in [
            (&[0, 0][..], &[1, 2][..]),
            (&[0, 2], &[1, 1]),
            (&[0], &[1]),
            (&[0, 1], &[1, 5]),
            (&[0, 1], &[2]),
        ] {
            assert!(normalized_path(2, map, f).is_err());
        }
        assert_eq!(normalized_path(0, &[], &[]), Ok(vec![]));
        assert!(validate_midi(&[note(60, 0, 2, None), note(60, 2, 3, None)]).is_ok());
        assert!(validate_midi(&[note(60, 0, 2, None), note(60, 0, 1, None)]).is_err());
        assert!(validate_midi(&[note(60, 0, 3, None), note(60, 2, 4, None)]).is_err());
    }
    #[test]
    fn bridge_keeps_original_pins_and_refuses_partial() {
        let hm = model();
        let c = bem::Clock {
            divisions: 480,
            ..Default::default()
        };
        let w = bem::DEFAULT;
        let e = [
            note(64, 1, 4, Some(0)),
            note(60, 0, 4, Some(0)),
            note(60, 0, 3, None),
        ];
        let (r, d) = solve(&e, &hm, None, &c, w, 100_000).unwrap();
        assert!(d.repaired);
        assert_eq!(r.len(), 3);
        assert_eq!(r[1], r[2]);
        assert_ne!(r[0].left, r[1].left);
        assert_eq!(r[0].finger, 0);
        assert_eq!(r[1].finger, 0);
        let total = d.usage.baseline + d.usage.geometry + d.usage.replay;
        assert_eq!(solve(&e, &hm, None, &c, w, total).unwrap().0, r);
        assert!(solve(&e, &hm, None, &c, w, total - 1).is_err());
        assert!(solve(
            &[note(60, 0, 2, Some(0)), note(60, 0, 1, Some(1))],
            &hm,
            None,
            &c,
            w,
            total
        )
        .is_err());
        assert!(d.line().contains(r#""status":"repaired_optimal""#));
        let (plain, status) = solve(&[note(60, 0, 1, Some(2))], &hm, None, &c, w, 100).unwrap();
        assert_eq!(
            plain,
            vec![Choice {
                left: false,
                finger: 2
            }]
        );
        assert!(status.line().contains(r#""status":"preserved""#));
    }
}
