//! Experimental transition-local motion proxy. Not a calibrated energy model.
//! No change to production features, weights or model format.

/// Distance in the existing wrist coordinate units; elapsed time in ms.
/// For normalized pitches 16..=108, x spans 18..=126. Subtracting
/// finger offsets 0..=8 gives wrist estimates in 10..=126, hence
/// displacement <=116 even for rounded chord averages.
/// Scale 10 and offset 10 ms are illustrative, not fitted.
/// Round to nearest integer, with half ties upward.
pub(super) fn motion_cost(distance: u32, ms: u32) -> Option<u64> {
    if ms == 0 || ms > 60_000 || distance > 128 {
        return None;
    }
    let d = u64::from(distance);
    let denominator = u64::from(ms) + 10;
    Some((10 * d * d + denominator / 2) / denominator)
}

#[test]
fn domain_and_monotonicity() {
    assert_eq!(motion_cost(0, 1), Some(0));
    assert_eq!(motion_cost(8, 20), Some(21));
    assert_eq!(motion_cost(8, 40), Some(13));
    assert_eq!(motion_cost(129, 1), None);
    assert_eq!(motion_cost(1, 0), None);
    assert_eq!(motion_cost(1, 60_001), None);
    for ms in 1..=60_000 {
        let mut previous = 0;
        for d in 0..=128 {
            let value = motion_cost(d, ms).unwrap();
            assert!(value >= previous);
            previous = value;
            if ms > 1 {
                assert!(value <= motion_cost(d, ms - 1).unwrap());
            }
            // Independent integer rounding characterization.
            let numerator = 10_i64 * i64::from(d).pow(2);
            let denominator = i64::from(ms) + 10;
            let residual = numerator - value as i64 * denominator;
            assert!(2 * residual >= -denominator);
            assert!(2 * residual < denominator);
        }
    }
}

#[test]
fn candidate_dependence() {
    // Same score and timing, different candidate wrist displacement.
    assert!(motion_cost(8, 40).unwrap() > motion_cost(4, 40).unwrap());
    // A fixed score-only penalty would cancel between these candidates.
    assert_eq!(motion_cost(4, 40), Some(3));
}

use super::{choices, cost, valid, Attack, Clock, Note, State, DEFAULT};

// Small exhaustive reference only; bounded to six notes (5^6 paths).
fn reference(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weight: i64,
) -> Option<(i64, Vec<usize>)> {
    assert!(notes.len() <= 6 && notes.len() == pins.len());
    assert!((0..=1000).contains(&weight));
    struct Search<'a> {
        notes: &'a [Note],
        pins: &'a [Option<usize>],
        clock: &'a Clock,
        weight: i64,
    }
    impl Search<'_> {
        fn visit(
            &self,
            start: usize,
            prev: i32,
            state: State,
            total: i64,
            path: &mut Vec<usize>,
            best: &mut Option<(i64, Vec<usize>)>,
        ) {
            let Self {
                notes,
                pins,
                clock,
                weight,
            } = *self;
            if start == notes.len() {
                if valid(notes, pins, path) {
                    let candidate = (total, path.clone());
                    if best.as_ref().is_none_or(|old| &candidate < old) {
                        *best = Some(candidate);
                    }
                }
                return;
            }
            let tick = notes[start].on;
            let end = start + notes[start..].partition_point(|n| n.on == tick);
            let attack = Attack {
                notes: &notes[start..end],
                ms: clock.ms(prev, tick),
                next: notes.get(end).map_or(i32::MAX, |n| n.on),
            };
            for fs in choices(&pins[start..end]) {
                if let Some((new, features)) = attack.advance(state, fs) {
                    let extra = motion_cost(features[1] as u32, attack.ms as u32).unwrap() as i64;
                    path.extend_from_slice(&fs[..end - start]);
                    self.visit(
                        end,
                        tick,
                        new,
                        total + cost(features, DEFAULT) + weight * extra,
                        path,
                        best,
                    );
                    path.truncate(start);
                }
            }
        }
    }
    let mut best = None;
    Search {
        notes,
        pins,
        clock,
        weight,
    }
    .visit(0, 0, State::default(), 0, &mut Vec::new(), &mut best);
    best
}

#[test]
fn zero_weight_matches_existing_solver() {
    use super::solve;
    let clock = Clock {
        divisions: 480,
        ..Clock::default()
    };
    let n = |p, on, off| Note { p, on, off };
    for notes in [
        vec![
            n(60, 0, 100),
            n(64, 120, 220),
            n(67, 240, 340),
            n(62, 360, 460),
        ],
        vec![
            n(60, 0, 300),
            n(64, 0, 100),
            n(67, 120, 220),
            n(69, 360, 460),
        ],
        vec![n(60, 0, 1), n(72, 120000, 120001)],
    ] {
        let pins = vec![None; notes.len()];
        let baseline = solve(&notes, &pins, &clock, None, DEFAULT).unwrap();
        assert_eq!(
            reference(&notes, &pins, &clock, 0),
            Some((baseline.total_cost, baseline.path))
        );
        let (value, path) = reference(&notes, &pins, &clock, 1).unwrap();
        assert!(valid(&notes, &pins, &path));
        assert!(value >= baseline.total_cost);
    }
}

#[test]
fn mono_matches_exhaustive_motion_reference() {
    use super::mono_objective;
    let clock = Clock {
        divisions: 480,
        ..Clock::default()
    };
    for pitches in [
        [60, 64, 67, 62],
        [60, 72, 60, 72],
        [60, 61, 62, 63],
        [72, 60, 64, 61],
    ] {
        for interval in [20, 120, 480, 120000] {
            let notes: Vec<_> = pitches
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    let on = i as i32 * interval;
                    Note { p, on, off: on + 1 }
                })
                .collect();
            for weight in [0, 1, 10, 100] {
                for pins in [[None; 4], [Some(0), None, None, Some(4)]] {
                    let plan = mono_objective(
                        &notes,
                        &pins,
                        &clock,
                        |_, _| DEFAULT,
                        None,
                        None,
                        |d, ms| weight * motion_cost(d as u32, ms as u32).unwrap() as i64,
                    )
                    .unwrap();
                    assert_eq!(
                        Some((plan.total_cost, plan.path)),
                        reference(&notes, &pins, &clock, weight)
                    );
                }
            }
        }
    }
}

#[test]
fn sparse_matches_exhaustive_motion_reference() {
    use super::sparse_objective;
    let n = |p, on, off| Note { p, on, off };
    for notes in [
        vec![
            n(60, 0, 300),
            n(64, 0, 100),
            n(67, 120, 220),
            n(69, 360, 460),
        ],
        vec![
            n(60, 0, 100),
            n(64, 0, 100),
            n(62, 120, 220),
            n(67, 120, 220),
        ],
        vec![n(60, 0, 300), n(84, 120, 220)],
        vec![n(60, 0, 1), n(72, 120000, 120001)],
    ] {
        for divisions in [120, 480, 960] {
            let clock = Clock {
                divisions,
                ..Clock::default()
            };
            for weight in [0, 1, 10, 100] {
                for pin_first in [None, Some(0), Some(4)] {
                    let mut pins = vec![None; notes.len()];
                    pins[0] = pin_first;
                    let plan = sparse_objective(
                        &notes,
                        &pins,
                        &clock,
                        None,
                        |_, _| DEFAULT,
                        &mut None,
                        None,
                        None,
                        |d, ms| weight * motion_cost(d as u32, ms as u32).unwrap() as i64,
                    );
                    match reference(&notes, &pins, &clock, weight) {
                        Some(expected) => {
                            let p = plan.unwrap();
                            assert_eq!((p.total_cost, p.path), expected);
                        }
                        None => assert!(matches!(
                            plan,
                            Err(super::SearchFailure::NoFeasibleState { .. })
                        )),
                    }
                }
            }
        }
    }
}

#[test]
fn normalized_keyboard_motion_domain() {
    assert_eq!(crate::x(16), 18);
    assert_eq!(crate::x(108), 126);
    let clock = Clock::default();
    let mut maximum = 0;
    for p in 16..=108 {
        for q in 16..=108 {
            for f in 0..5 {
                for g in 0..5 {
                    let notes = [
                        Note { p, on: 0, off: 1 },
                        Note {
                            p: q,
                            on: 1,
                            off: 2,
                        },
                    ];
                    let first = Attack {
                        notes: &notes[..1],
                        ms: clock.ms(0, 0),
                        next: 1,
                    };
                    let second = Attack {
                        notes: &notes[1..],
                        ms: clock.ms(0, 1),
                        next: i32::MAX,
                    };
                    let (state, a) = first.advance(State::default(), [f; 5]).unwrap();
                    assert_eq!(a[1], 0);
                    let (_, a) = second.advance(state, [g; 5]).unwrap();
                    let expected =
                        (crate::x(q) - 2 * g as i32 - crate::x(p) + 2 * f as i32).abs() as i64;
                    assert_eq!(a[1], expected);
                    maximum = maximum.max(a[1]);
                    assert!(motion_cost(a[1] as u32, second.ms as u32).is_some());
                }
            }
        }
    }
    assert_eq!(maximum, 116);
}
