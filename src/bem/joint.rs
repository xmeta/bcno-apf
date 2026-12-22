//! Small-instance reference oracle for joint hand assignment.
//! Independent hand costs only; no inter-hand collision model.
use super::*;

#[derive(Debug, PartialEq, Eq)]
enum Failure {
    Budget,
    Infeasible,
    Invalid,
}

fn oracle(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: Features,
    budget: usize,
) -> Result<(i64, Vec<(usize, usize)>), Failure> {
    if notes.len() != pins.len()
        || notes
            .iter()
            .any(|n| n.on < 0 || n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
        || weights.iter().any(|w| !(0..=1000).contains(w))
        || clock.divisions < 0
        || clock
            .changes
            .iter()
            .any(|(&t, &b)| t < 0 || !b.is_finite() || b <= 0.)
        || clock
            .override_bpm
            .is_some_and(|b| !b.is_finite() || b <= 0.)
    {
        return Err(Failure::Invalid);
    }
    let count = 1usize
        .checked_shl(u32::try_from(notes.len()).map_err(|_| Failure::Budget)?)
        .ok_or(Failure::Budget)?;
    if count > budget || count > 4096 {
        return Err(Failure::Budget);
    }
    let mut best = None;
    for mask in 0..count {
        let mut path = vec![(0, 0); notes.len()];
        let mut total = 0;
        let mut feasible = true;
        for hand in 0..2 {
            let mut group: Vec<_> = notes
                .iter()
                .copied()
                .enumerate()
                .filter(|(i, _)| (mask >> i) & 1 == hand)
                .map(|(i, mut n)| {
                    if hand == 1 {
                        n.p = 124 - n.p;
                    }
                    (i, n)
                })
                .collect();
            group.sort_by_key(|(i, n)| (n.on, n.p, *i));
            if group.is_empty() {
                continue;
            }
            let ns: Vec<_> = group.iter().map(|(_, n)| *n).collect();
            let ps: Vec<_> = group.iter().map(|(i, _)| pins[*i]).collect();
            let Some(plan) = solve(&ns, &ps, clock, None, weights) else {
                feasible = false;
                break;
            };
            total += cost(plan.features, weights);
            for ((i, _), f) in group.into_iter().zip(plan.path) {
                path[i] = (hand, f);
            }
        }
        if feasible && best.as_ref().is_none_or(|b| &(total, path.clone()) < b) {
            best = Some((total, path));
        }
    }
    best.ok_or(Failure::Infeasible)
}

#[test]
fn wide_chord_and_budget() {
    let notes = [
        Note {
            p: 25,
            on: 0,
            off: 2,
        },
        Note {
            p: 74,
            on: 0,
            off: 2,
        },
    ];
    let clock = Clock::default();
    assert_eq!(
        oracle(&notes, &[None; 2], &clock, DEFAULT, 3),
        Err(Failure::Budget)
    );
    let (_, path) = oracle(&notes, &[None; 2], &clock, DEFAULT, 4).unwrap();
    assert_ne!(path[0].0, path[1].0);
    assert_eq!(
        oracle(&notes, &[Some(5), None], &clock, DEFAULT, 4),
        Err(Failure::Invalid)
    );
}

#[test]
fn infeasible_three_wide_notes() {
    let notes = [21, 60, 108].map(|p| Note { p, on: 0, off: 2 });
    assert_eq!(
        oracle(&notes, &[None; 3], &Clock::default(), DEFAULT, 8),
        Err(Failure::Infeasible)
    );
}

#[test]
fn independent_hand_model_does_not_enforce_shared_key_collision() {
    // Two overlapping pitches with the same key require separate hands in
    // this independent-hand model. A fixed pitch split cannot separate them.
    let notes = [
        Note {
            p: 60,
            on: 0,
            off: 2,
        },
        Note {
            p: 60,
            on: 1,
            off: 3,
        },
    ];
    let (_, path) = oracle(&notes, &[None; 2], &Clock::default(), DEFAULT, 4).unwrap();
    assert_ne!(path[0].0, path[1].0);
}

#[test]
fn invalid_time_and_parameters() {
    let clock = Clock::default();
    let bad = [Note {
        p: 60,
        on: -1,
        off: 1,
    }];
    assert_eq!(
        oracle(&bad, &[None], &clock, DEFAULT, 2),
        Err(Failure::Invalid)
    );
    let good = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    assert_eq!(
        oracle(&good, &[None], &clock, [i64::MAX; 9], 2),
        Err(Failure::Invalid)
    );
    let clock = Clock {
        override_bpm: Some(f64::NAN),
        ..Default::default()
    };
    assert_eq!(
        oracle(&good, &[None], &clock, DEFAULT, 2),
        Err(Failure::Invalid)
    );
}

#[test]
fn exhaustive_hand_and_finger_cost() {
    let clock = Clock::default();
    for notes in [
        [
            Note {
                p: 60,
                on: 0,
                off: 2,
            },
            Note {
                p: 64,
                on: 0,
                off: 2,
            },
            Note {
                p: 67,
                on: 2,
                off: 3,
            },
        ],
        [
            Note {
                p: 67,
                on: 2,
                off: 3,
            },
            Note {
                p: 64,
                on: 1,
                off: 3,
            },
            Note {
                p: 60,
                on: 0,
                off: 2,
            },
        ],
    ] {
        let pins = [None, Some(2), None];
        let mut best = None;
        for mut code in 0..1000 {
            let mut groups = [vec![], vec![]];
            for (i, mut n) in notes.iter().copied().enumerate() {
                let digit = code % 10;
                code /= 10;
                let hand = digit / 5;
                if hand == 1 {
                    n.p = 124 - n.p;
                }
                groups[hand].push((n, digit % 5, pins[i]));
            }
            let mut total = 0;
            let mut feasible = true;
            for group in &mut groups {
                group.sort_by_key(|(n, _, _)| (n.on, n.p));
                let ns: Vec<_> = group.iter().map(|x| x.0).collect();
                let fs: Vec<_> = group.iter().map(|x| x.1).collect();
                let ps: Vec<_> = group.iter().map(|x| x.2).collect();
                if !valid(&ns, &ps, &fs) {
                    feasible = false;
                    break;
                }
                let mut state = State::default();
                let mut start = 0;
                let mut prev = 0;
                while start < ns.len() {
                    let on = ns[start].on;
                    let end = ns.partition_point(|n| n.on <= on);
                    let attack = Attack {
                        notes: &ns[start..end],
                        ms: clock.ms(prev, on),
                        next: ns.get(end).map_or(i32::MAX, |n| n.on),
                    };
                    let mut fingers = [0; 5];
                    fingers[..end - start].copy_from_slice(&fs[start..end]);
                    let (new, phi) = attack.advance(state, fingers).unwrap();
                    state = new;
                    total += cost(phi, DEFAULT);
                    start = end;
                    prev = on;
                }
            }
            if feasible {
                best = Some(best.map_or(total, |b: i64| b.min(total)));
            }
        }
        assert_eq!(
            oracle(&notes, &pins, &clock, DEFAULT, 8).unwrap().0,
            best.unwrap()
        );
    }
    assert_eq!(oracle(&[], &[], &clock, DEFAULT, 1), Ok((0, vec![])));
    let notes = [Note {
        p: 60,
        on: 0,
        off: 1,
    }; 13];
    assert_eq!(
        oracle(&notes, &[None; 13], &clock, DEFAULT, 8192),
        Err(Failure::Budget)
    );
}
