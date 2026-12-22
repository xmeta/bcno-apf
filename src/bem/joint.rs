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
            .any(|n| n.off <= n.on || !(21..=108).contains(&n.p))
        || pins.iter().flatten().any(|&f| f >= 5)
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
