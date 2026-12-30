//! Tests of the opt-in recovery cost (#224, phase A).
use super::*;

fn n(p: i32, on: i32, off: i32) -> Note {
    Note { p, on, off }
}

// One tick is one millisecond at the default 120 BPM.
fn ms_clock() -> Clock {
    Clock {
        divisions: 500,
        ..Clock::default()
    }
}

fn recovery(weight: i64, t: i64) -> Recovery {
    Recovery::new(weight, [t; 5]).unwrap()
}

// Recovery cost of a whole path from the absolute onset time of each finger's
// last attack, with no elapsed-time state, no sum of gaps and no merging of
// recovered fingers.
fn recovery_oracle(
    notes: &[Note],
    path: &[usize],
    clock: &Clock,
    weight: i64,
    ms: [i64; 5],
) -> i64 {
    let mut last = [None::<i64>; 5];
    let (mut total, mut start) = (0, 0);
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|v| v.on == on);
        let time = (clock.seconds(on) * 1e6).round() as i64;
        for &f in &path[start..end] {
            if let Some(d) = last[f].map(|l| (time - l).max(1000)) {
                let t = ms[f] * 1000;
                if d < t {
                    total += weight * (t - d).pow(2) / d.pow(2);
                }
            }
        }
        for &f in &path[start..end] {
            last[f] = Some(time);
        }
        start = end;
    }
    total
}

// BEM-1 cost of a whole path, or None if it breaks a hard limit.
fn plain_cost(
    notes: &[Note],
    pins: &[Option<usize>],
    path: &[usize],
    clock: &Clock,
    weights: Features,
) -> Option<i64> {
    if !valid(notes, pins, path) {
        return None;
    }
    let mut state = State::default();
    let (mut total, mut start, mut prev) = (0, 0, 0);
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|v| v.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |v| v.on),
        };
        let mut fs = [0; 5];
        fs[..end - start].copy_from_slice(&path[start..end]);
        let (new, a) = attack.advance(state, fs)?;
        state = new;
        total += cost(a, weights);
        start = end;
        prev = on;
    }
    Some(total)
}

fn solve_r(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: Features,
    r: Recovery,
) -> Option<Plan> {
    solve_recovery_located(notes, pins, clock, width, weights, false, r).ok()
}

#[test]
fn penalty_formula_and_bounds() {
    let r = recovery(12, 200);
    for (delta, expected) in [
        (1, 12 * 199 * 199),
        (50, 108),
        (75, 33),
        (100, 12),
        (150, 1),
        (199, 0),
        (200, 0),
        (500, 0),
    ] {
        assert_eq!(r.penalty(1, delta * 1000), expected, "delta={delta} ms");
    }
    // Fractions of a millisecond count; a delta below 1 ms counts as 1 ms.
    assert_eq!(
        r.penalty(1, 66_667),
        12 * 133_333i64.pow(2) / 66_667i64.pow(2)
    );
    assert_eq!(r.penalty(1, 500), r.penalty(1, 1000));
    assert_eq!(r.penalty(1, 199_999), 0);
    assert_eq!(
        recovery(1000, 200).penalty(1, 199_000),
        1000 * 1000i64.pow(2) / 199_000i64.pow(2)
    );
    assert!(Recovery::new(-1, [200; 5]).is_err());
    assert!(Recovery::new(1001, [200; 5]).is_err());
    assert!(Recovery::new(1, [0, 200, 200, 200, 200]).is_err());
    assert!(Recovery::new(1, [200, 200, 200, 200, 2001]).is_err());
    // The largest penalty stays far inside i64.
    let most = Recovery::new(1000, [2000; 5]).unwrap();
    assert_eq!(most.penalty(0, 1), 1000 * 1999 * 1999);
    assert_eq!(most.penalty(0, 0), 1000 * 1999 * 1999);
}

#[test]
fn elapsed_state_merges_only_recovered_fingers() {
    let r = Recovery::new(1, [100, 200, 300, 400, 500]).unwrap();
    let (rest, cost) = r.step([RESTED; 5], 60_000_000, &[0, 2]);
    assert_eq!((rest, cost), ([0, RESTED, 0, RESTED, RESTED], 0));
    let (rest, cost) = r.step(rest, 150_000, &[1]);
    // Thumb reached 100 ms and is recovered; the middle finger is not.
    assert_eq!((rest, cost), ([RESTED, 0, 150_000, RESTED, RESTED], 0));
    let (rest, cost) = r.step(rest, 50_000, &[2]);
    assert_eq!(cost, (300 - 200i64).pow(2) / 200i64.pow(2));
    assert_eq!(rest, [RESTED, 50_000, 0, RESTED, RESTED]);
    // The index finger is recovered exactly at 200 ms, not 1 us before.
    assert_eq!(r.step(rest, 149_999, &[0]).0[1], 199_999);
    assert_eq!(r.step(rest, 150_000, &[0]).0[1], RESTED);
}

#[test]
fn zero_weight_is_the_plain_objective() {
    let mut seed = 7u32;
    let mut draw = |m| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 12) % m
    };
    let clock = Clock {
        divisions: 8,
        ..Clock::default()
    };
    for case in 0..200 {
        let mut notes: Vec<Note> = (0..10)
            .map(|i| {
                let on = if case % 2 == 0 { i } else { i / 2 };
                n(
                    55 + draw(14) as i32,
                    on,
                    on + 1 + (case % 3 == 1) as i32 * draw(3) as i32,
                )
            })
            .collect();
        notes.sort_by_key(|v| (v.on, v.p));
        notes.dedup_by_key(|v| (v.on, v.p));
        let pins = vec![None; notes.len()];
        let zero = recovery(0, 150);
        for width in [None, Some(4)] {
            let plain = solve_history_located(&notes, &pins, &clock, width, DEFAULT, true, None);
            let same = solve_recovery_located(&notes, &pins, &clock, width, DEFAULT, true, zero);
            assert_eq!(
                plain
                    .as_ref()
                    .map(|p| (p.total_cost, &p.path, &p.relaxed))
                    .ok(),
                same.as_ref()
                    .map(|p| (p.total_cost, &p.path, &p.relaxed))
                    .ok(),
                "case {case}"
            );
            // The recovery search itself, with weight 0 but elapsed times still
            // telling states apart, finds the same exact optimum and tie.
            if width.is_none() {
                let split = sparse_or_relaxed_core(
                    &notes,
                    &pins,
                    &clock,
                    None,
                    |_, _| DEFAULT,
                    &mut None,
                    true,
                    None,
                    Some(&zero),
                );
                assert_eq!(
                    plain.map(|p| (p.total_cost, p.path, p.relaxed)).ok(),
                    split.map(|p| (p.total_cost, p.path, p.relaxed)).ok(),
                    "case {case}"
                );
            }
        }
    }
}

#[test]
fn matches_exhaustive_enumeration() {
    let mut seed = 2024u32;
    let mut draw = |m| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 12) % m
    };
    let mut checked = 0;
    for case in 0..240 {
        // A tick is 62.5 ms or 166.67 ms, so gaps are not whole milliseconds;
        // some cases change tempo.
        let mut clock = Clock {
            divisions: if case % 2 == 0 { 8 } else { 3 },
            ..Clock::default()
        };
        if case % 5 == 0 {
            clock.changes.insert(3, 70.);
        }
        let mut on = 0;
        let mut notes = Vec::new();
        for i in 0..4 {
            if i > 0 && !(case % 3 == 0 && draw(2) == 0) {
                on += 1 + draw(3) as i32;
            }
            let p = if case % 4 == 0 {
                60 + 2 * (i % 2)
            } else {
                58 + draw(12) as i32
            };
            notes.push(n(
                p,
                on,
                on + if case % 3 == 1 { 1 } else { 1 + draw(3) as i32 },
            ));
        }
        notes.sort_by_key(|v| (v.on, v.p));
        notes.dedup_by_key(|v| (v.on, v.p));
        let k = notes.len();
        let pins: Vec<_> = (0..k)
            .map(|_| (draw(5) == 0).then(|| draw(5) as usize))
            .collect();
        let weights = match case % 3 {
            0 => [0; 9],
            1 => [1, 3, 2, 0, 0, 0, 13, 0, 1],
            _ => DEFAULT,
        };
        let weight = [1, 12, 200][case % 3];
        let ms = match case % 4 {
            0 => [100; 5],
            1 => [200; 5],
            2 => [400; 5],
            _ => [80, 150, 220, 300, 600],
        };
        let mut best = None;
        for mut code in 0..5usize.pow(k as u32) {
            let path: Vec<usize> = (0..k)
                .map(|_| {
                    let f = code % 5;
                    code /= 5;
                    f
                })
                .collect();
            if pins
                .iter()
                .zip(&path)
                .any(|(p, &f)| p.is_some_and(|v| v != f))
            {
                continue;
            }
            if let Some(plain) = plain_cost(&notes, &pins, &path, &clock, weights) {
                let row = (
                    plain + recovery_oracle(&notes, &path, &clock, weight, ms),
                    path,
                );
                if best.as_ref().is_none_or(|old| &row < old) {
                    best = Some(row)
                }
            }
        }
        let r = Recovery::new(weight, ms).unwrap();
        let plan = solve_r(&notes, &pins, &clock, None, weights, r);
        if let Some(p) = &plan {
            let recount = recovery_oracle(&notes, &p.path, &clock, weight, ms);
            assert_eq!(
                p.total_cost,
                cost(p.features, weights) + recount,
                "case {case}"
            );
            checked += 1;
        }
        assert_eq!(
            best,
            plan.map(|p| (p.total_cost, p.path)),
            "case {case}: {notes:?} {pins:?}"
        );
    }
    assert!(checked > 150, "{checked}");
}

// Total cost of the cheapest path that keeps the given pins.
fn pinned(notes: &[Note], fingers: &[usize], weights: Features, r: Recovery) -> i64 {
    let pins: Vec<_> = fingers.iter().map(|&f| Some(f)).collect();
    solve_r(notes, &pins, &ms_clock(), None, weights, r)
        .unwrap()
        .total_cost
}

// A clock with one tempo from the start.
fn fine_clock(bpm: f64, divisions: i32) -> Clock {
    let mut clock = Clock {
        divisions,
        ..Clock::default()
    };
    clock.changes.insert(0, bpm);
    clock
}

// Recovery cost of pinned fingers, beside the plain cost of the same path.
fn added(notes: &[Note], fingers: &[usize], clock: &Clock, r: Recovery) -> i64 {
    let pins: Vec<_> = fingers.iter().map(|&f| Some(f)).collect();
    let with = solve_recovery_located(notes, &pins, clock, None, DEFAULT, true, r).unwrap();
    let plain = solve_history_located(notes, &pins, clock, None, DEFAULT, true, None).unwrap();
    assert_eq!(with.path, fingers);
    with.total_cost - plain.total_cost
}

#[test]
fn elapsed_time_does_not_drift_over_short_gaps() {
    // 40 BPM and 1000 divisions: a tick is 1.5 ms, and each gap rounds to 2 ms
    // in the other timing features. The thumb comes back after 100 such gaps:
    // 150 ms, not 200 ms.
    let clock = fine_clock(40., 1000);
    assert_eq!(clock.ms(0, 1), 2);
    let notes: Vec<_> = (0..=100).map(|i| n(60 + 2 * (i % 2), i, i + 1)).collect();
    let mut fingers: Vec<usize> = (0..=100).map(|i| 2 + i as usize % 2).collect();
    fingers[0] = 0;
    fingers[100] = 0;
    // Only the thumb has a recovery time that a 3 ms reuse does not reach.
    let r = Recovery::new(900, [200, 1, 1, 1, 1]).unwrap();
    assert_eq!(
        added(&notes, &fingers, &clock, r),
        900 * 50i64.pow(2) / 150i64.pow(2)
    );
    assert_eq!(
        recovery_oracle(&notes, &fingers, &clock, 900, [200, 1, 1, 1, 1]),
        100
    );
}

#[test]
fn recovery_boundary_and_tempo_changes() {
    // A tick is 0.5 ms: a reuse after 399 ticks pays, after 400 it does not.
    let clock = fine_clock(120., 1000);
    let r = recovery(1000, 200);
    let notes = |later| [n(60, 0, 1), n(62, later, later + 1)];
    assert_eq!(
        added(&notes(399), &[1, 1], &clock, r),
        1000 * 500i64.pow(2) / 199_500i64.pow(2)
    );
    assert_eq!(added(&notes(400), &[1, 1], &clock, r), 0);
    // The tempo halves between the attacks: 100 ticks at 120 BPM and 100 at 60
    // BPM with 500 divisions are 100 ms and 200 ms, so the reuse is after 300 ms.
    let mut clock = fine_clock(120., 500);
    clock.changes.insert(100, 60.);
    let notes = [n(60, 0, 1), n(62, 100, 101), n(64, 200, 201)];
    assert_eq!(
        added(&notes, &[1, 2, 1], &clock, recovery(1000, 400)),
        1000 * 100i64.pow(2) / 300i64.pow(2)
    );
}

#[test]
fn repeated_key_compares_same_finger_and_alternation() {
    // The legacy rapid-repetition rule is switched off to see the recovery
    // cost alone; the other terms stay as in DEFAULT.
    let mut weights = DEFAULT;
    weights[5] = 0;
    let r = recovery(12, 200);
    let mut table = String::new();
    for ioi in [50, 75, 100, 150, 200, 300, 500] {
        let notes: Vec<_> = (0..8).map(|i| n(60, i * ioi, i * ioi + ioi / 2)).collect();
        let same = pinned(&notes, &[1; 8], weights, r);
        let alternate = pinned(&notes, &[1, 2, 1, 2, 1, 2, 1, 2], weights, r);
        let plan = solve_r(&notes, &[None; 8], &ms_clock(), None, weights, r).unwrap();
        let repeats = plan.path.windows(2).filter(|w| w[0] == w[1]).count();
        table += &format!(
            "{ioi} ms: same {same}, alternate {alternate}, chosen {:?}\n",
            plan.path
        );
        assert!(plan.total_cost <= same.min(alternate), "{table}");
        if same < alternate {
            assert_eq!(repeats, 7, "{table}");
        }
        if ioi >= 200 {
            // No penalty is left once every gap reaches the recovery time.
            let plain =
                solve_history_located(&notes, &[None; 8], &ms_clock(), None, weights, false, None)
                    .unwrap();
            assert_eq!(
                (plan.total_cost, &plan.path),
                (plain.total_cost, &plain.path),
                "{table}"
            );
        }
        if ioi <= 100 {
            assert_eq!(repeats, 0, "{table}");
        }
    }
    println!("{table}");
}

#[test]
fn no_forced_alternation_when_switching_costs_more() {
    // Wrist displacement dominates: the same finger stays, even at 50 ms.
    let mut weights = DEFAULT;
    weights[5] = 0;
    weights[1] = 200;
    let notes: Vec<_> = (0..8).map(|i| n(60, i * 50, i * 50 + 25)).collect();
    let plan = solve_r(
        &notes,
        &[None; 8],
        &ms_clock(),
        None,
        weights,
        recovery(1, 200),
    )
    .unwrap();
    assert!(
        plan.path.windows(2).all(|w| w[0] == w[1]),
        "{:?}",
        plan.path
    );
}

#[test]
fn nonadjacent_reuse_and_chords() {
    let r = recovery(12, 200);
    let off = recovery(0, 200);
    // 2-3-2 at 50 ms: the index finger comes back after 100 ms.
    let notes = [n(60, 0, 25), n(62, 50, 75), n(60, 100, 125)];
    assert_eq!(
        pinned(&notes, &[1, 2, 1], DEFAULT, r) - pinned(&notes, &[1, 2, 1], DEFAULT, off),
        12
    );
    // A chord repeated after 100 ms: both of its fingers pay, once each.
    let chord = [n(60, 0, 50), n(64, 0, 50), n(60, 100, 150), n(64, 100, 150)];
    assert_eq!(
        pinned(&chord, &[0, 2, 0, 2], DEFAULT, r) - pinned(&chord, &[0, 2, 0, 2], DEFAULT, off),
        24
    );
    // A different chord of the same fingers after 300 ms pays nothing.
    let late = [n(60, 0, 50), n(64, 0, 50), n(62, 300, 350), n(65, 300, 350)];
    assert_eq!(
        pinned(&late, &[0, 2, 0, 2], DEFAULT, r),
        pinned(&late, &[0, 2, 0, 2], DEFAULT, off)
    );
}

#[test]
fn trill_and_beam_paths_are_verified() {
    let notes: Vec<_> = (0..16)
        .map(|i| n(60 + 2 * (i % 2), i * 50, i * 50 + 25))
        .collect();
    let r = recovery(12, 200);
    let exact = solve_r(&notes, &vec![None; 16], &ms_clock(), None, DEFAULT, r).unwrap();
    let recount = recovery_oracle(&notes, &exact.path, &ms_clock(), 12, [200; 5]);
    assert_eq!(exact.total_cost, cost(exact.features, DEFAULT) + recount);
    // A beam is an approximation of the same objective, never below the exact optimum.
    for width in [1, 2, 8, 64] {
        let beam = solve_r(
            &notes,
            &vec![None; 16],
            &ms_clock(),
            Some(width),
            DEFAULT,
            r,
        )
        .unwrap();
        let recount = recovery_oracle(&notes, &beam.path, &ms_clock(), 12, [200; 5]);
        assert_eq!(beam.total_cost, cost(beam.features, DEFAULT) + recount);
        assert!(beam.total_cost >= exact.total_cost);
    }
}

#[test]
fn infeasible_and_mismatched_inputs_fail() {
    let r = recovery(12, 200);
    let six: Vec<_> = (0..6).map(|i| n(60 + i, 0, 10)).collect();
    assert!(
        solve_recovery_located(&six, &[None; 6], &ms_clock(), None, DEFAULT, false, r).is_err()
    );
    assert!(
        solve_recovery_located(&six[..2], &[None; 3], &ms_clock(), None, DEFAULT, false, r)
            .is_err()
    );
}
