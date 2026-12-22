//! Experimental score-only contextual factors, fixed-hand exact decoding.
use super::*;
type ContextWeights = [Features; 4];

// Two binary score-only attributes: chord and short inter-onset interval.
// First attack has no preceding interval.
fn context(attack: &Attack, first: bool) -> usize {
    usize::from(attack.notes.len() > 1) + 2 * usize::from(!first && attack.ms <= 150)
}

fn decode(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: ContextWeights,
) -> Option<(i64, Vec<usize>)> {
    if notes.len() != pins.len()
        || notes.len() > 128
        || weights.iter().flatten().any(|w| !(0..=1000).contains(w))
    {
        return None;
    }
    let mut layer = HashMap::from([(State::default(), (0i64, Vec::<usize>::new()))]);
    let (mut start, mut prev) = (0, 0);
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|n| n.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |n| n.on),
        };
        let w = weights[context(&attack, start == 0)];
        let mut next = HashMap::new();
        for (old, (total, path)) in layer {
            for fs in choices(&pins[start..end]) {
                if let Some((state, phi)) = attack.advance(old, fs) {
                    let mut path = path.clone();
                    path.extend_from_slice(&fs[..end - start]);
                    let item = (total + cost(phi, w), path);
                    let entry = next.entry(state).or_insert_with(|| item.clone());
                    if item < *entry {
                        *entry = item;
                    }
                }
            }
        }
        if next.is_empty() {
            return None;
        }
        layer = next;
        prev = on;
        start = end;
    }
    layer.into_values().min()
}

#[test]
fn contextual_exact_matches_enumeration() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    for tuples in [
        [(60, 0, 1), (61, 1, 2), (63, 2, 3), (65, 3, 4)],
        [(60, 0, 3), (64, 0, 1), (67, 1, 2), (69, 3, 4)],
    ] {
        let notes = tuples.map(|(p, on, off)| Note { p, on, off });
        for pin in [None, Some(0)] {
            let pins = [pin, None, None, None];
            for weights in [[DEFAULT; 4], [[0; 9], [1; 9], [3; 9], [7; 9]]] {
                let mut best = None;
                for mut code in 0..625 {
                    let path: Vec<_> = (0..4)
                        .map(|_| {
                            let f = code % 5;
                            code /= 5;
                            f
                        })
                        .collect();
                    if !valid(&notes, &pins, &path) {
                        continue;
                    }
                    let (mut start, mut prev, mut total) = (0, 0, 0);
                    let mut state = State::default();
                    while start < 4 {
                        let on = notes[start].on;
                        let end = notes.partition_point(|n| n.on <= on);
                        let attack = Attack {
                            notes: &notes[start..end],
                            ms: clock.ms(prev, on),
                            next: notes.get(end).map_or(i32::MAX, |n| n.on),
                        };
                        let mut fs = [0; 5];
                        fs[..end - start].copy_from_slice(&path[start..end]);
                        let (s, phi) = attack.advance(state, fs).unwrap();
                        state = s;
                        let c = usize::from(end - start > 1)
                            + 2 * usize::from(start > 0 && clock.ms(prev, on) <= 150);
                        total += cost(phi, weights[c]);
                        prev = on;
                        start = end;
                    }
                    let item = (total, path);
                    if best.as_ref().is_none_or(|b| item < *b) {
                        best = Some(item);
                    }
                }
                assert_eq!(decode(&notes, &pins, &clock, weights), best);
                if weights == [DEFAULT; 4] {
                    let plan = solve(&notes, &pins, &clock, None, DEFAULT).unwrap();
                    assert_eq!(best, Some((cost(plan.features, DEFAULT), plan.path)));
                }
            }
        }
    }
}

// Research lattice: retain parallel transitions for exact path multiplicity.
fn partition(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: [[f64; 9]; 4],
) -> Option<(f64, [[f64; 9]; 4])> {
    if notes.len() != pins.len()
        || notes.len() > 128
        || weights
            .iter()
            .flatten()
            .any(|w| !w.is_finite() || w.abs() > 1000.)
    {
        return None;
    }
    let mut layer = HashMap::from([(State::default(), (0., [[0.; 9]; 4]))]);
    let (mut start, mut prev, mut attempts) = (0, 0, 0usize);
    fn merge(a: &mut (f64, [[f64; 9]; 4]), b: (f64, [[f64; 9]; 4])) {
        let peak = a.0.max(b.0);
        let x = (a.0 - peak).exp();
        let y = (b.0 - peak).exp();
        for c in 0..4 {
            for j in 0..9 {
                a.1[c][j] = (x * a.1[c][j] + y * b.1[c][j]) / (x + y);
            }
        }
        a.0 = peak + (x + y).ln();
    }
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|n| n.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |n| n.on),
        };
        let c = context(&attack, start == 0);
        let candidates = choices(&pins[start..end]);
        let mut next = HashMap::new();
        for (old, (z, mean)) in layer {
            for &fs in &candidates {
                attempts += 1;
                if attempts > 1_000_000 {
                    return None;
                }
                if let Some((state, phi)) = attack.advance(old, fs) {
                    let mut m = mean;
                    for j in 0..9 {
                        m[c][j] += phi[j] as f64;
                    }
                    let item = (
                        z - phi
                            .iter()
                            .zip(weights[c])
                            .map(|(&v, w)| v as f64 * w)
                            .sum::<f64>(),
                        m,
                    );
                    match next.entry(state) {
                        std::collections::hash_map::Entry::Occupied(mut e) => {
                            merge(e.get_mut(), item)
                        }
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(item);
                        }
                    }
                }
            }
        }
        if next.is_empty() || next.len() > 10000 {
            return None;
        }
        layer = next;
        prev = on;
        start = end;
    }
    let mut values = layer.into_values();
    let mut result = values.next()?;
    for v in values {
        merge(&mut result, v);
    }
    Some(result)
}

#[test]
fn contextual_partition_gradient() {
    let notes = [
        Note {
            p: 60,
            on: 0,
            off: 1,
        },
        Note {
            p: 62,
            on: 1,
            off: 2,
        },
        Note {
            p: 65,
            on: 1,
            off: 2,
        },
        Note {
            p: 67,
            on: 5,
            off: 6,
        },
        Note {
            p: 69,
            on: 9,
            off: 10,
        },
        Note {
            p: 72,
            on: 9,
            off: 10,
        },
    ];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let pins = [None; 6];
    let w = [[0.1; 9]; 4];
    let (z, m) = partition(&notes, &pins, &clock, w).unwrap();
    assert!(z.is_finite());
    for c in 0..4 {
        for j in 0..9 {
            let mut a = w;
            let mut b = w;
            a[c][j] += 1e-5;
            b[c][j] -= 1e-5;
            let derivative = (partition(&notes, &pins, &clock, a).unwrap().0
                - partition(&notes, &pins, &clock, b).unwrap().0)
                / 2e-5;
            assert!((derivative + m[c][j]).abs() < 1e-6);
        }
    }
    assert_eq!(partition(&[], &[], &clock, w), Some((0., [[0.; 9]; 4])));
}

#[test]
fn contextual_partition_exhaustive() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let notes = [
        Note {
            p: 60,
            on: 0,
            off: 1,
        },
        Note {
            p: 62,
            on: 1,
            off: 2,
        },
        Note {
            p: 65,
            on: 1,
            off: 2,
        },
        Note {
            p: 67,
            on: 5,
            off: 6,
        },
    ];
    for pins in [[None; 4], [Some(0), None, None, None]] {
        for weights in [[[0.; 9]; 4], [[0.1; 9], [0.2; 9], [0.3; 9], [0.4; 9]]] {
            let mut paths = Vec::new();
            for mut code in 0..625 {
                let path: Vec<_> = (0..4)
                    .map(|_| {
                        let f = code % 5;
                        code /= 5;
                        f
                    })
                    .collect();
                if !valid(&notes, &pins, &path) {
                    continue;
                }
                let mut state = State::default();
                let mut phi = [[0.; 9]; 4];
                for (start, end, prev, c) in [(0, 1, 0, 0), (1, 3, 0, 3), (3, 4, 1, 0)] {
                    let attack = Attack {
                        notes: &notes[start..end],
                        ms: clock.ms(prev, notes[start].on),
                        next: notes.get(end).map_or(i32::MAX, |n| n.on),
                    };
                    let mut fs = [0; 5];
                    fs[..end - start].copy_from_slice(&path[start..end]);
                    let (next, a) = attack.advance(state, fs).unwrap();
                    state = next;
                    for j in 0..9 {
                        phi[c][j] += a[j] as f64;
                    }
                }
                let energy: f64 = phi
                    .iter()
                    .flatten()
                    .zip(weights.iter().flatten())
                    .map(|(a, b)| a * b)
                    .sum();
                paths.push(((-energy).exp(), phi));
            }
            let mass: f64 = paths.iter().map(|p| p.0).sum();
            let (z, m) = partition(&notes, &pins, &clock, weights).unwrap();
            assert!((z - mass.ln()).abs() < 1e-8);
            for c in 0..4 {
                for j in 0..9 {
                    let expected = paths.iter().map(|(p, a)| p * a[c][j]).sum::<f64>() / mass;
                    assert!((m[c][j] - expected).abs() < 1e-8);
                }
            }
        }
    }
}
