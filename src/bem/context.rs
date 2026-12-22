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
