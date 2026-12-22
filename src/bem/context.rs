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
    if !valid_input(notes, pins, clock) || weights.iter().flatten().any(|w| !(0..=1000).contains(w))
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
        [(60, 0, 1), (62, 1, 2), (65, 1, 2), (67, 5, 6)],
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
#[derive(Debug, PartialEq, Eq)]
enum ContextError {
    InvalidInput,
    TransitionLimit,
    StateLimit,
    Infeasible,
    NumericalError,
}

fn valid_input(notes: &[Note], pins: &[Option<usize>], clock: &Clock) -> bool {
    notes.len() == pins.len()
        && notes.len() <= 128
        && notes
            .iter()
            .all(|n| (21..=108).contains(&n.p) && n.on >= 0 && n.off > n.on)
        && notes
            .windows(2)
            .all(|v| (v[0].on, v[0].p) < (v[1].on, v[1].p))
        && pins.iter().flatten().all(|&f| f < 5)
        && clock.divisions > 0
        && clock
            .changes
            .iter()
            .all(|(&t, &b)| t >= 0 && b.is_finite() && b > 0.)
        && clock.override_bpm.is_none_or(|b| b.is_finite() && b > 0.)
}

fn partition(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: [[f64; 9]; 4],
) -> Option<(f64, [[f64; 9]; 4])> {
    partition_limited(notes, pins, clock, weights, &mut 1_000_000).ok()
}

fn partition_limited(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: [[f64; 9]; 4],
    remaining: &mut usize,
) -> Result<(f64, [[f64; 9]; 4]), ContextError> {
    if !valid_input(notes, pins, clock)
        || weights
            .iter()
            .flatten()
            .any(|w| !w.is_finite() || w.abs() > 1000.)
    {
        return Err(ContextError::InvalidInput);
    }
    let mut local = 1_000_000usize;
    let mut layer = vec![(State::default(), (0., [[0.; 9]; 4]))];
    let (mut start, mut prev) = (0, 0);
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
        let mut indices = HashMap::new();
        let mut next: Vec<(State, (f64, [[f64; 9]; 4]))> = Vec::new();
        for (old, (z, mean)) in layer {
            for &fs in &candidates {
                if *remaining == 0 || local == 0 {
                    return Err(ContextError::TransitionLimit);
                }
                *remaining -= 1;
                local -= 1;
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
                    if let Some(&i) = indices.get(&state) {
                        let i: usize = i;
                        merge(&mut next[i].1, item);
                    } else {
                        if next.len() >= 10000 {
                            return Err(ContextError::StateLimit);
                        }
                        indices.insert(state, next.len());
                        next.push((state, item));
                    }
                }
            }
        }
        if next.is_empty() {
            return Err(ContextError::Infeasible);
        }
        layer = next;
        prev = on;
        start = end;
    }
    let mut values = layer.into_iter().map(|(_, v)| v);
    let mut result = values.next().ok_or(ContextError::Infeasible)?;
    for v in values {
        merge(&mut result, v);
    }
    Ok(result)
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

type Sample<'a> = (&'a [Note], &'a [Option<usize>], &'a Clock);
type Parameters = [[f64; 9]; 4];

fn objective(data: &[Sample<'_>], w: Parameters) -> Option<(f64, Parameters)> {
    objective_limited(data, w, &mut 20_000_000).ok()
}

fn objective_limited(
    data: &[Sample<'_>],
    w: Parameters,
    remaining: &mut usize,
) -> Result<(f64, Parameters), ContextError> {
    if data.is_empty() {
        return Err(ContextError::InvalidInput);
    }
    let mut loss = 0.;
    let mut grad = [[0.; 9]; 4];
    for &(notes, pins, clock) in data {
        if !valid_input(notes, pins, clock) || !pins.iter().any(Option::is_some) {
            return Err(ContextError::InvalidInput);
        }
        let (z, a) = partition_limited(notes, &vec![None; notes.len()], clock, w, remaining)?;
        let (q, b) = partition_limited(notes, pins, clock, w, remaining)?;
        loss += (z - q) / data.len() as f64;
        for c in 0..4 {
            for j in 0..9 {
                grad[c][j] += (b[c][j] - a[c][j]) / data.len() as f64;
            }
        }
    }
    for c in 0..4 {
        for j in 0..9 {
            loss += 0.005 * w[c][j] * w[c][j];
            grad[c][j] += 0.01 * w[c][j];
        }
    }
    if !loss.is_finite() || grad.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ContextError::NumericalError);
    }
    Ok((loss, grad))
}

#[derive(Debug, PartialEq, Eq)]
enum Stop {
    IterationLimit,
    NoImprovement,
    Budget,
}
#[derive(Debug)]
struct TrainingResult {
    weights: Parameters,
    initial: f64,
    objective: f64,
    updates: usize,
    stop: Stop,
    projected_residual: f64,
}
fn train_context(data: &[Sample<'_>]) -> Option<(Parameters, f64, f64)> {
    let r = train_limited(data, 20_000_000).ok()?;
    Some((r.weights, r.initial, r.objective))
}
fn train_limited(
    data: &[Sample<'_>],
    mut remaining: usize,
) -> Result<TrainingResult, ContextError> {
    let mut w = [DEFAULT.map(|v| v as f64 / 10.); 4];
    let mut current = objective_limited(data, w, &mut remaining)?;
    let initial = current.0;
    let mut updates = 0;
    let mut stop = Stop::IterationLimit;
    'outer: for _ in 0..30 {
        let mut step = 1.;
        let mut improved = false;
        for _ in 0..24 {
            let candidate = std::array::from_fn(|c| {
                std::array::from_fn(|j| (w[c][j] - step * current.1[c][j]).clamp(0., 10.))
            });
            let next = match objective_limited(data, candidate, &mut remaining) {
                Ok(v) => v,
                Err(ContextError::TransitionLimit) => {
                    stop = Stop::Budget;
                    break 'outer;
                }
                Err(e) => return Err(e),
            };
            if next.0 < current.0 {
                w = candidate;
                current = next;
                updates += 1;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            stop = Stop::NoImprovement;
            break;
        }
    }
    let mut residual = 0f64;
    for c in 0..4 {
        for j in 0..9 {
            residual = residual.max((w[c][j] - (w[c][j] - current.1[c][j]).clamp(0., 10.)).abs());
        }
    }
    Ok(TrainingResult {
        weights: w,
        initial,
        objective: current.0,
        updates,
        stop,
        projected_residual: residual,
    })
}

#[test]
fn contextual_training_objective() {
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
            p: 64,
            on: 2,
            off: 3,
        },
        Note {
            p: 65,
            on: 2,
            off: 3,
        },
        Note {
            p: 67,
            on: 6,
            off: 7,
        },
        Note {
            p: 69,
            on: 10,
            off: 11,
        },
        Note {
            p: 72,
            on: 10,
            off: 11,
        },
    ];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let pins = [Some(0), Some(1), Some(2), Some(3), None, None, None];
    let data = [(&notes[..], &pins[..], &clock)];
    let w = [[0.2; 9]; 4];
    let (_, g) = objective(&data, w).unwrap();
    for c in 0..4 {
        for j in 0..9 {
            let mut a = w;
            let mut b = w;
            a[c][j] += 1e-5;
            b[c][j] -= 1e-5;
            let d = (objective(&data, a).unwrap().0 - objective(&data, b).unwrap().0) / 2e-5;
            assert!((d - g[c][j]).abs() < 1e-6);
        }
    }
    let (trained, initial, final_loss) = train_context(&data).unwrap();
    assert!(final_loss < initial);
    assert!(trained.iter().flatten().all(|v| (0. ..=10.).contains(v)));
    assert!(objective(&[], w).is_none());
    assert!(objective(&[(&notes, &[None; 7], &clock)], w).is_none());
    eprintln!("context training NLL+L2: {initial} -> {final_loss}");
}

#[test]
fn contextual_partition_repeatable() {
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
            on: 3,
            off: 4,
        },
    ];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let w = [[0.13; 9]; 4];
    let first = partition(&notes, &[None; 4], &clock, w).unwrap();
    for _ in 0..32 {
        let next = partition(&notes, &[None; 4], &clock, w).unwrap();
        assert_eq!(first.0.to_bits(), next.0.to_bits());
        for c in 0..4 {
            for j in 0..9 {
                assert_eq!(first.1[c][j].to_bits(), next.1[c][j].to_bits());
            }
        }
    }
}

#[test]
fn contextual_shared_budget() {
    let notes = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let w = [[0.1; 9]; 4];
    let mut budget = 6;
    assert!(partition_limited(&notes, &[None], &clock, w, &mut budget).is_ok());
    assert_eq!(budget, 1);
    assert!(partition_limited(&notes, &[Some(0)], &clock, w, &mut budget).is_ok());
    assert_eq!(budget, 0);
    assert_eq!(
        partition_limited(&notes, &[None], &clock, w, &mut budget),
        Err(ContextError::TransitionLimit)
    );
    assert_eq!(
        partition_limited(&notes, &[], &clock, w, &mut budget),
        Err(ContextError::InvalidInput)
    );
    let data = [(&notes[..], &[Some(0)][..], &clock)];
    assert!(objective_limited(&data, w, &mut 5).is_err());
    assert!(objective_limited(&data, w, &mut 6).is_ok());
}

#[test]
fn contextual_invalid_inputs() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let notes = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    let w = [[0.1; 9]; 4];
    let mut budget = 100;
    assert_eq!(
        partition_limited(&notes, &[Some(5)], &clock, w, &mut budget),
        Err(ContextError::InvalidInput)
    );
    assert_eq!(
        partition_limited(&notes, &[None], &Clock::default(), w, &mut budget),
        Err(ContextError::InvalidInput)
    );
    assert_eq!(budget, 100);
    let data = [(&notes[..], &[Some(0)][..], &clock)];
    assert_eq!(
        objective_limited(&data, w, &mut 5),
        Err(ContextError::TransitionLimit)
    );
}

#[test]
fn contextual_training_budget_result() {
    let notes = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let data = [(&notes[..], &[Some(0)][..], &clock)];
    assert!(matches!(
        train_limited(&data, 5),
        Err(ContextError::TransitionLimit)
    ));
    let r = train_limited(&data, 6).unwrap();
    assert_eq!(r.stop, Stop::Budget);
    assert_eq!(r.updates, 0);
    assert_eq!(r.initial.to_bits(), r.objective.to_bits());
    assert_eq!(r.weights, [DEFAULT.map(|v| v as f64 / 10.); 4]);
    assert!(r.projected_residual.is_finite());
    let a = train_limited(&data, 20_000_000).unwrap();
    let b = train_limited(&data, 20_000_000).unwrap();
    assert_eq!(a.stop, b.stop);
    assert_eq!(a.updates, b.updates);
    assert_eq!(a.objective.to_bits(), b.objective.to_bits());
    assert_eq!(
        a.projected_residual.to_bits(),
        b.projected_residual.to_bits()
    );
    for c in 0..4 {
        for j in 0..9 {
            assert_eq!(a.weights[c][j].to_bits(), b.weights[c][j].to_bits());
        }
    }
}

const QUANT_SCALE: f64 = 100.;
fn quantize(w: Parameters) -> Result<ContextWeights, ContextError> {
    if w.iter()
        .flatten()
        .any(|v| !v.is_finite() || !(0. ..=10.).contains(v))
    {
        return Err(ContextError::InvalidInput);
    }
    Ok(w.map(|row| row.map(|v| (v * QUANT_SCALE).round() as i64)))
}
fn quantized_objective(data: &[Sample<'_>], w: ContextWeights) -> Result<f64, ContextError> {
    if w.iter().flatten().any(|v| !(0..=1000).contains(v)) {
        return Err(ContextError::InvalidInput);
    }
    let dequantized = w.map(|row| row.map(|v| v as f64 / QUANT_SCALE));
    Ok(objective_limited(data, dequantized, &mut 20_000_000)?.0)
}
#[test]
fn contextual_quantization_contract() {
    let w = std::array::from_fn(|c| std::array::from_fn(|j| (c * 9 + j) as f64 * 0.271));
    let q = quantize(w).unwrap();
    for c in 0..4 {
        for j in 0..9 {
            assert!((w[c][j] - q[c][j] as f64 / QUANT_SCALE).abs() <= 0.005000000001);
        }
    }
    assert_eq!(quantize([[10.; 9]; 4]).unwrap(), [[1000; 9]; 4]);
    assert_eq!(quantize([[0.; 9]; 4]).unwrap(), [[0; 9]; 4]);
    for v in [f64::NAN, f64::INFINITY, -0.01, 10.01] {
        assert_eq!(quantize([[v; 9]; 4]), Err(ContextError::InvalidInput));
    }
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
            p: 64,
            on: 2,
            off: 3,
        },
        Note {
            p: 65,
            on: 2,
            off: 3,
        },
        Note {
            p: 67,
            on: 6,
            off: 7,
        },
        Note {
            p: 69,
            on: 10,
            off: 11,
        },
        Note {
            p: 72,
            on: 10,
            off: 11,
        },
    ];
    let pins = [Some(0), Some(1), Some(2), Some(3), None, None, None];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let data = [(&notes[..], &pins[..], &clock)];
    let r = train_limited(&data, 20_000_000).unwrap();
    let q = quantize(r.weights).unwrap();
    let loss = quantized_objective(&data, q).unwrap();
    assert!(loss.is_finite());
    assert!(loss < r.initial);
    let (cost, path) = decode(&notes, &[None; 7], &clock, q).unwrap();
    assert!(valid(&notes, &[None; 7], &path));
    eprintln!(
        "context quantization: initial={} trained={} quantized={} integer_cost={} path={:?}",
        r.initial, r.objective, loss, cost, path
    );
}

const MODEL_HEADER: &str = "BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150";
const MODEL_FEATURES: &str = "span displacement non_thumb_crossing thumb_pass short_black rapid_repetition three_note speed_excess same_finger_pitch";
const MODEL_CONTEXTS: [&str; 4] = [
    "single_normal",
    "chord_normal",
    "single_short",
    "chord_short",
];

fn encode_model(weights: ContextWeights) -> Result<String, ContextError> {
    if weights.iter().flatten().any(|v| !(0..=1000).contains(v)) {
        return Err(ContextError::InvalidInput);
    }
    let mut out = format!("{MODEL_HEADER}\n{MODEL_FEATURES}\n");
    for (name, row) in MODEL_CONTEXTS.iter().zip(weights) {
        out.push_str(name);
        for v in row {
            out.push_str(&format!(" {v}"));
        }
        out.push('\n');
    }
    Ok(out)
}
fn decode_model(input: &str) -> Result<ContextWeights, ContextError> {
    if input.len() > 4096 {
        return Err(ContextError::InvalidInput);
    }
    let mut lines = input.lines();
    if lines.next() != Some(MODEL_HEADER) || lines.next() != Some(MODEL_FEATURES) {
        return Err(ContextError::InvalidInput);
    }
    let mut weights = [[0; 9]; 4];
    for (name, row) in MODEL_CONTEXTS.iter().zip(&mut weights) {
        let mut fields = lines
            .next()
            .ok_or(ContextError::InvalidInput)?
            .split_ascii_whitespace();
        if fields.next() != Some(*name) {
            return Err(ContextError::InvalidInput);
        }
        for v in row {
            *v = fields
                .next()
                .ok_or(ContextError::InvalidInput)?
                .parse::<i64>()
                .map_err(|_| ContextError::InvalidInput)?;
            if !(0..=1000).contains(v) {
                return Err(ContextError::InvalidInput);
            }
        }
        if fields.next().is_some() {
            return Err(ContextError::InvalidInput);
        }
    }
    if lines.next().is_some() {
        return Err(ContextError::InvalidInput);
    }
    Ok(weights)
}
#[test]
fn contextual_model_format_contract() {
    let w = std::array::from_fn(|c| std::array::from_fn(|j| ((c * 9 + j) * 29 % 1001) as i64));
    let encoded = encode_model(w).unwrap();
    assert_eq!(decode_model(&encoded), Ok(w));
    assert_eq!(
        encode_model(decode_model(&encoded).unwrap()).unwrap(),
        encoded
    );
    assert_eq!(decode_model(&encoded.replace("\n", "\r\n")), Ok(w));
    for bad in [
        encoded.replace("context-v1", "context-v2"),
        encoded.replace("scale=100", "scale=10"),
        encoded.replace("ioi_ms=150", "ioi_ms=151"),
        encoded.replace("span displacement", "displacement span"),
        encoded.replace("single_normal", "chord_normal"),
        encoded.replace(" 29 ", " -1 "),
        encoded.replace(" 29 ", " 1001 "),
        encoded.replace(" 29 ", " NaN "),
        encoded.replace(" 29 ", " "),
        encoded.replace(" 29 ", " 29 29 "),
        format!("{encoded}extra\n"),
        " ".repeat(4097),
    ] {
        assert_eq!(decode_model(&bad), Err(ContextError::InvalidInput));
    }
    assert_eq!(
        encode_model([[1001; 9]; 4]),
        Err(ContextError::InvalidInput)
    );
}

#[test]
fn contextual_fast_dp_parity() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    for tuples in [
        [(60, 0, 1), (62, 1, 2), (64, 2, 3), (65, 6, 7)],
        [(60, 0, 3), (64, 0, 1), (67, 1, 2), (69, 3, 4)],
        [(60, 0, 1), (62, 1, 2), (65, 1, 2), (67, 5, 6)],
    ] {
        let notes = tuples.map(|(p, on, off)| Note { p, on, off });
        for pins in [[None; 4], [Some(0), None, None, None]] {
            for w in [
                [DEFAULT; 4],
                [[0; 9], [1; 9], [3; 9], [7; 9]],
                std::array::from_fn(|c| std::array::from_fn(|j| (c * 11 + j * 3) as i64)),
            ] {
                let expected = decode(&notes, &pins, &clock, w).unwrap();
                let model = |a: &Attack, first| w[context(a, first)];
                let plan = sparse(&notes, &pins, &clock, None, model, &mut None).unwrap();
                assert_eq!(plan.total_cost, expected.0);
                assert_eq!(plan.path, expected.1);
                if notes
                    .windows(2)
                    .all(|v| v[0].on < v[1].on && v[0].off <= v[1].on)
                {
                    let plan = mono(&notes, &pins, &clock, model).unwrap();
                    assert_eq!((plan.total_cost, plan.path), expected);
                }
            }
        }
    }
}
