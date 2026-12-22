//! BEM-2 score-only contextual model.
//!
//! Production MAP inference API plus research-only exact enumeration and training.
//! Finger indices are zero based. Weights are quantized integers in `0..=1000`.
use super::*;

/// Four context rows: single/chord x normal/short, in model file order.
pub type ContextWeights = [Features; 4];

pub const MODEL_MAX_BYTES: usize = 4096;
/// Production input length cap. Research-only training keeps its own 128-note cap.
pub const MAX_NOTES: usize = 4096;
/// Default attempted-transition budget used by `solve`. These are solver defaults,
/// not hard caps; `solve_limited` uses caller limits verbatim.
pub const DEFAULT_TRANSITIONS: usize = 10_000_000;
/// Default unique-state cap per attack layer used by `solve`.
pub const DEFAULT_STATES: usize = 10_000;
/// Default retained trace cap used by `solve`. Mono counts one 25-byte row per note;
/// sparse counts one row per retained state per layer, so the same value does not
/// bound memory equally. The transition budget counts DP attempts only: input and
/// tempo-map validation, replay verification and allocations are outside it.
pub const DEFAULT_TRACE: usize = 1_000_000;
/// Short inter-onset interval threshold in milliseconds (inclusive).
pub const IOI_SHORT_MS: i64 = 150;
/// Model weight scale: file values are `round(weight * WEIGHT_SCALE)`.
pub const WEIGHT_SCALE: i64 = 100;
#[cfg(test)]
const RESEARCH_MAX_NOTES: usize = 128;

// Two binary score-only attributes: chord and short inter-onset interval.
// First attack has no preceding interval.
fn context(attack: &Attack, first: bool) -> usize {
    usize::from(attack.notes.len() > 1) + 2 * usize::from(!first && attack.ms <= IOI_SHORT_MS)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContextError {
    InvalidInput,
    Infeasible {
        tick: i32,
        pitches: Vec<i32>,
    },
    TransitionLimit {
        tick: i32,
    },
    StateLimit {
        tick: i32,
    },
    TraceLimit {
        tick: i32,
    },
    NumericalError,
    /// Only returned when a beam width is set and no state survives an attack.
    BeamExhausted {
        tick: i32,
        pitches: Vec<i32>,
    },
}

impl std::fmt::Display for ContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput => f.write_str("invalid contextual input"),
            Self::Infeasible { tick, pitches } => write!(
                f,
                "no feasible fingering at tick={tick}, model pitches={pitches:?}"
            ),
            Self::TransitionLimit { tick } => {
                write!(f, "transition limit reached at tick={tick}")
            }
            Self::StateLimit { tick } => write!(f, "state limit reached at tick={tick}"),
            Self::TraceLimit { tick } => write!(f, "trace limit reached at tick={tick}"),
            Self::NumericalError => f.write_str("numerical or verification error"),
            Self::BeamExhausted { tick, pitches } => write!(
                f,
                "beam search exhausted at tick={tick}, model pitches={pitches:?}"
            ),
        }
    }
}
impl std::error::Error for ContextError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceLimits {
    pub transitions: usize,
    pub states: usize,
    pub trace: usize,
}

impl Default for InferenceLimits {
    fn default() -> Self {
        Self {
            transitions: DEFAULT_TRANSITIONS,
            states: DEFAULT_STATES,
            trace: DEFAULT_TRACE,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextPlan {
    pub path: Vec<usize>,
    /// Sum of per-feature vectors over all attacks. Do not recompute the contextual
    /// objective from this field: rows use different context weights.
    pub features: Features,
    /// Verified contextual objective. For uniform rows this equals `cost(features, row)`.
    pub total_cost: i64,
}

fn valid_schedule(notes: &[Note], pins: &[Option<usize>], clock: &Clock, max_notes: usize) -> bool {
    notes.len() == pins.len()
        && notes.len() <= max_notes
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

fn valid_weights(weights: ContextWeights) -> bool {
    weights.iter().flatten().all(|w| (0..=1000).contains(w))
}

#[cfg(test)]
fn valid_input(notes: &[Note], pins: &[Option<usize>], clock: &Clock) -> bool {
    valid_schedule(notes, pins, clock, RESEARCH_MAX_NOTES)
}

fn map_failure(failure: SearchFailure, width: Option<usize>) -> ContextError {
    match failure {
        SearchFailure::TransitionLimit { tick, .. } => ContextError::TransitionLimit { tick },
        SearchFailure::StateLimit { tick, .. } => ContextError::StateLimit { tick },
        SearchFailure::TraceLimit { tick, .. } => ContextError::TraceLimit { tick },
        SearchFailure::NoFeasibleState { tick, pitches, .. } => {
            if width.is_some() {
                ContextError::BeamExhausted { tick, pitches }
            } else {
                ContextError::Infeasible { tick, pitches }
            }
        }
        SearchFailure::VerificationFailed => ContextError::NumericalError,
    }
}

/// Exact MAP inference when `width` is `None`; beam approximation when set.
/// Empty input (with empty pins) returns an empty path and zero cost.
/// Inputs are validated before any search. With validated bounds the i64 objective
/// cannot overflow: at most 5 simultaneous notes, 4096 attacks and weights <= 1000.
/// Uses `InferenceLimits::default()`. The transition budget counts DP attempts only;
/// tempo-map validation, replay verification and allocation/RSS are outside it.
pub fn solve(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: ContextWeights,
) -> Result<ContextPlan, ContextError> {
    solve_limited(
        notes,
        pins,
        clock,
        width,
        weights,
        InferenceLimits::default(),
    )
}

pub fn solve_limited(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    width: Option<usize>,
    weights: ContextWeights,
    limits: InferenceLimits,
) -> Result<ContextPlan, ContextError> {
    if !valid_schedule(notes, pins, clock, MAX_NOTES) || !valid_weights(weights) || width == Some(0)
    {
        return Err(ContextError::InvalidInput);
    }
    if notes.is_empty() {
        return Ok(ContextPlan {
            path: Vec::new(),
            features: [0; 9],
            total_cost: 0,
        });
    }
    let model = |attack: &Attack, first: bool| weights[context(attack, first)];
    let limits = Some(SearchLimits {
        transitions: limits.transitions,
        states: limits.states,
        trace: limits.trace,
    });
    let result = if width.is_none() && monophonic(notes) {
        mono_limited(notes, pins, clock, model, limits)
    } else {
        sparse_limited(notes, pins, clock, width, model, limits)
    };
    result
        .map(|plan| ContextPlan {
            path: plan.path,
            features: plan.features,
            total_cost: plan.total_cost,
        })
        .map_err(|failure| map_failure(failure, width))
}

fn model_header() -> String {
    format!("BEM-2-context-v1 BEM-1-semitone-v2 scale={WEIGHT_SCALE} ioi_ms={IOI_SHORT_MS}")
}
const MODEL_FEATURES: &str = "span displacement non_thumb_crossing thumb_pass short_black rapid_repetition three_note speed_excess same_finger_pitch";
const MODEL_CONTEXTS: [&str; 4] = [
    "single_normal",
    "chord_normal",
    "single_short",
    "chord_short",
];

pub fn encode_model(weights: ContextWeights) -> Result<String, ContextError> {
    if !valid_weights(weights) {
        return Err(ContextError::InvalidInput);
    }
    let mut out = format!("{}\n{MODEL_FEATURES}\n", model_header());
    for (name, row) in MODEL_CONTEXTS.iter().zip(weights) {
        out.push_str(name);
        for v in row {
            out.push_str(&format!(" {v}"));
        }
        out.push('\n');
    }
    Ok(out)
}

pub fn decode_model(input: &str) -> Result<ContextWeights, ContextError> {
    if input.len() > MODEL_MAX_BYTES {
        return Err(ContextError::InvalidInput);
    }
    let header = model_header();
    let mut lines = input.lines();
    if lines.next() != Some(header.as_str()) || lines.next() != Some(MODEL_FEATURES) {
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

#[cfg(test)]
mod research {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum ResearchError {
        InvalidInput,
        Infeasible,
        TransitionLimit,
        StateLimit,
        NumericalError,
    }

    // Research reference MAP: keeps complete paths and performs no resource limits.
    pub(super) fn decode(
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        weights: ContextWeights,
    ) -> Option<(i64, Vec<usize>)> {
        if !valid_input(notes, pins, clock) || !valid_weights(weights) {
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

    pub(super) fn partition(
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        weights: [[f64; 9]; 4],
    ) -> Option<(f64, [[f64; 9]; 4])> {
        partition_limited(notes, pins, clock, weights, &mut 1_000_000).ok()
    }

    pub(super) fn partition_limited(
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        weights: [[f64; 9]; 4],
        remaining: &mut usize,
    ) -> Result<(f64, [[f64; 9]; 4]), ResearchError> {
        if !valid_input(notes, pins, clock)
            || weights
                .iter()
                .flatten()
                .any(|w| !w.is_finite() || w.abs() > 1000.)
        {
            return Err(ResearchError::InvalidInput);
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
                        return Err(ResearchError::TransitionLimit);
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
                                return Err(ResearchError::StateLimit);
                            }
                            indices.insert(state, next.len());
                            next.push((state, item));
                        }
                    }
                }
            }
            if next.is_empty() {
                return Err(ResearchError::Infeasible);
            }
            layer = next;
            prev = on;
            start = end;
        }
        let mut values = layer.into_iter().map(|(_, v)| v);
        let mut result = values.next().ok_or(ResearchError::Infeasible)?;
        for v in values {
            merge(&mut result, v);
        }
        Ok(result)
    }

    pub(super) type Sample<'a> = (&'a [Note], &'a [Option<usize>], &'a Clock);
    pub(super) type Parameters = [[f64; 9]; 4];

    pub(super) fn objective(data: &[Sample<'_>], w: Parameters) -> Option<(f64, Parameters)> {
        objective_limited(data, w, &mut 20_000_000).ok()
    }

    pub(super) fn objective_limited(
        data: &[Sample<'_>],
        w: Parameters,
        remaining: &mut usize,
    ) -> Result<(f64, Parameters), ResearchError> {
        if data.is_empty() {
            return Err(ResearchError::InvalidInput);
        }
        let mut loss = 0.;
        let mut grad = [[0.; 9]; 4];
        for &(notes, pins, clock) in data {
            if !valid_input(notes, pins, clock) || !pins.iter().any(Option::is_some) {
                return Err(ResearchError::InvalidInput);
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
            return Err(ResearchError::NumericalError);
        }
        Ok((loss, grad))
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) enum Stop {
        IterationLimit,
        NoImprovement,
        Budget,
    }
    #[derive(Debug)]
    pub(super) struct TrainingResult {
        pub(super) weights: Parameters,
        pub(super) initial: f64,
        pub(super) objective: f64,
        pub(super) updates: usize,
        pub(super) stop: Stop,
        pub(super) projected_residual: f64,
    }
    pub(super) fn train_context(data: &[Sample<'_>]) -> Option<(Parameters, f64, f64)> {
        let r = train_limited(data, 20_000_000).ok()?;
        Some((r.weights, r.initial, r.objective))
    }
    pub(super) fn train_limited(
        data: &[Sample<'_>],
        mut remaining: usize,
    ) -> Result<TrainingResult, ResearchError> {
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
                    Err(ResearchError::TransitionLimit) => {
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
                residual =
                    residual.max((w[c][j] - (w[c][j] - current.1[c][j]).clamp(0., 10.)).abs());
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

    pub(super) const QUANT_SCALE: f64 = WEIGHT_SCALE as f64;
    pub(super) fn quantize(w: Parameters) -> Result<ContextWeights, ResearchError> {
        if w.iter()
            .flatten()
            .any(|v| !v.is_finite() || !(0. ..=10.).contains(v))
        {
            return Err(ResearchError::InvalidInput);
        }
        Ok(w.map(|row| row.map(|v| (v * QUANT_SCALE).round() as i64)))
    }
    pub(super) fn quantized_objective(
        data: &[Sample<'_>],
        w: ContextWeights,
    ) -> Result<f64, ResearchError> {
        if !valid_weights(w) {
            return Err(ResearchError::InvalidInput);
        }
        let dequantized = w.map(|row| row.map(|v| v as f64 / QUANT_SCALE));
        Ok(objective_limited(data, dequantized, &mut 20_000_000)?.0)
    }
}
#[cfg(test)]
use research::*;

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
                assert_eq!(
                    solve(&notes, &pins, &clock, None, weights)
                        .map(|p| (p.total_cost, p.path))
                        .ok(),
                    best
                );
                if weights == [DEFAULT; 4] {
                    let plan = solve(&notes, &pins, &clock, None, weights).unwrap();
                    assert_eq!(
                        Some((cost(plan.features, DEFAULT), plan.path)),
                        best.map(|(c, p)| (c, p))
                    );
                }
            }
        }
    }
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
        Err(ResearchError::TransitionLimit)
    );
    assert_eq!(
        partition_limited(&notes, &[], &clock, w, &mut budget),
        Err(ResearchError::InvalidInput)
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
        Err(ResearchError::InvalidInput)
    );
    assert_eq!(
        partition_limited(&notes, &[None], &Clock::default(), w, &mut budget),
        Err(ResearchError::InvalidInput)
    );
    assert_eq!(budget, 100);
    let data = [(&notes[..], &[Some(0)][..], &clock)];
    assert_eq!(
        objective_limited(&data, w, &mut 5),
        Err(ResearchError::TransitionLimit)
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
        Err(ResearchError::TransitionLimit)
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
        assert_eq!(quantize([[v; 9]; 4]), Err(ResearchError::InvalidInput));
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
    assert_eq!(
        solve(&notes, &[None; 7], &clock, None, q)
            .map(|p| (p.total_cost, p.path))
            .unwrap(),
        (cost, path.clone())
    );
    // Float reference MAP on exactly representable weights matches quantized MAP.
    let small = [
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
            on: 4,
            off: 5,
        },
    ];
    let pins = [None; 4];
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let q = [[0; 9], [1; 9], [3; 9], [7; 9]];
    let float_weights = q.map(|row| row.map(|v| v as f64 / QUANT_SCALE));
    let (integer_cost, integer_path) = decode(&small, &pins, &clock, q).unwrap();
    let mut best: Option<(f64, Vec<usize>)> = None;
    for mut code in 0..625u32 {
        let path: Vec<usize> = (0..4)
            .map(|_| {
                let f = (code % 5) as usize;
                code /= 5;
                f
            })
            .collect();
        if !valid(&small, &pins, &path) {
            continue;
        }
        let mut state = State::default();
        let (mut start, mut prev) = (0, 0);
        let mut total = 0.;
        while start < 4 {
            let on = small[start].on;
            let end = start + small[start..].partition_point(|n| n.on == on);
            let attack = Attack {
                notes: &small[start..end],
                ms: clock.ms(prev, on),
                next: small.get(end).map_or(i32::MAX, |n| n.on),
            };
            let mut fs = [0; 5];
            fs[..end - start].copy_from_slice(&path[start..end]);
            let (next, phi) = attack.advance(state, fs).unwrap();
            state = next;
            let c = context(&attack, start == 0);
            total += phi
                .iter()
                .zip(float_weights[c])
                .map(|(&v, w)| v as f64 * w)
                .sum::<f64>();
            prev = on;
            start = end;
        }
        let item = (total, path);
        if best.as_ref().is_none_or(|b| item < *b) {
            best = Some(item);
        }
    }
    let (float_cost, float_path) = best.unwrap();
    assert_eq!(float_path, integer_path);
    assert!((float_cost * QUANT_SCALE - integer_cost as f64).abs() < 1e-6);
    eprintln!(
        "context quantization: initial={} trained={} quantized={} integer_cost={} path={:?}",
        r.initial, r.objective, loss, cost, path
    );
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
                let plan = sparse(&notes, &pins, &clock, None, model).unwrap();
                assert_eq!(plan.total_cost, expected.0);
                assert_eq!(plan.path, expected.1);
                if monophonic(&notes) {
                    let plan = mono(&notes, &pins, &clock, model).unwrap();
                    assert_eq!((plan.total_cost, plan.path), expected);
                }
            }
        }
    }
}

#[test]
fn contextual_classification_and_tempo_boundaries() {
    let single = [Note {
        p: 60,
        on: 0,
        off: 1,
    }];
    let chord = [
        Note {
            p: 60,
            on: 0,
            off: 1,
        },
        Note {
            p: 64,
            on: 0,
            off: 1,
        },
    ];
    fn attack(notes: &[Note], ms: i64) -> Attack<'_> {
        Attack {
            notes,
            ms,
            next: i32::MAX,
        }
    }
    assert_eq!(context(&attack(&single, 1), true), 0);
    assert_eq!(context(&attack(&chord, 1), true), 1);
    assert_eq!(context(&attack(&single, 149), false), 2);
    assert_eq!(context(&attack(&single, 150), false), 2);
    assert_eq!(context(&attack(&single, 151), false), 0);
    assert_eq!(context(&attack(&chord, 150), false), 3);
    assert_eq!(context(&attack(&chord, 151), false), 1);

    // divisions=4, 100 BPM => exactly 150 ms per tick.
    let clock = Clock {
        divisions: 4,
        override_bpm: Some(100.),
        ..Default::default()
    };
    assert_eq!(clock.ms(0, 1), 150);
    assert_eq!(clock.ms(0, 2), 300);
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
            on: 3,
            off: 4,
        },
    ];
    let path = solve(&notes, &[None; 3], &clock, None, [DEFAULT; 4]).unwrap();
    assert_eq!(path.total_cost, cost(path.features, DEFAULT));
    assert_eq!(
        Some((path.total_cost, path.path.clone())),
        decode(&notes, &[None; 3], &clock, [DEFAULT; 4])
    );

    // Tempo change: 120 BPM (125 ms/tick) -> 200 BPM (75 ms/tick).
    let mut clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    clock.changes.insert(1, 200.);
    assert_eq!(clock.ms(0, 1), 125);
    assert_eq!(clock.ms(1, 2), 75);
    assert_eq!(clock.ms(0, 2), 200);
    let weights =
        std::array::from_fn(|c| std::array::from_fn(|j| ((c * 7 + j * 5) % 13) as i64 * 11));
    let expected = decode(&notes, &[None; 3], &clock, weights).unwrap();
    let plan = solve(&notes, &[None; 3], &clock, None, weights).unwrap();
    assert_eq!((plan.total_cost, plan.path), expected);
}

#[test]
fn contextual_api_validation_and_fixed_fingers() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let w = [DEFAULT; 4];
    let note = Note {
        p: 60,
        on: 0,
        off: 1,
    };
    assert_eq!(
        solve(&[], &[], &clock, None, w),
        Ok(ContextPlan {
            path: vec![],
            features: [0; 9],
            total_cost: 0
        })
    );
    assert_eq!(
        solve(&[], &[None], &clock, None, w),
        Err(ContextError::InvalidInput)
    );
    assert_eq!(
        solve(&[note], &[], &clock, None, w),
        Err(ContextError::InvalidInput)
    );
    assert_eq!(
        solve(&[note], &[Some(5)], &clock, None, w),
        Err(ContextError::InvalidInput)
    );
    assert_eq!(
        solve(&[note], &[None], &clock, Some(0), w),
        Err(ContextError::InvalidInput)
    );
    for bad in [
        Note { p: 20, ..note },
        Note { p: 109, ..note },
        Note {
            on: -1,
            off: 1,
            ..note
        },
        Note {
            p: 60,
            on: 1,
            off: 1,
        },
        Note {
            p: 60,
            on: 1,
            off: 0,
        },
    ] {
        assert_eq!(
            solve(&[bad], &[None], &clock, None, w),
            Err(ContextError::InvalidInput)
        );
    }
    for bad_notes in [
        vec![
            Note {
                p: 64,
                on: 0,
                off: 1,
            },
            Note {
                p: 60,
                on: 0,
                off: 1,
            },
        ],
        vec![
            Note {
                p: 60,
                on: 1,
                off: 2,
            },
            Note {
                p: 60,
                on: 0,
                off: 1,
            },
        ],
        vec![
            Note {
                p: 60,
                on: 0,
                off: 2,
            },
            Note {
                p: 60,
                on: 0,
                off: 1,
            },
        ],
    ] {
        let pins = vec![None; bad_notes.len()];
        assert_eq!(
            solve(&bad_notes, &pins, &clock, None, w),
            Err(ContextError::InvalidInput)
        );
    }
    for bad_clock in [
        Clock::default(),
        Clock {
            divisions: -4,
            ..Default::default()
        },
        Clock {
            divisions: 4,
            override_bpm: Some(0.),
            ..Default::default()
        },
        Clock {
            divisions: 4,
            override_bpm: Some(f64::NAN),
            ..Default::default()
        },
        Clock {
            divisions: 4,
            override_bpm: Some(f64::INFINITY),
            ..Default::default()
        },
    ] {
        assert_eq!(
            solve(&[note], &[None], &bad_clock, None, w),
            Err(ContextError::InvalidInput)
        );
    }
    for (tick, bpm) in [
        (-1, 120.),
        (0, 0.),
        (0, -1.),
        (0, f64::NAN),
        (0, f64::INFINITY),
    ] {
        let mut clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        clock.changes.insert(tick, bpm);
        assert_eq!(
            solve(&[note], &[None], &clock, None, w),
            Err(ContextError::InvalidInput)
        );
    }
    for bad_weights in [
        [[-1; 9], [0; 9], [0; 9], [0; 9]],
        [[1001; 9], [0; 9], [0; 9], [0; 9]],
        [[0; 9], [0; 9], [1001; 9], [0; 9]],
    ] {
        assert_eq!(
            solve(&[note], &[None], &clock, None, bad_weights),
            Err(ContextError::InvalidInput)
        );
        assert_eq!(encode_model(bad_weights), Err(ContextError::InvalidInput));
    }
    let pinned = [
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
    ];
    let plan = solve(
        &pinned,
        &[Some(2), None],
        &Clock {
            divisions: 4,
            ..Default::default()
        },
        None,
        w,
    )
    .unwrap();
    assert_eq!(plan.path[0], 2);
    assert!(valid(&pinned, &[Some(2), None], &plan.path));
    let wide = [
        Note {
            p: 60,
            on: 0,
            off: 4,
        },
        Note {
            p: 76,
            on: 0,
            off: 4,
        },
    ];
    assert_eq!(
        solve(&wide, &[None; 2], &clock, None, w),
        Err(ContextError::Infeasible {
            tick: 0,
            pitches: vec![60, 76]
        })
    );
    assert_eq!(
        solve(&wide, &[None; 2], &clock, Some(1), w),
        Err(ContextError::BeamExhausted {
            tick: 0,
            pitches: vec![60, 76]
        })
    );
    let six = [60, 61, 62, 63, 64, 65].map(|p| Note { p, on: 0, off: 4 });
    assert_eq!(
        solve(&six, &[None; 6], &clock, None, w),
        Err(ContextError::Infeasible {
            tick: 0,
            pitches: vec![60, 61, 62, 63, 64, 65]
        })
    );
    let late = [Note {
        p: 60,
        on: i32::MAX - 1,
        off: i32::MAX,
    }];
    for bpm in [1e-300, 1e-9, 1.0, 1e9, 1e300] {
        let clock = Clock {
            divisions: 4,
            override_bpm: Some(bpm),
            ..Default::default()
        };
        let plan = solve(&late, &[None], &clock, None, w).unwrap();
        assert_eq!(plan.path.len(), 1);
    }
}

#[test]
fn contextual_limits_and_beam_contract() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let w = std::array::from_fn(|c| std::array::from_fn(|j| ((c * 13 + j * 7) % 17) as i64 * 9));
    let mono_notes = [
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
    ];
    let exact = InferenceLimits {
        transitions: 1000,
        states: 1000,
        trace: 1000,
    };
    let expected = solve(&mono_notes, &[None; 2], &clock, None, w).unwrap();
    assert_eq!(
        solve_limited(&mono_notes, &[None; 2], &clock, None, w, exact).unwrap(),
        expected
    );
    for (limits, error) in [
        (
            InferenceLimits {
                transitions: 0,
                ..exact
            },
            ContextError::TransitionLimit { tick: 0 },
        ),
        (
            InferenceLimits { states: 0, ..exact },
            ContextError::StateLimit { tick: 0 },
        ),
        (
            InferenceLimits { trace: 0, ..exact },
            ContextError::TraceLimit { tick: 0 },
        ),
    ] {
        assert_eq!(
            solve_limited(&mono_notes, &[None; 2], &clock, None, w, limits),
            Err(error)
        );
    }
    // 2 monophonic notes: 5 transitions on the first attack and 25 on the second.
    let tight = InferenceLimits {
        transitions: 30,
        states: 25,
        trace: 2,
    };
    assert_eq!(
        solve_limited(&mono_notes, &[None; 2], &clock, None, w, tight).unwrap(),
        expected
    );
    assert_eq!(
        solve_limited(
            &mono_notes,
            &[None; 2],
            &clock,
            None,
            w,
            InferenceLimits {
                transitions: 29,
                ..tight
            }
        ),
        Err(ContextError::TransitionLimit { tick: 1 })
    );
    let sparse_notes = [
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
    ];
    let sparse_expected = solve(&sparse_notes, &[None; 2], &clock, None, w).unwrap();
    assert_eq!(
        solve_limited(&sparse_notes, &[None; 2], &clock, None, w, exact).unwrap(),
        sparse_expected
    );
    for (limits, error) in [
        (
            InferenceLimits {
                transitions: 0,
                ..exact
            },
            ContextError::TransitionLimit { tick: 0 },
        ),
        (
            InferenceLimits { states: 0, ..exact },
            ContextError::StateLimit { tick: 0 },
        ),
        (
            InferenceLimits { trace: 0, ..exact },
            ContextError::TraceLimit { tick: 0 },
        ),
    ] {
        assert_eq!(
            solve_limited(&sparse_notes, &[None; 2], &clock, None, w, limits),
            Err(error)
        );
    }
    // The state cap applies before beam pruning; the trace cap applies to retained rows.
    let tapped = [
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
    ];
    let beam_exact = solve(&tapped, &[None; 3], &clock, Some(1), [DEFAULT; 4]).unwrap();
    assert_eq!(
        solve_limited(
            &tapped,
            &[None; 3],
            &clock,
            Some(1),
            [DEFAULT; 4],
            InferenceLimits {
                transitions: 1000,
                states: 1,
                trace: 1000,
            }
        ),
        Err(ContextError::StateLimit { tick: 0 })
    );
    assert_eq!(
        solve_limited(
            &tapped,
            &[None; 3],
            &clock,
            Some(1),
            [DEFAULT; 4],
            InferenceLimits {
                transitions: 1000,
                states: 1000,
                trace: 3,
            }
        )
        .unwrap(),
        beam_exact
    );
    assert_eq!(
        solve_limited(
            &tapped,
            &[None; 3],
            &clock,
            Some(1),
            [DEFAULT; 4],
            InferenceLimits {
                transitions: 1000,
                states: 1000,
                trace: 2,
            }
        ),
        Err(ContextError::TraceLimit { tick: 2 })
    );
    // Merging into an existing state is allowed at the exact state cap.
    let sparse_exact = solve(&tapped, &[None; 3], &clock, Some(64), [DEFAULT; 4]).unwrap();
    let mut cap = 1;
    loop {
        let limits = InferenceLimits {
            transitions: 1000,
            states: cap,
            trace: 1000,
        };
        match solve_limited(&tapped, &[None; 3], &clock, Some(64), [DEFAULT; 4], limits) {
            Ok(plan) => {
                assert_eq!(plan, sparse_exact);
                break;
            }
            Err(ContextError::StateLimit { .. }) => cap += 1,
            Err(e) => panic!("unexpected error: {e}"),
        }
    }
    assert!(cap > 1);
    assert!(matches!(
        solve_limited(
            &tapped,
            &[None; 3],
            &clock,
            Some(64),
            [DEFAULT; 4],
            InferenceLimits {
                transitions: 1000,
                states: cap - 1,
                trace: 1000,
            }
        ),
        Err(ContextError::StateLimit { .. })
    ));
    // Beam width 1 keeps a zero-cost finger for the held black-key note, but the
    // pinned second note can only follow finger 0. Exact search succeeds.
    let beam_notes = [
        Note {
            p: 61,
            on: 0,
            off: 4,
        },
        Note {
            p: 62,
            on: 1,
            off: 2,
        },
    ];
    let pins = [None, Some(1)];
    let exact_plan = solve(&beam_notes, &pins, &clock, None, [DEFAULT; 4]).unwrap();
    assert_eq!(exact_plan.path, vec![0, 1]);
    assert_eq!(exact_plan.total_cost, cost(exact_plan.features, DEFAULT));
    assert_eq!(
        solve(&beam_notes, &pins, &clock, Some(1), [DEFAULT; 4]),
        Err(ContextError::BeamExhausted {
            tick: 1,
            pitches: vec![62]
        })
    );
}

#[test]
fn contextual_model_roundtrip_and_inference() {
    assert_eq!(
        model_header(),
        "BEM-2-context-v1 BEM-1-semitone-v2 scale=100 ioi_ms=150"
    );
    let weights =
        std::array::from_fn(|c| std::array::from_fn(|j| ((c * 31 + j * 17) % 1001) as i64));
    let encoded = encode_model(weights).unwrap();
    assert_eq!(encoded.lines().next(), Some(model_header().as_str()));
    let decoded = decode_model(&encoded).unwrap();
    assert_eq!(decoded, weights);
    assert_eq!(
        decode_model(&(encoded.replace('\n', "\r\n"))).unwrap(),
        weights
    );
    assert_eq!(
        decode_model(&encode_model([[0; 9]; 4]).unwrap()).unwrap(),
        [[0; 9]; 4]
    );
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
            on: 4,
            off: 5,
        },
        Note {
            p: 69,
            on: 4,
            off: 5,
        },
    ];
    let pins = [None; 5];
    let clock = Clock {
        divisions: 4,
        override_bpm: Some(100.),
        ..Default::default()
    };
    let first = solve(&notes, &pins, &clock, None, decoded).unwrap();
    let second = solve(&notes, &pins, &clock, None, weights).unwrap();
    assert_eq!(first, second);
    assert_eq!(
        (first.total_cost, first.path.clone()),
        decode(&notes, &pins, &clock, weights).unwrap()
    );
    let sparse = solve(&notes, &pins, &clock, Some(1000), weights).unwrap();
    assert_eq!(
        (sparse.total_cost, sparse.path),
        (first.total_cost, first.path)
    );
}

#[test]
fn contextual_long_mono_and_input_cap() {
    let clock = Clock {
        divisions: 4,
        ..Default::default()
    };
    let weights = [DEFAULT; 4];
    let make = |len: usize| -> Vec<Note> {
        (0..len)
            .map(|i| {
                let pattern = [60, 62, 64, 65, 67, 65, 64, 62];
                Note {
                    p: pattern[i % pattern.len()],
                    on: i as i32,
                    off: i as i32 + 1,
                }
            })
            .collect()
    };
    let notes = make(MAX_NOTES);
    assert!(monophonic(&notes));
    let pins = vec![None; notes.len()];
    let plan = solve(&notes, &pins, &clock, None, weights).unwrap();
    assert_eq!(plan.path.len(), notes.len());
    assert!(valid(&notes, &pins, &plan.path));
    assert_eq!(plan.total_cost, cost(plan.features, DEFAULT));
    assert_eq!(solve(&notes, &pins, &clock, None, weights).unwrap(), plan);
    let heavy = solve(&notes, &pins, &clock, None, [[1000; 9]; 4]).unwrap();
    assert_eq!(heavy.total_cost, cost(heavy.features, [1000; 9]));

    let too_long = make(MAX_NOTES + 1);
    let pins = vec![None; too_long.len()];
    assert_eq!(
        solve(&too_long, &pins, &clock, None, weights),
        Err(ContextError::InvalidInput)
    );
}
