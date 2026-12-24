//! BEM-2 contextual CRF training: exact forward expectation-semiring DP
//! (log-sum-exp merging), partial labels, shared budget, resource accounting
//! and deterministic diagnostics.
use super::super::{choices, Attack, AttackRejection, Clock, State, DEFAULT};
use super::{context, valid_schedule, valid_weights, ContextWeights, MAX_NOTES, WEIGHT_SCALE};
use crate::Note;
use std::collections::HashMap;

pub const DEFAULT_TRAINING_BUDGET: usize = 20_000_000;
pub const DEFAULT_TRAINING_ITERATIONS: usize = 30;
const LOCAL_TRANSITION_BUDGET: usize = 1_000_000;
const PARTITION_STATE_CAP: usize = 10_000;
// Maximum retained slot and graph vector capacities per training call.
const CACHE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingError {
    InvalidInput,
    Infeasible,
    TransitionLimit,
    StateLimit,
    NumericalError,
}

impl std::fmt::Display for TrainingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidInput => "invalid training input",
            Self::Infeasible => "no feasible training path",
            Self::TransitionLimit => "training transition limit reached",
            Self::StateLimit => "training state limit reached",
            Self::NumericalError => "training numerical error",
        })
    }
}
impl std::error::Error for TrainingError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    IterationLimit,
    NoImprovement,
    Budget,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::IterationLimit => "iteration_limit",
            Self::NoImprovement => "no_improving_step",
            Self::Budget => "budget",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrainingResources {
    pub transitions: usize,
    pub states: usize,
    pub peak_states: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TrainingOutcome {
    pub weights: ContextWeights,
    pub initial_objective: f64,
    pub final_objective: f64,
    pub quantized_objective: f64,
    pub updates: usize,
    pub stop: StopReason,
    pub projected_residual: f64,
    /// Training budget consumption: initial objective and candidate/update evaluations.
    pub resources: TrainingResources,
    /// Fresh default-budget consumption for the quantized-objective evaluation.
    pub quantized_resources: TrainingResources,
    pub scores: usize,
    pub data_id: String,
}

/// One score and its reference annotations. With one reference, unspecified
/// fingers are free (partial labels). Multiple references must be complete and
/// represent whole-piece alternatives, never a hand-wise Cartesian product.
#[derive(Clone)]
pub struct TrainingScore {
    pub notes: [Vec<Note>; 2],
    pub clock: Clock,
    pub references: Vec<[Vec<Option<usize>>; 2]>,
}

struct PreparedScore {
    notes: [Vec<Note>; 2],
    clock: Clock,
    references: Vec<[Vec<Option<usize>>; 2]>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Budget {
    remaining: usize,
    transitions: usize,
    states: usize,
    peak_states: usize,
}

fn prepare_scores(scores: &[TrainingScore]) -> Result<Vec<PreparedScore>, TrainingError> {
    if scores.is_empty() {
        return Err(TrainingError::InvalidInput);
    }
    let mut prepared = Vec::with_capacity(scores.len());
    for score in scores {
        if score.references.is_empty() || (score.notes[0].is_empty() && score.notes[1].is_empty()) {
            return Err(TrainingError::InvalidInput);
        }
        for reference in &score.references {
            for hand in 0..2 {
                if !valid_schedule(
                    &score.notes[hand],
                    &reference[hand],
                    &score.clock,
                    MAX_NOTES,
                ) {
                    return Err(TrainingError::InvalidInput);
                }
            }
        }
        if score.references.len() > 1
            && score
                .references
                .iter()
                .any(|r| r.iter().any(|pins| pins.iter().any(Option::is_none)))
        {
            return Err(TrainingError::InvalidInput);
        }
        let mut references = score.references.clone();
        references.sort();
        references.dedup();
        if references.len() == 1
            && !references[0]
                .iter()
                .any(|pins| pins.iter().any(Option::is_some))
        {
            return Err(TrainingError::InvalidInput);
        }
        prepared.push(PreparedScore {
            notes: score.notes.clone(),
            clock: score.clock.clone(),
            references,
        });
    }
    Ok(prepared)
}

fn feed(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}
fn feed_u64(hash: &mut u64, value: u64) {
    feed(hash, &value.to_le_bytes());
}
fn feed_u32(hash: &mut u64, value: u32) {
    feed(hash, &value.to_le_bytes());
}

fn data_id_prepared(scores: &[PreparedScore]) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    feed(&mut hash, b"BCNO-APF-context-training-v1");
    feed_u64(&mut hash, scores.len() as u64);
    for score in scores {
        for notes in &score.notes {
            feed_u64(&mut hash, notes.len() as u64);
            for note in notes {
                feed_u32(&mut hash, note.p as u32);
                feed_u32(&mut hash, note.on as u32);
                feed_u32(&mut hash, note.off as u32);
            }
        }
        feed_u32(&mut hash, score.clock.divisions as u32);
        match score.clock.override_bpm {
            None => feed(&mut hash, &[0]),
            Some(value) => {
                feed(&mut hash, &[1]);
                feed_u64(&mut hash, value.to_bits());
            }
        }
        feed_u64(&mut hash, score.clock.changes.len() as u64);
        for (&tick, &bpm) in &score.clock.changes {
            feed_u32(&mut hash, tick as u32);
            feed_u64(&mut hash, bpm.to_bits());
        }
        feed_u64(&mut hash, score.references.len() as u64);
        for reference in &score.references {
            for pins in reference {
                feed_u64(&mut hash, pins.len() as u64);
                for pin in pins {
                    match pin {
                        None => feed(&mut hash, &[0]),
                        Some(finger) => {
                            feed(&mut hash, &[1]);
                            feed(&mut hash, &[*finger as u8]);
                        }
                    }
                }
            }
        }
    }
    format!("fnv1a64:{hash:016x}")
}

fn partition_limited_impl(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: [[f64; 9]; 4],
    budget: &mut Budget,
) -> Result<(f64, [[f64; 9]; 4]), TrainingError> {
    partition_diagnostic(notes, pins, clock, weights, budget, &mut None)
}

#[derive(Debug)]
struct FailureEvent {
    start: usize,
    end: usize,
    onset: i32,
    prior_states: usize,
    candidates: usize,
    occupied: usize,
    geometry: usize,
}

type Value = (f64, [[f64; 9]; 4]);

// Cache only successful, immutable prepared-partition topology. Compact edge
// conversion is checked: no assumptions about future feature ranges.
struct Edge {
    parent: u16,
    target: u16,
    phi: [u16; 9],
}
struct Layer {
    c: u8,
    states: u16,
    edge_end: u32,
    attempts: u32,
}
#[derive(Default)]
struct Graph {
    edges: Vec<Edge>,
    layers: Vec<Layer>,
    attempts: usize,
}
impl Graph {
    fn bytes(&self) -> usize {
        self.edges.capacity() * std::mem::size_of::<Edge>()
            + self.layers.capacity() * std::mem::size_of::<Layer>()
    }

    // Preserve the traversal, first-insertion and floating merge order.
    // Account for rejected trials as well as the stored successful edges.
    fn replay(&self, weights: [[f64; 9]; 4], budget: &mut Budget) -> Value {
        let mut layer = vec![(0., [[0.; 9]; 4])];
        let mut start = 0;
        for l in &self.layers {
            let c = usize::from(l.c);
            let mut next: Vec<Value> = Vec::with_capacity(usize::from(l.states));
            budget.remaining -= l.attempts as usize;
            budget.transitions += l.attempts as usize;
            for e in &self.edges[start..l.edge_end as usize] {
                let (z, mean) = layer[usize::from(e.parent)];
                let mut m = mean;
                for j in 0..9 {
                    m[c][j] += f64::from(e.phi[j]);
                }
                let item = (
                    z - e
                        .phi
                        .iter()
                        .zip(weights[c])
                        .map(|(&v, w)| f64::from(v) * w)
                        .sum::<f64>(),
                    m,
                );
                let i = usize::from(e.target);
                if i == next.len() {
                    next.push(item);
                } else {
                    merge_partition(&mut next[i], item);
                }
            }
            debug_assert_eq!(next.len(), usize::from(l.states));
            budget.states += next.len();
            budget.peak_states = budget.peak_states.max(next.len());
            layer = next;
            start = l.edge_end as usize;
        }
        let mut values = layer.into_iter();
        let mut result = values.next().expect("cached successful partition");
        for v in values {
            merge_partition(&mut result, v);
        }
        result
    }
}

fn merge_partition(a: &mut Value, b: Value) {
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

struct Record {
    graph: Option<Graph>,
    limit: usize,
}

// Geometric growth bounded by the remaining requested capacity and checked
// against actual retained Vec capacity. Reallocation can temporarily allocate
// both old and new buffers; allocator overhead, DP workspace and RSS are not
// included. Drop the whole candidate on allocation/conversion/cap failure.
fn room<T>(v: &mut Vec<T>, remaining: usize) -> bool {
    if v.len() < v.capacity() {
        return true;
    }
    let size = std::mem::size_of::<T>();
    let additional = (remaining / size).min(v.capacity().max(4));
    additional > 0 && v.try_reserve_exact(additional).is_ok()
}

impl Record {
    fn edge(&mut self, parent: usize, target: usize, phi: [i64; 9]) {
        let Some(g) = self.graph.as_mut() else {
            return;
        };
        let (Ok(parent), Ok(target)) = (u16::try_from(parent), u16::try_from(target)) else {
            self.graph = None;
            return;
        };
        let mut compact = [0; 9];
        for (out, v) in compact.iter_mut().zip(phi) {
            let Ok(v) = u16::try_from(v) else {
                self.graph = None;
                return;
            };
            *out = v;
        }
        let available = self.limit.saturating_sub(g.bytes());
        if !room(&mut g.edges, available) || g.bytes() > self.limit {
            self.graph = None;
            return;
        }
        g.edges.push(Edge {
            parent,
            target,
            phi: compact,
        });
    }

    fn layer(&mut self, c: usize, states: usize, attempts: usize) {
        let Some(g) = self.graph.as_mut() else {
            return;
        };
        let (Ok(c), Ok(states), Ok(attempts), Ok(edge_end)) = (
            u8::try_from(c),
            u16::try_from(states),
            u32::try_from(attempts),
            u32::try_from(g.edges.len()),
        ) else {
            self.graph = None;
            return;
        };
        let available = self.limit.saturating_sub(g.bytes());
        if !room(&mut g.layers, available) || g.bytes() > self.limit {
            self.graph = None;
            return;
        }
        g.attempts += attempts as usize;
        g.layers.push(Layer {
            c,
            states,
            edge_end,
            attempts,
        });
    }
}

enum Slot {
    New,
    Disabled,
    Ready(Graph),
}

// Only one immutable prepared input is associated with the cache. Ordinals
// enumerate the same free/reference/hand partitions on every complete
// objective evaluation. Nothing persists across separate training calls.
struct Cache<'a> {
    scores: &'a [PreparedScore],
    slots: Vec<Slot>,
    bytes: usize,
    limit: usize,
}
impl<'a> Cache<'a> {
    fn new(scores: &'a [PreparedScore], limit: usize) -> Option<Self> {
        let count = scores.iter().try_fold(0usize, |n, s| {
            n.checked_add(s.references.len().checked_add(1)?.checked_mul(2)?)
        })?;
        if count.checked_mul(std::mem::size_of::<Slot>())? > limit {
            return None;
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(count).ok()?;
        let bytes = slots.capacity() * std::mem::size_of::<Slot>();
        if bytes > limit {
            return None;
        }
        slots.resize_with(count, || Slot::New);
        Some(Self {
            scores,
            slots,
            bytes,
            limit,
        })
    }

    fn partition(
        &mut self,
        slot: usize,
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        w: [[f64; 9]; 4],
        budget: &mut Budget,
    ) -> Result<Value, TrainingError> {
        match &self.slots[slot] {
            Slot::Ready(g) if budget.remaining >= g.attempts => {
                return Ok(g.replay(w, budget));
            }
            // A partial evaluation must take the old path to preserve the
            // failure, transition and state counters at the exact cutoff.
            Slot::Ready(_) | Slot::Disabled => {
                return partition_limited_impl(notes, pins, clock, w, budget);
            }
            Slot::New => {}
        }
        let mut record = Record {
            graph: Some(Graph::default()),
            limit: self.limit - self.bytes,
        };
        let out = partition_recorded(notes, pins, clock, w, budget, &mut None, Some(&mut record));
        self.slots[slot] = Slot::Disabled;
        if out.is_ok() {
            if let Some(g) = record.graph {
                self.bytes += g.bytes();
                self.slots[slot] = Slot::Ready(g);
            }
        }
        out
    }
}

fn partition_diagnostic(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: [[f64; 9]; 4],
    budget: &mut Budget,
    failure: &mut Option<FailureEvent>,
) -> Result<Value, TrainingError> {
    partition_recorded(notes, pins, clock, weights, budget, failure, None)
}

fn partition_recorded(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    weights: [[f64; 9]; 4],
    budget: &mut Budget,
    failure: &mut Option<FailureEvent>,
    mut record: Option<&mut Record>,
) -> Result<(f64, [[f64; 9]; 4]), TrainingError> {
    *failure = None;
    if !valid_schedule(notes, pins, clock, MAX_NOTES)
        || weights
            .iter()
            .flatten()
            .any(|w| !w.is_finite() || !(0.0..=10.0).contains(w))
    {
        return Err(TrainingError::InvalidInput);
    }
    let mut local = LOCAL_TRANSITION_BUDGET;
    let mut layer = vec![(State::default(), (0., [[0.; 9]; 4]))];
    let (mut start, mut prev) = (0, 0);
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
        let prior_states = layer.len();
        let (mut occupied, mut geometry) = (0, 0);
        let before = budget.transitions;
        for (parent, (old, (z, mean))) in layer.into_iter().enumerate() {
            for &fs in &candidates {
                if budget.remaining == 0 || local == 0 {
                    return Err(TrainingError::TransitionLimit);
                }
                budget.remaining -= 1;
                budget.transitions += 1;
                local -= 1;
                let (state, phi) = match attack.advance_checked(old, fs) {
                    Ok(value) => value,
                    Err(AttackRejection::OccupiedFinger) => {
                        occupied += 1;
                        continue;
                    }
                    Err(AttackRejection::PairGeometry) => {
                        geometry += 1;
                        continue;
                    }
                };
                {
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
                        merge_partition(&mut next[i].1, item);
                        if let Some(r) = record.as_deref_mut() {
                            r.edge(parent, i, phi);
                        }
                    } else {
                        if next.len() >= PARTITION_STATE_CAP {
                            return Err(TrainingError::StateLimit);
                        }
                        if let Some(r) = record.as_deref_mut() {
                            r.edge(parent, next.len(), phi);
                        }
                        indices.insert(state, next.len());
                        next.push((state, item));
                        budget.states += 1;
                        budget.peak_states = budget.peak_states.max(next.len());
                    }
                }
            }
        }
        if next.is_empty() {
            *failure = Some(FailureEvent {
                start,
                end,
                onset: on,
                prior_states,
                candidates: candidates.len(),
                occupied,
                geometry,
            });
            return Err(TrainingError::Infeasible);
        }
        if let Some(r) = record.as_deref_mut() {
            r.layer(c, next.len(), budget.transitions - before);
        }
        layer = next;
        prev = on;
        start = end;
    }
    let mut values = layer.into_iter().map(|(_, v)| v);
    let mut result = values.next().ok_or(TrainingError::Infeasible)?;
    for v in values {
        merge_partition(&mut result, v);
    }
    Ok(result)
}

#[cfg(test)]
fn objective(
    scores: &[PreparedScore],
    w: [[f64; 9]; 4],
    budget: &mut Budget,
) -> Result<Value, TrainingError> {
    objective_cached(scores, w, budget, None)
}
fn objective_cached(
    scores: &[PreparedScore],
    w: [[f64; 9]; 4],
    budget: &mut Budget,
    mut cache: Option<&mut Cache<'_>>,
) -> Result<(f64, [[f64; 9]; 4]), TrainingError> {
    if scores.is_empty()
        || w.iter()
            .flatten()
            .any(|v| !v.is_finite() || !(0.0..=10.0).contains(v))
    {
        return Err(TrainingError::InvalidInput);
    }
    // Fail closed to the uncached implementation for a different prepared
    // slice, even if it happens to have the same partition counts.
    if cache
        .as_ref()
        .is_some_and(|c| !std::ptr::eq(c.scores, scores))
    {
        cache = None;
    }
    let mut slot = 0usize;
    let mut partition =
        |notes: &[Note], pins: &[Option<usize>], clock: &Clock, w, budget: &mut Budget| {
            let index = slot;
            slot += 1;
            if let Some(c) = cache.as_deref_mut() {
                c.partition(index, notes, pins, clock, w, budget)
            } else {
                partition_limited_impl(notes, pins, clock, w, budget)
            }
        };
    let n = scores.len() as f64;
    let mut loss = 0.;
    let mut grad = [[0.; 9]; 4];
    for score in scores {
        let mut free_z = 0.;
        let mut free_mean = [[0.; 9]; 4];
        for hand in 0..2 {
            let pins = vec![None; score.notes[hand].len()];
            let (z, mean) = partition(&score.notes[hand], &pins, &score.clock, w, budget)?;
            free_z += z;
            for c in 0..4 {
                for j in 0..9 {
                    free_mean[c][j] += mean[c][j];
                }
            }
        }
        let (observed_z, observed_mean) = if score.references.len() == 1 {
            let mut z = 0.;
            let mut mean = [[0.; 9]; 4];
            for hand in 0..2 {
                let (hand_z, hand_mean) = partition(
                    &score.notes[hand],
                    &score.references[0][hand],
                    &score.clock,
                    w,
                    budget,
                )?;
                z += hand_z;
                for c in 0..4 {
                    for j in 0..9 {
                        mean[c][j] += hand_mean[c][j];
                    }
                }
            }
            (z, mean)
        } else {
            let mut alternatives = Vec::with_capacity(score.references.len());
            for reference in &score.references {
                let mut z = 0.;
                let mut mean = [[0.; 9]; 4];
                for hand in 0..2 {
                    let (hand_z, hand_mean) = partition(
                        &score.notes[hand],
                        &reference[hand],
                        &score.clock,
                        w,
                        budget,
                    )?;
                    z += hand_z;
                    for c in 0..4 {
                        for j in 0..9 {
                            mean[c][j] += hand_mean[c][j];
                        }
                    }
                }
                alternatives.push((z, mean));
            }
            let peak = alternatives
                .iter()
                .map(|a| a.0)
                .fold(f64::NEG_INFINITY, f64::max);
            let masses: Vec<f64> = alternatives.iter().map(|a| (a.0 - peak).exp()).collect();
            let total: f64 = masses.iter().sum();
            let z = peak + total.ln();
            let mut mean = [[0.; 9]; 4];
            for ((_, m), mass) in alternatives.iter().zip(&masses) {
                let probability = mass / total;
                for c in 0..4 {
                    for j in 0..9 {
                        mean[c][j] += probability * m[c][j];
                    }
                }
            }
            (z, mean)
        };
        loss += (free_z - observed_z) / n;
        for c in 0..4 {
            for j in 0..9 {
                grad[c][j] += (observed_mean[c][j] - free_mean[c][j]) / n;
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
        return Err(TrainingError::NumericalError);
    }
    Ok((loss, grad))
}

pub fn quantize(w: [[f64; 9]; 4]) -> Result<ContextWeights, TrainingError> {
    if w.iter()
        .flatten()
        .any(|v| !v.is_finite() || !(0.0..=10.0).contains(v))
    {
        return Err(TrainingError::InvalidInput);
    }
    let scale = f64::from(WEIGHT_SCALE as i32);
    Ok(w.map(|row| row.map(|v| (v * scale).round() as i64)))
}

/// Check free and annotated partitions separately, without optimization.
pub fn check_score(score: &TrainingScore) -> Result<(), String> {
    check_score_with_budget(score, DEFAULT_TRAINING_BUDGET)
}

fn check_score_with_budget(score: &TrainingScore, limit: usize) -> Result<(), String> {
    let prepared = prepare_scores(std::slice::from_ref(score)).map_err(|e| e.to_string())?;
    let score = &prepared[0];
    let w = [DEFAULT.map(|v| v as f64 / 10.); 4];
    let mut budget = Budget {
        remaining: limit,
        ..Default::default()
    };
    let mut check = |hand: usize, pins: &[Option<usize>], stage: &str| {
        let mut failure = None;
        partition_diagnostic(
            &score.notes[hand],
            pins,
            &score.clock,
            w,
            &mut budget,
            &mut failure,
        )
        .map_err(|e| {
            let prefix = format!("{stage} hand {}: {e}", hand + 1);
            match failure {
                Some(f) => format!(
                    "{prefix}; start={} end={} onset={} prior_states={} candidates={} occupied={} geometry={}",
                    f.start, f.end, f.onset, f.prior_states, f.candidates, f.occupied, f.geometry
                ),
                None => prefix,
            }
        })
    };
    for (hand, notes) in score.notes.iter().enumerate() {
        let free = vec![None; notes.len()];
        check(hand, &free, "free")?;
    }
    for (index, reference) in score.references.iter().enumerate() {
        for (hand, pins) in reference.iter().enumerate() {
            check(hand, pins, &format!("reference {}", index + 1))?;
        }
    }
    Ok(())
}

/// Minimum number of observed labels to release, under unchanged hand constraints.
#[cfg(test)]
pub fn minimum_label_release(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    limit: usize,
) -> Result<usize, TrainingError> {
    minimum_label_release_impl(notes, pins, clock, limit, false).map(|v| v.0)
}

/// Return an optimal feasible witness, with bounded backpointer storage.
pub fn minimum_label_release_witness(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    limit: usize,
) -> Result<(usize, Vec<usize>), TrainingError> {
    minimum_label_release_impl(notes, pins, clock, limit, true)
}

fn minimum_label_release_impl(
    notes: &[Note],
    pins: &[Option<usize>],
    clock: &Clock,
    mut limit: usize,
    witness: bool,
) -> Result<(usize, Vec<usize>), TrainingError> {
    if !valid_schedule(notes, pins, clock, MAX_NOTES) {
        return Err(TrainingError::InvalidInput);
    }
    let mut layer = vec![(State::default(), 0usize)];
    let mut trace: Vec<Vec<(usize, [usize; 5], usize)>> = Vec::new();
    let mut trace_count = 0usize;
    let (mut start, mut prev) = (0, 0);
    while start < notes.len() {
        let on = notes[start].on;
        let end = start + notes[start..].partition_point(|n| n.on == on);
        let attack = Attack {
            notes: &notes[start..end],
            ms: clock.ms(prev, on),
            next: notes.get(end).map_or(i32::MAX, |n| n.on),
        };
        let candidates = choices(&vec![None; end - start]);
        let mut indices = HashMap::new();
        let mut next: Vec<(State, usize)> = Vec::new();
        let mut parents = Vec::new();
        for (parent, (old, cost)) in layer.into_iter().enumerate() {
            for &fs in &candidates {
                if limit == 0 {
                    return Err(TrainingError::TransitionLimit);
                }
                limit -= 1;
                if let Some((state, _)) = attack.advance(old, fs) {
                    let value = cost
                        + pins[start..end]
                            .iter()
                            .zip(fs)
                            .filter(|(p, f)| p.is_some_and(|v| v != *f))
                            .count();
                    if let Some(&i) = indices.get(&state) {
                        let i: usize = i;
                        if value < next[i].1 {
                            next[i].1 = value;
                            if witness {
                                parents[i] = (parent, fs, end - start);
                            }
                        }
                    } else {
                        if next.len() >= PARTITION_STATE_CAP {
                            return Err(TrainingError::StateLimit);
                        }
                        indices.insert(state, next.len());
                        next.push((state, value));
                        if witness {
                            if trace_count >= LOCAL_TRANSITION_BUDGET {
                                return Err(TrainingError::StateLimit);
                            }
                            trace_count += 1;
                            parents.push((parent, fs, end - start));
                        }
                    }
                }
            }
        }
        if next.is_empty() {
            return Err(TrainingError::Infeasible);
        }
        if witness {
            trace.push(parents);
        }
        layer = next;
        start = end;
        prev = on;
    }
    let (mut index, (_, cost)) = layer
        .into_iter()
        .enumerate()
        .min_by_key(|(_, (_, cost))| *cost)
        .unwrap();
    let mut path = vec![0; if witness { notes.len() } else { 0 }];
    let mut end = path.len();
    for parents in trace.iter().rev() {
        let (parent, fs, len) = parents[index];
        path[end - len..end].copy_from_slice(&fs[..len]);
        end -= len;
        index = parent;
    }
    if witness
        && (!super::super::valid(notes, &vec![None; notes.len()], &path)
            || pins
                .iter()
                .zip(&path)
                .filter(|(p, f)| p.is_some_and(|v| v != **f))
                .count()
                != cost)
    {
        return Err(TrainingError::NumericalError);
    }
    Ok((cost, path))
}

#[cfg(test)]
pub fn train(scores: &[TrainingScore]) -> Result<TrainingOutcome, TrainingError> {
    train_with_budget(scores, DEFAULT_TRAINING_BUDGET)
}

#[cfg(test)]
pub fn train_with_budget(
    scores: &[TrainingScore],
    transition_budget: usize,
) -> Result<TrainingOutcome, TrainingError> {
    train_with_limits(scores, transition_budget, DEFAULT_TRAINING_ITERATIONS)
}

pub fn train_with_limits(
    scores: &[TrainingScore],
    transition_budget: usize,
    iteration_limit: usize,
) -> Result<TrainingOutcome, TrainingError> {
    train_with_cache_limit(scores, transition_budget, iteration_limit, CACHE_BYTES)
}
fn train_with_cache_limit(
    scores: &[TrainingScore],
    transition_budget: usize,
    iteration_limit: usize,
    cache_bytes: usize,
) -> Result<TrainingOutcome, TrainingError> {
    if iteration_limit == 0 {
        return Err(TrainingError::InvalidInput);
    }
    let prepared = prepare_scores(scores)?;
    let data_id = data_id_prepared(&prepared);
    let mut cache = Cache::new(&prepared, cache_bytes);
    let mut budget = Budget {
        remaining: transition_budget,
        ..Default::default()
    };
    let mut w = [DEFAULT.map(|v| v as f64 / 10.); 4];
    let mut current = objective_cached(&prepared, w, &mut budget, cache.as_mut())?;
    let initial = current.0;
    let mut updates = 0;
    let mut stop = StopReason::IterationLimit;
    'outer: for _ in 0..iteration_limit {
        let mut step = 1.;
        let mut improved = false;
        for _ in 0..24 {
            let candidate = std::array::from_fn(|c| {
                std::array::from_fn(|j| (w[c][j] - step * current.1[c][j]).clamp(0., 10.))
            });
            let next = match objective_cached(&prepared, candidate, &mut budget, cache.as_mut()) {
                Ok(v) => v,
                Err(TrainingError::TransitionLimit) => {
                    stop = StopReason::Budget;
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
            stop = StopReason::NoImprovement;
            break;
        }
    }
    let mut residual = 0f64;
    for c in 0..4 {
        for j in 0..9 {
            residual = residual.max((w[c][j] - (w[c][j] - current.1[c][j]).clamp(0., 10.)).abs());
        }
    }
    let weights = quantize(w)?;
    if !valid_weights(weights) {
        return Err(TrainingError::InvalidInput);
    }
    let dequantized = weights.map(|row| row.map(|v| v as f64 / WEIGHT_SCALE as f64));
    let mut quantized_budget = Budget {
        remaining: DEFAULT_TRAINING_BUDGET,
        ..Default::default()
    };
    let quantized_objective = objective_cached(
        &prepared,
        dequantized,
        &mut quantized_budget,
        cache.as_mut(),
    )?
    .0;
    let resources = |b: Budget| TrainingResources {
        transitions: b.transitions,
        states: b.states,
        peak_states: b.peak_states,
    };
    Ok(TrainingOutcome {
        weights,
        initial_objective: initial,
        final_objective: current.0,
        quantized_objective,
        updates,
        stop,
        projected_residual: residual,
        resources: resources(budget),
        quantized_resources: resources(quantized_budget),
        scores: prepared.len(),
        data_id,
    })
}

#[cfg(test)]
pub(super) mod test_support {
    use super::*;

    pub(crate) type ResearchError = TrainingError;
    pub(crate) const QUANT_SCALE: f64 = WEIGHT_SCALE as f64;
    pub(crate) type Sample<'a> = (&'a [Note], &'a [Option<usize>], &'a Clock);

    pub(crate) fn partition_limited(
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        weights: [[f64; 9]; 4],
        remaining: &mut usize,
    ) -> Result<(f64, [[f64; 9]; 4]), TrainingError> {
        let mut budget = Budget {
            remaining: *remaining,
            ..Default::default()
        };
        let result = partition_limited_impl(notes, pins, clock, weights, &mut budget);
        *remaining = budget.remaining;
        result
    }

    pub(crate) fn partition(
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        weights: [[f64; 9]; 4],
    ) -> Option<(f64, [[f64; 9]; 4])> {
        partition_limited(notes, pins, clock, weights, &mut 1_000_000).ok()
    }

    fn sample_scores(data: &[Sample<'_>]) -> Vec<TrainingScore> {
        data.iter()
            .map(|(notes, pins, clock)| TrainingScore {
                notes: [notes.to_vec(), vec![]],
                clock: (*clock).clone(),
                references: vec![[pins.to_vec(), vec![]]],
            })
            .collect()
    }

    pub(crate) fn objective_limited(
        data: &[Sample<'_>],
        w: [[f64; 9]; 4],
        remaining: &mut usize,
    ) -> Result<(f64, [[f64; 9]; 4]), TrainingError> {
        let scores = sample_scores(data);
        let prepared = prepare_scores(&scores)?;
        let mut budget = Budget {
            remaining: *remaining,
            ..Default::default()
        };
        let result = super::objective(&prepared, w, &mut budget);
        *remaining = budget.remaining;
        result
    }

    pub(crate) fn objective(data: &[Sample<'_>], w: [[f64; 9]; 4]) -> Option<(f64, [[f64; 9]; 4])> {
        objective_limited(data, w, &mut 20_000_000).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data_id(scores: &[TrainingScore]) -> Result<String, TrainingError> {
        Ok(data_id_prepared(&prepare_scores(scores)?))
    }

    fn score(
        notes: [Vec<Note>; 2],
        clock: &Clock,
        references: Vec<[Vec<Option<usize>>; 2]>,
    ) -> TrainingScore {
        TrainingScore {
            notes,
            clock: clock.clone(),
            references,
        }
    }

    #[test]
    fn minimum_release_witness_chord_and_partial_pins() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let notes = [
            Note {
                p: 60,
                on: 0,
                off: 4,
            },
            Note {
                p: 64,
                on: 0,
                off: 4,
            },
        ];
        let pins = [Some(0), Some(0)];
        let (count, path) = minimum_label_release_witness(&notes, &pins, &clock, 100).unwrap();
        assert_eq!(count, 1);
        assert_eq!(path[0], 0);
        assert_eq!(
            minimum_label_release_witness(&notes, &pins, &clock, 100),
            Ok((count, path))
        );
        assert_eq!(
            minimum_label_release_witness(&notes, &[Some(0), None], &clock, 100)
                .unwrap()
                .0,
            0
        );
        assert_eq!(
            minimum_label_release_witness(&[], &[], &clock, 0),
            Ok((0, vec![]))
        );
        assert_eq!(
            minimum_label_release_witness(&notes, &pins, &clock, 9),
            Err(TrainingError::TransitionLimit)
        );
        assert_eq!(
            minimum_label_release_witness(&notes, &pins, &clock, 10)
                .unwrap()
                .0,
            1
        );
    }

    #[test]
    fn multi_event_release_witness_oracle() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let notes = [
            Note {
                p: 60,
                on: 0,
                off: 4,
            },
            Note {
                p: 64,
                on: 1,
                off: 3,
            },
            Note {
                p: 67,
                on: 2,
                off: 5,
            },
        ];
        for a in 0..5 {
            for b in 0..5 {
                for c in 0..5 {
                    let pins = [Some(a), Some(b), Some(c)];
                    let (cost, path) =
                        minimum_label_release_witness(&notes, &pins, &clock, 10000).unwrap();
                    assert_eq!(
                        minimum_label_release(&notes, &pins, &clock, 10000),
                        Ok(cost)
                    );
                    assert!(super::super::super::valid(&notes, &[None; 3], &path));
                }
            }
        }
    }

    #[test]
    fn minimum_release_matches_exhaustive_paths() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let notes = [
            Note {
                p: 60,
                on: 0,
                off: 4,
            },
            Note {
                p: 64,
                on: 1,
                off: 3,
            },
            Note {
                p: 67,
                on: 2,
                off: 5,
            },
        ];
        for a in 0..5 {
            for b in 0..5 {
                for c in 0..5 {
                    let pins = [Some(a), Some(b), Some(c)];
                    let mut expected = usize::MAX;
                    for i in 0..5 {
                        for j in 0..5 {
                            for k in 0..5 {
                                let path = [i, j, k];
                                if super::super::super::valid(&notes, &[None; 3], &path) {
                                    expected = expected.min(
                                        pins.iter()
                                            .zip(path)
                                            .filter(|(p, f)| p.is_some_and(|v| v != *f))
                                            .count(),
                                    );
                                }
                            }
                        }
                    }
                    assert_eq!(
                        minimum_label_release(&notes, &pins, &clock, 10000),
                        Ok(expected)
                    );
                }
            }
        }
        assert_eq!(
            minimum_label_release(&notes, &[None; 3], &clock, 10000),
            Ok(0)
        );
        assert_eq!(
            minimum_label_release(&notes, &[None; 3], &clock, 0),
            Err(TrainingError::TransitionLimit)
        );
        assert_eq!(
            minimum_label_release(&notes, &[None; 2], &clock, 10000),
            Err(TrainingError::InvalidInput)
        );
    }

    #[test]
    fn held_finger_failure_and_conservation() {
        let notes = [
            Note {
                p: 60,
                on: 0,
                off: 4,
            },
            Note {
                p: 64,
                on: 1,
                off: 3,
            },
        ];
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let w = [DEFAULT.map(|v| v as f64 / 10.); 4];
        let mut budget = Budget {
            remaining: 1000,
            ..Default::default()
        };
        let mut failure = None;
        let result = partition_diagnostic(
            &notes,
            &[None, Some(0)],
            &clock,
            w,
            &mut budget,
            &mut failure,
        );
        assert_eq!(result.unwrap_err(), TrainingError::Infeasible);
        let f = failure.unwrap();
        assert_eq!((f.start, f.end, f.onset), (1, 2, 1));
        assert_eq!((f.prior_states, f.candidates), (5, 1));
        assert_eq!((f.occupied, f.geometry), (1, 4));
        assert_eq!(f.occupied + f.geometry, f.prior_states * f.candidates);
    }

    #[test]
    fn feasibility_stage_and_budget() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        for hand in 0..2 {
            for (pitch, stage) in [(64, "reference 1"), (84, "free")] {
                let mut notes = [vec![], vec![]];
                let mut pins = [vec![], vec![]];
                notes[hand] = vec![
                    Note {
                        p: 60,
                        on: 0,
                        off: 1,
                    },
                    Note {
                        p: pitch,
                        on: 0,
                        off: 1,
                    },
                ];
                pins[hand] = vec![Some(0), Some(0)];
                let data = score(notes, &clock, vec![pins]);
                assert_eq!(
                    check_score(&data).unwrap_err(),
                    format!("{stage} hand {}: no feasible training path; start=0 end=2 onset=0 prior_states=1 candidates={} occupied=0 geometry={}", hand + 1, if stage == "free" {10} else {0}, if stage == "free" {10} else {0})
                );
                assert_eq!(
                    check_score_with_budget(&data, 0).unwrap_err(),
                    format!("free hand {}: training transition limit reached", hand + 1)
                );
            }
        }
    }

    #[test]
    fn whole_score_references_gradient_and_determinism() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let right = vec![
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
        let left = vec![Note {
            p: 52,
            on: 0,
            off: 2,
        }];
        let refs = vec![
            [vec![Some(0), Some(1)], vec![Some(4)]],
            [vec![Some(1), Some(2)], vec![Some(3)]],
            [vec![Some(1), Some(2)], vec![Some(3)]],
        ];
        let data = vec![score([right.clone(), left.clone()], &clock, refs)];
        let prepared = prepare_scores(&data).unwrap();
        assert_eq!(prepared[0].references.len(), 2);
        let w = [[0.3; 9]; 4];
        let mut budget = Budget {
            remaining: DEFAULT_TRAINING_BUDGET,
            ..Default::default()
        };
        let (_, grad) = objective(&prepared, w, &mut budget).unwrap();
        for c in 0..4 {
            for j in 0..9 {
                let mut a = w;
                let mut b = w;
                a[c][j] += 1e-5;
                b[c][j] -= 1e-5;
                let plus = objective(
                    &prepared,
                    a,
                    &mut Budget {
                        remaining: DEFAULT_TRAINING_BUDGET,
                        ..Default::default()
                    },
                )
                .unwrap()
                .0;
                let minus = objective(
                    &prepared,
                    b,
                    &mut Budget {
                        remaining: DEFAULT_TRAINING_BUDGET,
                        ..Default::default()
                    },
                )
                .unwrap()
                .0;
                assert!(((plus - minus) / 2e-5 - grad[c][j]).abs() < 1e-6);
            }
        }
        let first = train(&data).unwrap();
        let second = train(&data).unwrap();
        assert_eq!(first, second);
        assert!(first.final_objective < first.initial_objective);
        assert!(first.projected_residual.is_finite());
        assert!(first.quantized_objective.is_finite());
        assert!(first.resources.transitions > 0);
        assert!(first.resources.states > 0);
        assert!(first.resources.peak_states > 0);
        assert!(first
            .weights
            .iter()
            .flatten()
            .all(|v| (0..=1000).contains(v)));
        assert_eq!(first.data_id, data_id(&data).unwrap());
        let reversed = vec![score(
            [right, left],
            &clock,
            vec![
                [vec![Some(1), Some(2)], vec![Some(3)]],
                [vec![Some(0), Some(1)], vec![Some(4)]],
            ],
        )];
        assert_eq!(data_id(&data).unwrap(), data_id(&reversed).unwrap());
    }

    #[test]
    fn training_validation_and_partial_labels() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let notes = vec![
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
        let partial = score(
            [notes.clone(), vec![]],
            &clock,
            vec![[vec![Some(0), None], vec![]]],
        );
        assert!(data_id(std::slice::from_ref(&partial)).is_ok());
        assert!(train_with_budget(std::slice::from_ref(&partial), 0).is_err());
        let free = score(
            [notes.clone(), vec![]],
            &clock,
            vec![[vec![None, None], vec![]]],
        );
        assert_eq!(data_id(&[free]), Err(TrainingError::InvalidInput));
        let mut incomplete = partial.clone();
        incomplete.references.push([vec![Some(1), Some(2)], vec![]]);
        assert_eq!(data_id(&[incomplete]), Err(TrainingError::InvalidInput));
        let mut duplicate_partial = partial.clone();
        duplicate_partial
            .references
            .push(partial.references[0].clone());
        assert_eq!(
            data_id(&[duplicate_partial]),
            Err(TrainingError::InvalidInput)
        );
        let mut wrong_length = partial.clone();
        wrong_length.references[0][0].pop();
        assert_eq!(data_id(&[wrong_length]), Err(TrainingError::InvalidInput));
        assert_eq!(data_id(&[]), Err(TrainingError::InvalidInput));
        let mut bad_clock = partial.clone();
        bad_clock.clock.divisions = 0;
        assert_eq!(data_id(&[bad_clock]), Err(TrainingError::InvalidInput));

        let long: Vec<_> = (0..129)
            .map(|i| Note {
                p: 60,
                on: i,
                off: i + 1,
            })
            .collect();
        let long_score = score(
            [long.clone(), vec![]],
            &clock,
            vec![[vec![Some(0); long.len()], vec![]]],
        );
        assert_eq!(
            train_with_budget(&[long_score], 0),
            Err(TrainingError::TransitionLimit)
        );
    }

    // Independent test oracle: it deliberately does not call Attack::advance,
    // context(), span(), turn() or valid(). These formulas duplicate the
    // documented BEM feature semantics so errors in the production feature
    // paths cannot be hidden by sharing their implementation.
    const ORACLE_SPANS: [[i32; 6]; 10] = [
        [1, 1, 1, 5, 8, 10],
        [1, 1, 3, 7, 10, 12],
        [1, 1, 5, 9, 12, 14],
        [1, 1, 7, 10, 13, 15],
        [1, 1, 1, 2, 3, 5],
        [1, 1, 3, 4, 5, 7],
        [2, 2, 5, 6, 8, 10],
        [1, 1, 1, 2, 2, 4],
        [1, 1, 3, 4, 5, 7],
        [1, 1, 1, 2, 3, 5],
    ];
    const ORACLE_FINGER_OFFSETS: [i32; 5] = [0, 2, 4, 6, 8];
    const ORACLE_KEY_OFFSETS: [i32; 12] = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12];

    fn oracle_x(pitch: i32) -> i32 {
        14 * pitch.div_euclid(12) + ORACLE_KEY_OFFSETS[pitch.rem_euclid(12) as usize]
    }

    fn oracle_span(low: usize, high: usize, distance: i32) -> Option<i64> {
        let [min, comfortable_min, relaxed_min, relaxed_max, comfortable_max, max] =
            ORACLE_SPANS[[0, 4, 7, 9][low] + high - low - 1];
        if !(min..=max).contains(&distance) {
            return None;
        }
        let strain = (distance - distance.clamp(relaxed_min, relaxed_max)).pow(2)
            + 3 * (distance - distance.clamp(comfortable_min, comfortable_max)).pow(2);
        Some(strain.into())
    }

    #[derive(Clone, Copy, Default)]
    struct OracleState {
        held: [Option<Note>; 5],
        wrist: Option<i32>,
        last: Option<(i32, usize)>,
        prior: Option<(i32, usize)>,
    }

    fn oracle_turn(
        before: i32,
        previous: i32,
        pitch: i32,
        before_finger: usize,
        previous_finger: usize,
        finger: usize,
    ) -> i64 {
        i64::from(
            (before_finger == 0
                && finger == 0
                && previous_finger != 0
                && (previous - before) * (pitch - previous) > 0)
                || matches!(
                    (before_finger, previous_finger, finger),
                    (2, 4, 3) | (3, 4, 2)
                ),
        )
    }

    fn oracle_advance(
        notes: &[Note],
        fingers: &[usize; 5],
        ms: i64,
        next_onset: i32,
        old: OracleState,
    ) -> Option<(OracleState, [i64; 9])> {
        let mut state = old;
        let mut features = [0i64; 9];
        for (&note, &finger) in notes.iter().zip(fingers) {
            if state.held[finger].is_some() {
                return None;
            }
            for (held_finger, held) in state.held.iter().enumerate() {
                if let Some(held_note) = held {
                    let distance = note.p - held_note.p;
                    features[0] += if held_finger < finger {
                        oracle_span(held_finger, finger, distance)?
                    } else {
                        oracle_span(finger, held_finger, -distance)?
                    };
                }
            }
            if matches!(finger, 0 | 4) && matches!(note.p.rem_euclid(12), 1 | 3 | 6 | 8 | 10) {
                features[4] += 1;
            }
            state.held[finger] = Some(note);
        }
        let mut sum = 0;
        let mut count = 0;
        for (finger, held) in state.held.iter().enumerate() {
            if let Some(note) = held {
                sum += oracle_x(note.p) - ORACLE_FINGER_OFFSETS[finger];
                count += 1;
            }
        }
        let wrist = (sum + count / 2) / count;
        for (finger, held) in state.held.iter().enumerate() {
            if let Some(note) = held {
                features[0] +=
                    i64::from((oracle_x(note.p) - ORACLE_FINGER_OFFSETS[finger] - wrist).abs());
            }
        }
        state.wrist = Some(wrist);
        if let Some(old_wrist) = old.wrist {
            let shift = i64::from((wrist - old_wrist).abs());
            features[1] = shift;
            features[7] = (shift * 20 - ms).max(0) / 20;
        }
        state.last = None;
        state.prior = None;
        if let [note] = notes {
            let finger = fingers[0];
            state.last = Some((note.p, finger));
            if let Some((previous_pitch, previous_finger)) = old.last {
                state.prior = old.last;
                if note.p == previous_pitch {
                    if ms < 150 && previous_finger == finger {
                        features[5] = 1;
                    }
                } else if previous_finger == finger {
                    features[8] = 1;
                } else if (note.p > previous_pitch) != (finger > previous_finger) {
                    if finger.min(previous_finger) == 0 {
                        features[3] = 1 + i64::from(finger.max(previous_finger) == 4) * 3;
                    } else {
                        features[2] = 1;
                    }
                }
                if let Some((before, before_finger)) = old.prior {
                    features[6] = oracle_turn(
                        before,
                        previous_pitch,
                        note.p,
                        before_finger,
                        previous_finger,
                        finger,
                    );
                }
            }
        }
        for held in &mut state.held {
            if held.is_some_and(|note| note.off <= next_onset) {
                *held = None;
            }
        }
        Some((state, features))
    }

    fn oracle_context(chord: bool, first: bool, ms: i64) -> usize {
        usize::from(chord) + 2 * usize::from(!first && ms <= 150)
    }

    fn oracle_path(
        notes: &[Note],
        pins: &[Option<usize>],
        path: &[usize],
        clock: &Clock,
        w: [[f64; 9]; 4],
    ) -> Option<(f64, [[f64; 9]; 4])> {
        if notes.len() != path.len() || notes.len() != pins.len() {
            return None;
        }
        let mut state = OracleState::default();
        let mut energy = 0.;
        let mut features = [[0.; 9]; 4];
        let mut start = 0;
        let mut previous_onset = 0;
        while start < notes.len() {
            let on = notes[start].on;
            let end = start + notes[start..].partition_point(|n| n.on == on);
            let mut fingers = [0usize; 5];
            for i in start..end {
                if pins[i].is_some_and(|pin| pin != path[i]) || path[i] >= 5 {
                    return None;
                }
                fingers[i - start] = path[i];
            }
            let ms = clock.ms(previous_onset, on);
            let context = oracle_context(end - start > 1, start == 0, ms);
            let next_onset = notes.get(end).map_or(i32::MAX, |note| note.on);
            let (next_state, phi) =
                oracle_advance(&notes[start..end], &fingers, ms, next_onset, state)?;
            state = next_state;
            for j in 0..9 {
                features[context][j] += phi[j] as f64;
                energy += phi[j] as f64 * w[context][j];
            }
            previous_onset = on;
            start = end;
        }
        Some((energy, features))
    }

    fn oracle_partition(
        notes: &[Note],
        pins: &[Option<usize>],
        clock: &Clock,
        w: [[f64; 9]; 4],
    ) -> (f64, [[f64; 9]; 4]) {
        let mut paths = Vec::new();
        let total = 5usize.pow(notes.len() as u32);
        for mut code in 0..total {
            let mut path = vec![0usize; notes.len()];
            for slot in &mut path {
                *slot = code % 5;
                code /= 5;
            }
            if let Some(result) = oracle_path(notes, pins, &path, clock, w) {
                paths.push(result);
            }
        }
        assert!(!paths.is_empty());
        let peak = paths.iter().map(|p| -p.0).fold(f64::NEG_INFINITY, f64::max);
        let total_mass: f64 = paths.iter().map(|p| (-p.0 - peak).exp()).sum();
        let z = peak + total_mass.ln();
        let mut mean = [[0.; 9]; 4];
        for (energy, phi) in &paths {
            let probability = (-energy - z).exp();
            for c in 0..4 {
                for j in 0..9 {
                    mean[c][j] += probability * phi[c][j];
                }
            }
        }
        (z, mean)
    }

    #[test]
    fn joint_reference_objective_matches_independent_oracle() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let right = vec![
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
                on: 0,
                off: 2,
            },
            Note {
                p: 69,
                on: 1,
                off: 2,
            },
            Note {
                p: 72,
                on: 1,
                off: 2,
            },
        ];
        let left = vec![
            Note {
                p: 48,
                on: 0,
                off: 2,
            },
            Note {
                p: 52,
                on: 0,
                off: 2,
            },
        ];
        let references = vec![
            [
                vec![Some(0), Some(1), Some(2), Some(3), Some(4)],
                vec![Some(0), Some(2)],
            ],
            [
                vec![Some(0), Some(1), Some(2), Some(3), Some(4)],
                vec![Some(1), Some(2)],
            ],
        ];
        let data = vec![score(
            [right.clone(), left.clone()],
            &clock,
            references.clone(),
        )];
        let prepared = prepare_scores(&data).unwrap();
        let w = std::array::from_fn(|c| {
            std::array::from_fn(|j| {
                0.11 * (c as f64 + 1.) + 0.07 * (j as f64 + 1.) + 0.03 * ((c * 9 + j) % 5) as f64
            })
        });
        let (zr, mr) = oracle_partition(&right, &[None; 5], &clock, w);
        let (zl, ml) = oracle_partition(&left, &[None; 2], &clock, w);
        let free_z = zr + zl;
        let mut free_mean = [[0.; 9]; 4];
        for c in 0..4 {
            for j in 0..9 {
                free_mean[c][j] = mr[c][j] + ml[c][j];
            }
        }
        let mut alternatives = Vec::new();
        for reference in &references {
            let mut energy = 0.;
            let mut phi = [[0.; 9]; 4];
            for (hand, notes) in [&right, &left].into_iter().enumerate() {
                let path: Vec<usize> = reference[hand].iter().map(|p| p.unwrap()).collect();
                let (hand_energy, hand_phi) =
                    oracle_path(notes, &reference[hand], &path, &clock, w)
                        .expect("reference path must be valid in the independent oracle");
                energy += hand_energy;
                for c in 0..4 {
                    for j in 0..9 {
                        phi[c][j] += hand_phi[c][j];
                    }
                }
            }
            alternatives.push((energy, phi));
        }
        let peak = alternatives
            .iter()
            .map(|a| -a.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let total_mass: f64 = alternatives.iter().map(|a| (-a.0 - peak).exp()).sum();
        let observed_z = peak + total_mass.ln();
        let mut observed_mean = [[0.; 9]; 4];
        for (energy, phi) in &alternatives {
            let probability = (-energy - observed_z).exp();
            for c in 0..4 {
                for j in 0..9 {
                    observed_mean[c][j] += probability * phi[c][j];
                }
            }
        }
        let mut expected_loss = free_z - observed_z;
        let mut expected_grad = [[0.; 9]; 4];
        for c in 0..4 {
            for j in 0..9 {
                expected_loss += 0.005 * w[c][j] * w[c][j];
                expected_grad[c][j] = observed_mean[c][j] - free_mean[c][j] + 0.01 * w[c][j];
            }
        }
        let mut budget = Budget {
            remaining: DEFAULT_TRAINING_BUDGET,
            ..Default::default()
        };
        let (loss, grad) = objective(&prepared, w, &mut budget).unwrap();
        assert!(
            (loss - expected_loss).abs() < 1e-9,
            "{loss} != {expected_loss}"
        );
        for c in 0..4 {
            for j in 0..9 {
                assert!(
                    (grad[c][j] - expected_grad[c][j]).abs() < 1e-9,
                    "{} {}",
                    grad[c][j],
                    expected_grad[c][j]
                );
            }
        }
    }

    #[test]
    fn training_budget_and_stop_diagnostics() {
        let clock = Clock {
            divisions: 4,
            ..Default::default()
        };
        let notes = vec![Note {
            p: 60,
            on: 0,
            off: 1,
        }];
        let data = [score(
            [notes, vec![]],
            &clock,
            vec![[vec![Some(0)], vec![]]],
        )];
        assert!(matches!(
            train_with_budget(&data, 5),
            Err(TrainingError::TransitionLimit)
        ));
        let r = train_with_budget(&data, 6).unwrap();
        assert_eq!(r.stop, StopReason::Budget);
        assert_eq!(r.stop.as_str(), "budget");
        assert_eq!(r.updates, 0);
        assert_eq!(r.initial_objective.to_bits(), r.final_objective.to_bits());
        assert_eq!(r.weights, [DEFAULT.map(|v| v * 10); 4]);
        assert_eq!(r.resources.transitions, 6);
        assert_eq!(r.resources.states, 6);
        assert_eq!(r.resources.peak_states, 5);
        assert_eq!(r.quantized_resources.transitions, 6);
        assert_eq!(r.quantized_resources.states, 6);
        assert_eq!(r.quantized_resources.peak_states, 5);
        assert_eq!(r.scores, 1);
        assert!(r.data_id.starts_with("fnv1a64:"));
        let a = train_with_budget(&data, 20_000_000).unwrap();
        let b = train_with_budget(&data, 20_000_000).unwrap();
        assert_eq!(a.stop, b.stop);
        assert_eq!(a.updates, b.updates);
        assert_eq!(a.final_objective.to_bits(), b.final_objective.to_bits());
        assert_eq!(
            a.projected_residual.to_bits(),
            b.projected_residual.to_bits()
        );
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.resources, b.resources);
        assert_eq!(a.quantized_resources, b.quantized_resources);
        assert_eq!(a.data_id, b.data_id);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    fn equal_value(a: &Value, b: &Value) -> bool {
        a.0.to_bits() == b.0.to_bits()
            && a.1
                .iter()
                .flatten()
                .zip(b.1.iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn budget(limit: usize) -> Budget {
        Budget {
            remaining: limit,
            ..Default::default()
        }
    }

    fn counts(b: Budget) -> (usize, usize, usize, usize) {
        (b.remaining, b.transitions, b.states, b.peak_states)
    }

    fn fixture(n: usize, form: usize, complete: bool) -> TrainingScore {
        let clock = Clock {
            divisions: 480,
            ..Default::default()
        };
        // Abstract constraints: isolated, held, or two concurrent intervals.
        let notes = (0..n)
            .map(|i| {
                let (on, off, p) = match form {
                    0 => (i * 3, i * 3 + 1, 60 + (i % 5) as i32),
                    1 => (i * 2, i * 2 + 3, 60 + (i % 3) as i32),
                    _ => (i / 2 * 4, i / 2 * 4 + 2, 60 + (i % 2 * 4) as i32),
                };
                Note {
                    p,
                    on: on as i32,
                    off: off as i32,
                }
            })
            .collect::<Vec<_>>();
        let reference = (0..notes.len())
            .map(|i| {
                if i == 0 || form == 0 && i % 5 == 0 {
                    Some(0)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let references = if complete {
            vec![[vec![Some(0); n], vec![]], [vec![Some(4); n], vec![]]]
        } else {
            vec![[reference, vec![]]]
        };
        TrainingScore {
            notes: [notes, vec![]],
            clock,
            references,
        }
    }

    fn panel() -> Vec<TrainingScore> {
        vec![
            fixture(128, 0, false),
            fixture(128, 1, false),
            fixture(128, 2, false),
            fixture(56, 0, true),
        ]
    }

    fn retained(c: &Cache<'_>) -> usize {
        c.slots.capacity() * std::mem::size_of::<Slot>()
            + c.slots
                .iter()
                .map(|s| match s {
                    Slot::Ready(g) => g.bytes(),
                    _ => 0,
                })
                .sum::<usize>()
    }

    #[test]
    fn cache_objective_gradient_and_budget_parity() {
        let prepared = prepare_scores(&panel()).unwrap();
        let mut cache = Cache::new(&prepared, CACHE_BYTES).unwrap();
        let mut initial = budget(2_000_000);
        objective_cached(&prepared, [[0.; 9]; 4], &mut initial, Some(&mut cache)).unwrap();
        let need = initial.transitions;
        assert!(cache.slots.iter().all(|s| matches!(s, Slot::Ready(_))));
        assert_eq!(retained(&cache), cache.bytes);
        assert!(cache.bytes <= cache.limit);

        let mut rng = 17u32;
        let mut rand = |n: u32| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng % n
        };
        let mut w = [[0.; 9]; 4];
        for _ in 0..12 {
            w = std::array::from_fn(|_| std::array::from_fn(|_| rand(101) as f64 / 10.));
            for cap in [0, 1, 10, 100, 1000, need - 1, need, need + 1, 1_000_000] {
                let mut a = budget(cap);
                let mut b = a;
                let x = objective_cached(&prepared, w, &mut a, None);
                let y = objective_cached(&prepared, w, &mut b, Some(&mut cache));
                assert_eq!(x, y);
                if let (Ok(x), Ok(y)) = (x, y) {
                    assert!(equal_value(&x, &y));
                }
                assert_eq!(counts(a), counts(b));
            }
        }
        let mut had_disabled = false;
        for cap in [0, 1, 128, 512, 1024, 4096, 65536, CACHE_BYTES] {
            let mut a = budget(2_000_000);
            let mut b = a;
            let mut cache = Cache::new(&prepared, cap);
            let x = objective_cached(&prepared, w, &mut a, None).unwrap();
            let y = objective_cached(&prepared, w, &mut b, cache.as_mut()).unwrap();
            assert!(equal_value(&x, &y));
            assert_eq!(counts(a), counts(b));
            if let Some(c) = &cache {
                assert_eq!(retained(c), c.bytes);
                assert!(c.bytes <= cap);
                had_disabled |= c.slots.iter().any(|s| matches!(s, Slot::Disabled));
            }
        }
        assert!(had_disabled);
    }

    #[test]
    fn cache_training_full_outcome_parity() {
        let tiny = [
            fixture(16, 0, false),
            fixture(16, 1, false),
            fixture(16, 2, false),
            fixture(12, 0, true),
        ];
        let check = |a: Result<TrainingOutcome, TrainingError>,
                     b: Result<TrainingOutcome, TrainingError>| {
            assert_eq!(a, b);
            if let (Ok(a), Ok(b)) = (a, b) {
                assert_eq!(
                    [
                        a.initial_objective.to_bits(),
                        a.final_objective.to_bits(),
                        a.quantized_objective.to_bits(),
                        a.projected_residual.to_bits()
                    ],
                    [
                        b.initial_objective.to_bits(),
                        b.final_objective.to_bits(),
                        b.quantized_objective.to_bits(),
                        b.projected_residual.to_bits()
                    ]
                );
            }
        };
        for n in [1, 2, 4] {
            for b in [0, 1, 100, 1000, 10000, 100000, 1000000] {
                for iterations in [1, 3] {
                    let old = train_with_cache_limit(&tiny[..n], b, iterations, 0);
                    for mem in [512, 8192, CACHE_BYTES] {
                        let new = train_with_cache_limit(&tiny[..n], b, iterations, mem);
                        check(old.clone(), new);
                    }
                }
            }
        }
        let panels = panel();
        let old = train_with_cache_limit(&panels, 2_000_000, 8, 0);
        assert!(old.is_ok());
        check(old, train_with_limits(&panels, 2_000_000, 8));
    }

    #[test]
    fn cache_rejects_other_prepared_identity() {
        let mut a = fixture(16, 0, false);
        let first = prepare_scores(&[a.clone()]).unwrap();
        a.notes[0][0].p += 2;
        a.clock.divisions = 960;
        a.references[0][0][0] = Some(4);
        let second = prepare_scores(&[a]).unwrap();
        let mut cache = Cache::new(&first, CACHE_BYTES).unwrap();
        let w = [[0.3; 9]; 4];
        objective_cached(&first, w, &mut budget(1_000_000), Some(&mut cache)).unwrap();
        let stored = cache.bytes;
        let mut a = budget(1_000_000);
        let mut b = a;
        let old = objective_cached(&second, w, &mut a, None).unwrap();
        let mismatched = objective_cached(&second, w, &mut b, Some(&mut cache)).unwrap();
        assert!(equal_value(&old, &mismatched));
        assert_eq!(counts(a), counts(b));
        assert_eq!(cache.bytes, stored);
    }

    #[test]
    fn cache_discards_partial_graphs_and_failed_partition() {
        for (parent, phi) in [
            (usize::MAX, [0; 9]),
            (0, [-1; 9]),
            (0, [i64::from(u16::MAX) + 1; 9]),
        ] {
            let mut r = Record {
                graph: Some(Graph::default()),
                limit: CACHE_BYTES,
            };
            r.edge(parent, 0, phi);
            assert!(r.graph.is_none());
        }
        let mut r = Record {
            graph: Some(Graph::default()),
            limit: 1,
        };
        r.edge(0, 0, [0; 9]);
        assert!(r.graph.is_none());

        let score = TrainingScore {
            notes: [
                vec![
                    Note {
                        p: 21,
                        on: 0,
                        off: 1,
                    },
                    Note {
                        p: 108,
                        on: 0,
                        off: 1,
                    },
                ],
                vec![],
            ],
            clock: Clock {
                divisions: 480,
                ..Default::default()
            },
            references: vec![[vec![Some(0), None], vec![]]],
        };
        let scores = prepare_scores(&[score]).unwrap();
        let mut cache = Cache::new(&scores, CACHE_BYTES).unwrap();
        let w = [[0.; 9]; 4];
        let mut a = budget(1_000_000);
        assert_eq!(
            objective_cached(&scores, w, &mut a, Some(&mut cache)),
            Err(TrainingError::Infeasible)
        );
        assert!(matches!(cache.slots[0], Slot::Disabled));
        assert_eq!(retained(&cache), cache.bytes);
        let mut a = budget(1);
        let mut b = a;
        assert_eq!(
            objective_cached(&scores, w, &mut a, Some(&mut cache)),
            Err(TrainingError::TransitionLimit)
        );
        assert_eq!(
            objective_cached(&scores, w, &mut b, None),
            Err(TrainingError::TransitionLimit)
        );
        assert_eq!(counts(a), counts(b));
    }

    // Optional measurement only; no timing assertion or new CI runner.
    // Compare fresh test processes with BCNO_CRF_CACHE_MODE=old or new.
    #[test]
    #[ignore = "optional synthetic timing profile"]
    fn cache_training_profile() {
        let mode = std::env::var("BCNO_CRF_CACHE_MODE").unwrap_or_else(|_| "new".into());
        let limit = match mode.as_str() {
            "old" => 0,
            "new" => CACHE_BYTES,
            _ => panic!("expected old or new"),
        };
        let panels = panel();
        let start = std::time::Instant::now();
        let outcome = train_with_cache_limit(&panels, 2_000_000, 8, limit).unwrap();
        println!("{mode} duration {:?} outcome {outcome:?}", start.elapsed());
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines().filter(|x| x.starts_with("VmHWM:")) {
                println!("{line}");
            }
        }
    }
}
