//! Opt-in bounded strict-first learned-hand repair.
//!
//! The caller supplies canonicalizable physical attacks, explicit locks/pins,
//! and a trusted decoded hand model. Only explicitly opted-in score/MIDI solving
//! invokes this module; the default path does not. The transition cap counts only geometry
//! and native DP attempts; history/hand inference, validation, allocation,
//! replay and wall/RSS costs are outside it.
mod adapter;
mod candidate_cheap;
mod core;
mod geometry;
mod hand_loss;
mod preflight;

use self::core::{repair, span, Limits, Row, Status};
use super::{hands::Hands, history::Learned};
use super::{Clock, CountedStrictFailure, Features, Plan, SearchFailure};
use crate::Note;
use adapter::{Assignment, Canonical, Score};
pub(crate) use adapter::{Output, Source};
use geometry::ProofNote;
pub(crate) use hand_loss::Loss;

#[derive(Clone, Copy, Debug)]
pub(crate) struct RepairLimits {
    pub(crate) transitions: u64,
    pub(crate) states: usize,
    pub(crate) trace: usize,
    pub(crate) candidates: usize,
    pub(crate) queue: usize,
    pub(crate) indices: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stage {
    Baseline,
    Replay,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Failure {
    InvalidInput,
    DuplicateId,
    PinConflict,
    LockConflict,
    BaselineLockMismatch,
    UnsupportedOverlap,
    Binding,
    Allocation,
    HandModel(String),
    HistoryModel { stage: Stage, error: String },
    NativeLimit { stage: Stage, error: SearchFailure },
    NativeInfeasible { stage: Stage },
    NativeOther { stage: Stage, error: SearchFailure },
    GeometryLimit { feasible_unproven: bool },
    GeometryInfeasible,
    Contradiction,
}

impl From<adapter::Err> for Failure {
    fn from(error: adapter::Err) -> Self {
        match error {
            adapter::Err::Invalid => Self::InvalidInput,
            adapter::Err::DuplicateId => Self::DuplicateId,
            adapter::Err::PinConflict => Self::PinConflict,
            adapter::Err::LockConflict => Self::LockConflict,
            adapter::Err::UnsupportedOverlap => Self::UnsupportedOverlap,
            adapter::Err::Binding => Self::Binding,
            adapter::Err::Allocation => Self::Allocation,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Verified {
    pub(crate) output: Vec<Output>,
    /// Native strict costs (right, left), in the selected model's units.
    pub(crate) native_cost: [i64; 2],
    /// Exact sum of disagreeing raw logit magnitudes, scaled by 2^149.
    pub(crate) hand_loss: Loss,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Old learned hand assignment and its strict fingers were left untouched.
    Preserved(Verified),
    /// Certified minimum repair loss, then lexicographic hand tie-break.
    RepairedOptimal(Verified),
    /// No fingering output; an unproven feasible candidate remains a failure.
    Rejected(Failure),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Usage {
    pub(crate) baseline: u64,
    pub(crate) geometry: u64,
    pub(crate) replay: u64,
    pub(crate) remaining: u64,
    pub(crate) repair_attempted: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Report {
    pub(crate) verdict: Verdict,
    pub(crate) usage: Usage,
}

fn allocated<T>(size: usize) -> Result<Vec<T>, Failure> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|_| Failure::Allocation)?;
    Ok(values)
}

fn valid_options(clock: &Clock, weights: Features, limits: RepairLimits) -> bool {
    (1..=100_000_000).contains(&limits.transitions)
        && (1..=100_000).contains(&limits.states)
        && (1..=1_000_000).contains(&limits.trace)
        && (1..=100_000).contains(&limits.candidates)
        && (1..=100_000).contains(&limits.queue)
        && limits.indices <= 5_000_000
        && clock.divisions > 0
        && clock
            .changes
            .iter()
            .all(|(&t, &b)| t >= 0 && b.is_finite() && b > 0.)
        && clock.override_bpm.is_none_or(|b| b.is_finite() && b > 0.)
        && weights.iter().all(|w| (0..=1000).contains(w))
}

struct Prepared {
    canonical: Canonical,
    input: Vec<Note>,
}

impl Prepared {
    fn new(source: &[Source]) -> Result<Self, Failure> {
        let canonical = adapter::normalize(source)?;
        let mut input = allocated(canonical.attacks().len())?;
        input.extend(canonical.attacks().iter().map(|a| Note {
            p: a.p,
            on: a.on,
            off: a.off,
        }));
        Ok(Self { canonical, input })
    }

    fn score(&self, model: &Hands, clock: &Clock) -> Result<Vec<Score>, Failure> {
        // No detached vector is accepted by the public opt-in entry; both
        // outputs come from the same trusted in-process model invocation.
        let (left, raw) = model
            .assign_with_logits(&self.input, clock)
            .map_err(Failure::HandModel)?;
        if left.len() != self.input.len() || raw.len() != self.input.len() {
            return Err(Failure::Binding);
        }
        if raw.iter().any(|[v]| !v.is_finite()) {
            return Err(Failure::HandModel("nonfinite hand logit".into()));
        }
        let mut scores = allocated(self.input.len())?;
        scores.extend(self.canonical.attacks().iter().zip(raw).zip(left).map(
            |((&attack, [logit]), baseline)| Score {
                attack,
                logit,
                baseline,
            },
        ));
        if scores
            .iter()
            .any(|s| s.attack.lock.is_some_and(|h| h != s.baseline))
        {
            return Err(Failure::BaselineLockMismatch);
        }
        self.canonical.bind(&scores)?;
        Ok(scores)
    }
}

struct Part {
    order: Vec<usize>,
    notes: Vec<Note>,
    pins: Vec<Option<usize>>,
}

fn parts(c: &Canonical, hands: &[bool]) -> Result<[Part; 2], Failure> {
    if hands.len() != c.attacks().len() {
        return Err(Failure::Binding);
    }

    let left = hands.iter().filter(|&&h| h).count();
    let make = |n| -> Result<Part, Failure> {
        Ok(Part {
            order: allocated(n)?,
            notes: allocated(n)?,
            pins: allocated(n)?,
        })
    };
    let mut parts = [make(hands.len() - left)?, make(left)?];
    for (i, &left) in hands.iter().enumerate() {
        let attack = c.attacks()[i];
        if attack.lock.is_some_and(|h| h != left) {
            return Err(Failure::Binding);
        }
        parts[left as usize].order.push(i);
    }
    for (left, part) in parts.iter_mut().enumerate() {
        let pitch = |p| if left == 1 { 124 - p } else { p };
        part.order.sort_unstable_by_key(|&i| {
            let a = c.attacks()[i];
            (a.on, pitch(a.p))
        });
        for &i in &part.order {
            let a = c.attacks()[i];
            part.notes.push(Note {
                p: pitch(a.p),
                on: a.on,
                off: a.off,
            });
            part.pins.push(a.pin.map(usize::from));
        }
    }
    Ok(parts)
}

fn native_failure(error: CountedStrictFailure, stage: Stage) -> Failure {
    match error {
        CountedStrictFailure::InvalidInput => Failure::Contradiction,
        CountedStrictFailure::History(error) => Failure::HistoryModel { stage, error },
        CountedStrictFailure::Search(error) => match error {
            SearchFailure::TransitionLimit { .. }
            | SearchFailure::StateLimit { .. }
            | SearchFailure::TraceLimit { .. } => Failure::NativeLimit { stage, error },
            SearchFailure::NoFeasibleState {
                truncated: false, ..
            } => Failure::NativeInfeasible { stage },
            _ => Failure::NativeOther { stage, error },
        },
    }
}

fn exact_loss(scores: &[Score], hands: &[bool]) -> Result<Loss, Failure> {
    if scores.len() != hands.len() {
        return Err(Failure::Binding);
    }
    scores
        .iter()
        .zip(hands)
        .try_fold(Loss::ZERO, |loss, (s, &h)| {
            if h == (s.logit > 0.) {
                return Ok(loss);
            }
            let term = Loss::from_f32(s.logit).ok_or(Failure::Binding)?;
            loss.checked_add(term).ok_or(Failure::Contradiction)
        })
}

#[allow(clippy::too_many_arguments)]
fn verify(
    prepared: &Prepared,
    scores: &[Score],
    hands: &[bool],
    clock: &Clock,
    weights: Features,
    history: Option<&Learned>,
    limits: RepairLimits,
    remaining: &mut usize,
    stage: Stage,
) -> Result<Verified, Failure> {
    let parts = parts(&prepared.canonical, hands)?;
    let mut assignments = allocated(hands.len())?;
    assignments.resize(hands.len(), None);
    let mut native_cost = [0; 2];
    for h in 0..2 {
        let part = &parts[h];
        // Always evaluate against this assignment's own *and opposite* notes.
        let Plan {
            path,
            total_cost,
            relaxed,
            ..
        } = super::solve_counted_history_strict(
            &part.notes,
            &part.pins,
            clock,
            weights,
            history.map(|m| (m, &parts[1 - h].notes[..])),
            remaining,
            super::StateCaps {
                states: limits.states,
                trace: limits.trace,
            },
        )
        .map_err(|e| native_failure(e, stage))?;
        if !relaxed.is_empty() || path.len() != part.order.len() {
            return Err(Failure::Contradiction);
        }
        native_cost[h] = total_cost;
        for (&i, f) in part.order.iter().zip(path) {
            let finger = u8::try_from(f).map_err(|_| Failure::Contradiction)?;
            if assignments[i]
                .replace(Assignment {
                    attack: prepared.canonical.attacks()[i],
                    hand: h == 1,
                    finger,
                })
                .is_some()
            {
                return Err(Failure::Binding);
            }
        }
    }
    let mut ordered = allocated(assignments.len())?;
    for a in assignments {
        ordered.push(a.ok_or(Failure::Binding)?);
    }
    let output = prepared.canonical.scatter(hands, &ordered)?;
    Ok(Verified {
        output,
        native_cost,
        hand_loss: exact_loss(scores, hands)?,
    })
}

fn solve_inner(
    source: &[Source],
    hand_model: &Hands,
    history: Option<&Learned>,
    clock: &Clock,
    weights: Features,
    limits: RepairLimits,
    usage: &mut Usage,
) -> Result<Verdict, Failure> {
    if !valid_options(clock, weights, limits) {
        return Err(Failure::InvalidInput);
    }
    let prepared = Prepared::new(source)?;
    let scores = prepared.score(hand_model, clock)?;
    let mut initial = allocated(scores.len())?;
    initial.extend(scores.iter().map(|s| s.baseline));
    let mut rows = allocated(scores.len())?;
    rows.extend(scores.iter().map(|s| Row {
        on: s.attack.on,
        off: s.attack.off,
        p: s.attack.p,
        pin: s.attack.pin,
        lock: s.attack.lock,
        logit: s.logit,
        baseline: s.baseline,
    }));

    let mut remaining = limits.transitions as usize;
    let baseline = verify(
        &prepared,
        &scores,
        &initial,
        clock,
        weights,
        history,
        limits,
        &mut remaining,
        Stage::Baseline,
    );
    usage.baseline = limits.transitions - remaining as u64;
    usage.remaining = remaining as u64;
    match baseline {
        Ok(v) => return Ok(Verdict::Preserved(v)),
        Err(Failure::NativeInfeasible {
            stage: Stage::Baseline,
        }) => {}
        Err(e) => return Err(e),
    }
    if usage.remaining == 0 {
        return Err(Failure::GeometryLimit {
            feasible_unproven: false,
        });
    }

    usage.repair_attempted = true;
    let candidate = repair(
        &rows,
        Limits {
            transitions: usage.remaining,
            states: limits.states,
            candidates: limits.candidates,
            queue: limits.queue,
            indices: limits.indices,
        },
    );
    usage.geometry = candidate.used;
    usage.remaining -= candidate.used;
    match candidate.status {
        Status::Optimal => {}
        Status::Infeasible => return Err(Failure::GeometryInfeasible),
        Status::Limit => {
            return Err(Failure::GeometryLimit {
                feasible_unproven: false,
            })
        }
        Status::FeasibleUnproven => {
            return Err(Failure::GeometryLimit {
                feasible_unproven: true,
            })
        }
        Status::Allocation => return Err(Failure::Allocation),
        _ => return Err(Failure::Contradiction),
    }

    let (loss, hands) = candidate.best.ok_or(Failure::Contradiction)?;
    let mut remaining = usage.remaining as usize;
    let verified = verify(
        &prepared,
        &scores,
        &hands,
        clock,
        weights,
        history,
        limits,
        &mut remaining,
        Stage::Replay,
    );
    usage.replay = usage.remaining - remaining as u64;
    usage.remaining = remaining as u64;
    let verified = match verified {
        Err(Failure::NativeInfeasible {
            stage: Stage::Replay,
        }) => return Err(Failure::Contradiction),
        other => other?,
    };
    if verified.hand_loss != loss {
        return Err(Failure::Contradiction);
    }
    Ok(Verdict::RepairedOptimal(verified))
}

/// Explicit opt-in API. The default score and MIDI paths do not call
/// it. Source ids are returned in their original order; same-pitch
/// simultaneous attacks may coalesce, but different-onset same-pitch overlap
/// and conflicting pins/locks are refused, never silently repaired.
/// An independently valid explicit lock cannot be overridden to rescue a
/// different legacy assignment. Unproven or partly verified output is refused.
pub(crate) fn solve(
    source: &[Source],
    hand_model: &Hands,
    history: Option<&Learned>,
    clock: &Clock,
    weights: Features,
    limits: RepairLimits,
) -> Report {
    let mut usage = Usage {
        baseline: 0,
        geometry: 0,
        replay: 0,
        remaining: limits.transitions,
        repair_attempted: false,
    };
    let verdict = solve_inner(
        source, hand_model, history, clock, weights, limits, &mut usage,
    )
    .unwrap_or_else(Verdict::Rejected);
    debug_assert_eq!(
        usage.baseline + usage.geometry + usage.replay + usage.remaining,
        limits.transitions
    );
    Report { verdict, usage }
}

#[cfg(test)]
mod tests;
