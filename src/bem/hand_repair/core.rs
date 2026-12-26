use super::geometry::{geometry, Decision, ProofNote, TransitionBudget};
use super::{candidate_cheap, hand_loss::Loss, preflight};
use std::{cmp::Reverse, collections::BinaryHeap};

#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub(super) on: i32,
    pub(super) off: i32,
    pub(super) p: i32,
    pub(super) logit: f32,
    pub(super) baseline: bool,
    pub(super) pin: Option<u8>,
    pub(super) lock: Option<bool>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    pub(super) states: usize,
    pub(super) transitions: u64,
    pub(super) candidates: usize,
    pub(super) queue: usize,
    pub(super) indices: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Status {
    Preserved,
    Optimal,
    FeasibleUnproven,
    Infeasible,
    Limit,
    Invalid,
    Allocation,
}
#[derive(Debug)]
pub(super) struct Report {
    pub(super) status: Status,
    pub(super) best: Option<(Loss, Vec<bool>)>,
    pub(super) used: u64,
    pub(super) attempts: usize,
    pub(super) state_peak: usize,
    pub(super) queue_peak: usize,
    pub(super) index_peak: usize,
    pub(super) screen_trials: u64,
    pub(super) screen_snapshots: u64,
    pub(super) obstruction: Option<preflight::Obstruction>,
    pub(super) candidate_work: candidate_cheap::Work,
}
pub(super) fn validate(rows: &[Row], lim: Limits) -> bool {
    if rows.len() > 100_000
        || lim.states == 0
        || lim.states > 100_000
        || lim.transitions == 0
        || lim.transitions > 100_000_000
        || lim.candidates == 0
        || lim.candidates > 100_000
        || lim.queue == 0
        || lim.queue > 100_000
        || lim.indices > 5_000_000
    {
        return false;
    }
    let mut ends = [-1; 88];
    let mut last = None;
    for r in rows {
        if r.on < 0
            || r.off <= r.on
            || !(21..=108).contains(&r.p)
            || !r.logit.is_finite()
            || r.pin.is_some_and(|f| f >= 5)
            || r.lock.is_some_and(|h| h != r.baseline)
            || last.is_some_and(|k| k > (r.on, r.p))
        {
            return false;
        }
        let i = (r.p - 21) as usize;
        if ends[i] > r.on {
            return false;
        }
        ends[i] = r.off;
        last = Some((r.on, r.p));
    }
    true
}
pub(super) fn span(i: usize, j: usize, d: i32) -> bool {
    const MAX: [[i32; 5]; 5] = [
        [0, 10, 12, 14, 15],
        [10, 0, 5, 7, 10],
        [12, 5, 0, 4, 7],
        [14, 7, 4, 0, 5],
        [15, 10, 7, 5, 0],
    ];
    d >= if (i, j) == (1, 4) { 2 } else { 1 } && d <= MAX[i][j]
}
pub(super) fn check(
    rows: &[Row],
    hands: &[bool],
    buf: &mut [Vec<ProofNote>; 2],
    lim: Limits,
    budget: &mut TransitionBudget,
    peak: &mut usize,
    work: Option<&mut candidate_cheap::Work>,
) -> Decision {
    for v in buf.iter_mut() {
        v.clear();
    }
    for (r, &left) in rows.iter().zip(hands) {
        buf[left as usize].push(ProofNote {
            on: r.on,
            off: r.off,
            p: if left { 124 - r.p } else { r.p },
            pin: r.pin,
        });
    }
    buf[1].sort_unstable_by_key(|r| (r.on, r.p));
    if let Some(work) = work {
        if buf.iter().any(|v| candidate_cheap::impossible(v, work)) {
            return Decision::Infeasible;
        }
    }
    for v in buf.iter() {
        let r = geometry(v, lim.states, budget, span);
        *peak = (*peak).max(r.peak_states);
        if r.decision != Decision::Feasible {
            return r.decision;
        }
    }
    Decision::Feasible
}
pub(super) fn repair(rows: &[Row], lim: Limits) -> Report {
    repair_impl(rows, lim, None, false)
}
#[cfg(not(test))]
pub(super) fn repair_screened(rows: &[Row], lim: Limits, local: bool) -> Report {
    repair_impl(rows, lim, Some(local), false)
}
#[cfg(not(test))]
pub(super) fn repair_cheap(rows: &[Row], lim: Limits) -> Report {
    repair_impl(rows, lim, None, true)
}
pub(super) fn repair_impl(
    rows: &[Row],
    lim: Limits,
    screened: Option<bool>,
    cheap: bool,
) -> Report {
    let mut out = Report {
        status: Status::Invalid,
        best: None,
        used: 0,
        attempts: 0,
        state_peak: 0,
        queue_peak: 0,
        index_peak: 0,
        screen_trials: 0,
        screen_snapshots: 0,
        obstruction: None,
        candidate_work: candidate_cheap::Work::default(),
    };
    if !validate(rows, lim) {
        return out;
    }
    let mut budget = TransitionBudget {
        remaining: lim.transitions,
    };
    let mut buf = [Vec::new(), Vec::new()];
    let mut hands = Vec::new();
    let mut sorted = Vec::new();
    let mut raw = Vec::new();
    let mut heap: BinaryHeap<Reverse<(Loss, Vec<usize>)>> = BinaryHeap::new();
    if buf
        .iter_mut()
        .any(|v| v.try_reserve_exact(rows.len()).is_err())
        || hands.try_reserve_exact(rows.len()).is_err()
        || raw.try_reserve_exact(rows.len()).is_err()
        || sorted.try_reserve_exact(rows.len()).is_err()
        || heap.try_reserve_exact(lim.queue).is_err()
    {
        out.status = Status::Allocation;
        return out;
    }
    let mut forced_loss = Loss::ZERO;
    for (i, r) in rows.iter().enumerate() {
        let preferred = r.logit > 0.0;
        let magnitude = Loss::from_f32(r.logit).unwrap();
        raw.push(r.lock.unwrap_or(preferred));
        hands.push(r.baseline);
        if let Some(locked) = r.lock {
            if locked != preferred {
                forced_loss = forced_loss.checked_add(magnitude).unwrap();
            }
        } else {
            sorted.push((magnitude, i));
        }
    }
    let loss = rows
        .iter()
        .zip(&hands)
        .try_fold(Loss::ZERO, |sum, (r, h)| {
            if *h == (r.logit > 0.0) {
                Some(sum)
            } else {
                sum.checked_add(Loss::from_f32(r.logit).unwrap())
            }
        })
        .unwrap();
    out.attempts = 1;
    let first = check(
        rows,
        &hands,
        &mut buf,
        lim,
        &mut budget,
        &mut out.state_peak,
        None,
    );
    out.used = lim.transitions - budget.remaining;
    match first {
        Decision::Feasible => {
            out.status = Status::Preserved;
            out.best = Some((loss, hands));
            return out;
        }
        Decision::Infeasible => {}
        Decision::InvalidInput => return out,
        Decision::Allocation => {
            out.status = Status::Allocation;
            return out;
        }
        _ => {
            out.status = Status::Limit;
            return out;
        }
    }
    if let Some(local) = screened {
        let screen = preflight::screen(
            rows,
            if local {
                (budget.remaining / 20).min(2000)
            } else {
                0
            },
        );
        budget.remaining -= screen.tried;
        out.used = lim.transitions - budget.remaining;
        out.screen_trials = screen.tried;
        out.screen_snapshots = screen.snapshots;
        if let preflight::Status::Obstruction(c) = screen.status {
            out.obstruction = Some(c);
            out.status = Status::Infeasible;
            return out;
        }
    }
    sorted.sort_unstable();
    heap.push(Reverse((forced_loss, Vec::new())));
    out.queue_peak = 1;
    let mut live_indices = 0usize;
    let mut unresolved = false;
    let mut blocked = false;
    while budget.remaining > 0 && out.attempts < lim.candidates {
        let Some(Reverse((cost, subset))) = heap.pop() else {
            break;
        };
        live_indices -= subset.len();
        if out.best.as_ref().is_some_and(|x| cost > x.0) {
            break;
        }
        hands.copy_from_slice(&raw);
        for &k in &subset {
            hands[sorted[k].1] ^= true;
        }
        out.attempts += 1;
        match check(
            rows,
            &hands,
            &mut buf,
            lim,
            &mut budget,
            &mut out.state_peak,
            if cheap {
                Some(&mut out.candidate_work)
            } else {
                None
            },
        ) {
            Decision::Feasible => {
                if out
                    .best
                    .as_ref()
                    .is_none_or(|x| cost < x.0 || (cost == x.0 && hands < x.1))
                {
                    let mut winner = Vec::new();
                    if winner.try_reserve_exact(hands.len()).is_err() {
                        out.status = Status::Allocation;
                        out.used = lim.transitions - budget.remaining;
                        return out;
                    }
                    winner.extend_from_slice(&hands);
                    out.best = Some((cost, winner));
                }
            }
            Decision::Infeasible => {}
            Decision::StateLimit | Decision::TransitionLimit => unresolved = true,
            Decision::Allocation => {
                out.status = Status::Allocation;
                out.used = lim.transitions - budget.remaining;
                return out;
            }
            Decision::InvalidInput => {
                out.status = Status::Invalid;
                out.used = lim.transitions - budget.remaining;
                return out;
            }
        }
        let next = subset.last().map_or(0, |x| x + 1);
        if next < sorted.len() {
            let count = if subset.is_empty() { 1 } else { 2 };
            let added = subset.len() + 1 + if count == 2 { subset.len() } else { 0 };
            if heap.len() + count > lim.queue || live_indices + added > lim.indices {
                blocked = true;
                break;
            }
            let mut a = Vec::new();
            let mut b = Vec::new();
            if a.try_reserve_exact(subset.len() + 1).is_err()
                || (count == 2 && b.try_reserve_exact(subset.len()).is_err())
            {
                out.status = Status::Allocation;
                out.used = lim.transitions - budget.remaining;
                return out;
            }
            a.extend_from_slice(&subset);
            a.push(next);
            heap.push(Reverse((cost.checked_add(sorted[next].0).unwrap(), a)));
            if count == 2 {
                b.extend_from_slice(&subset[..subset.len() - 1]);
                b.push(next);
                let c = cost
                    .checked_sub(sorted[next - 1].0)
                    .unwrap()
                    .checked_add(sorted[next].0)
                    .unwrap();
                heap.push(Reverse((c, b)));
            }
            live_indices += added;
            out.queue_peak = out.queue_peak.max(heap.len());
            out.index_peak = out.index_peak.max(live_indices);
        }
    }
    let relevant = heap
        .peek()
        .is_some_and(|r| out.best.as_ref().is_none_or(|x| (r.0).0 <= x.0));
    out.used = lim.transitions - budget.remaining;
    out.status = match (out.best.is_some(), unresolved || blocked || relevant) {
        (true, true) => Status::FeasibleUnproven,
        (true, false) => Status::Optimal,
        (false, true) => Status::Limit,
        (false, false) => Status::Infeasible,
    };
    out
}
