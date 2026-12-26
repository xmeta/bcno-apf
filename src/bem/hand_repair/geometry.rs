//! Exact feasibility of one normalized fixed hand.
//! No movement/history objective, witness, output, or CLI.
const EMPTY: u32 = u32::MAX;
const MAX_NOTES: usize = 100_000;
type Held = [u32; 5];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProofNote {
    pub(crate) on: i32,
    pub(crate) off: i32,
    // Caller has reflected left-hand pitch; true MIDI validation is external.
    pub(crate) p: i32,
    pub(crate) pin: Option<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Feasible,
    Infeasible,
    InvalidInput,
    TransitionLimit,
    StateLimit,
    Allocation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Report {
    pub(crate) decision: Decision,
    pub(crate) attempted: u64,
    pub(crate) peak_states: usize,
}

pub(crate) struct TransitionBudget {
    pub(crate) remaining: u64,
}

fn valid(notes: &[ProofNote]) -> bool {
    if notes.len() > MAX_NOTES {
        return false;
    }
    let mut ends = [-1; 93];
    let mut previous = None;
    for note in notes {
        if note.on < 0
            || note.off <= note.on
            || !(16..=108).contains(&note.p)
            || note.pin.is_some_and(|f| f >= 5)
            || previous.is_some_and(|key| key > (note.on, note.p))
        {
            return false;
        }
        let key = (note.p - 16) as usize;
        // The adapter must normalize/reject physically duplicated keys.
        if ends[key] > note.on {
            return false;
        }
        ends[key] = note.off;
        previous = Some((note.on, note.p));
    }
    true
}

/// One fixed hand at a time. pair_ok(i,j,d) is the existing positive
/// practical span predicate: in production use super::span(i,j,d).is_some().
/// A separate caller enforces source normalization, true MIDI range,
/// cross-hand physical duplication policy, and final native strict replay.
/// Counts are logical search counts, not whole-process memory/time limits.
pub(crate) fn geometry(
    notes: &[ProofNote],
    state_cap: usize,
    budget: &mut TransitionBudget,
    pair_ok: impl Fn(usize, usize, i32) -> bool,
) -> Report {
    let start = budget.remaining;
    let finish = |decision, remaining, peak_states| Report {
        decision,
        attempted: start - remaining,
        peak_states,
    };
    if state_cap == 0 || !valid(notes) {
        return finish(Decision::InvalidInput, budget.remaining, 0);
    }
    if notes.is_empty() {
        return finish(Decision::Feasible, budget.remaining, 1);
    }
    if budget.remaining == 0 {
        return finish(Decision::TransitionLimit, budget.remaining, 1);
    }
    // Sorted distinct frontiers ensure deterministic cutoff order. Reserve
    // both bounded logical buffers up front; allocator byte overhead is not
    // asserted. Vec insertion is O(states), so performance needs measurement.
    let mut layer: Vec<Held> = Vec::new();
    let mut next: Vec<Held> = Vec::new();
    if layer.try_reserve_exact(state_cap).is_err() || next.try_reserve_exact(state_cap).is_err() {
        return finish(Decision::Allocation, budget.remaining, 0);
    }
    layer.push([EMPTY; 5]);
    let mut peak = 1;
    for (i, note) in notes.iter().enumerate() {
        next.clear();
        for held in &layer {
            for f in 0..5 {
                if note.pin.is_some_and(|p| usize::from(p) != f) {
                    continue;
                }
                if budget.remaining == 0 {
                    return finish(Decision::TransitionLimit, budget.remaining, peak);
                }
                budget.remaining -= 1;
                if held[f] != EMPTY {
                    continue;
                }
                let permitted = held.iter().enumerate().all(|(g, &id)| {
                    if id == EMPTY {
                        return true;
                    }
                    let old = notes[id as usize].p;
                    let (lo, hi, d) = if g < f {
                        (g, f, note.p - old)
                    } else {
                        (f, g, old - note.p)
                    };
                    d > 0 && pair_ok(lo, hi, d)
                });
                if !permitted {
                    continue;
                }
                // Existential decision: the first legal complete path proves
                // feasibility without enumerating all final states.
                if i + 1 == notes.len() {
                    return finish(Decision::Feasible, budget.remaining, peak);
                }
                let mut state = *held;
                state[f] = i as u32; // MAX_NOTES fits and is below EMPTY.
                for id in &mut state {
                    if *id != EMPTY && notes[*id as usize].off <= notes[i + 1].on {
                        *id = EMPTY;
                    }
                }
                if let Err(at) = next.binary_search(&state) {
                    // Do not insert a cap+1 state. Duplicate states consume no slot.
                    if next.len() == state_cap {
                        return finish(Decision::StateLimit, budget.remaining, peak);
                    }
                    next.insert(at, state);
                    peak = peak.max(next.len());
                }
            }
        }
        if next.is_empty() {
            return finish(Decision::Infeasible, budget.remaining, peak);
        }
        std::mem::swap(&mut layer, &mut next);
    }
    // Nonempty inputs prove feasibility or return a limit/contradiction above.
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(i: usize, j: usize, d: i32) -> bool {
        const LIMITS: [[i32; 5]; 5] = [
            [0, 10, 12, 14, 15],
            [10, 0, 5, 7, 10],
            [12, 5, 0, 4, 7],
            [14, 7, 4, 0, 5],
            [15, 10, 7, 5, 0],
        ];
        d >= (if (i, j) == (1, 4) { 2 } else { 1 }) && d <= LIMITS[i][j]
    }

    fn n(on: i32, off: i32, p: i32, pin: Option<u8>) -> ProofNote {
        ProofNote { on, off, p, pin }
    }

    #[test]
    fn pinned_hold_touch_and_duplicate() {
        let mut budget = TransitionBudget { remaining: 20 };
        assert_eq!(
            geometry(&[], 1, &mut budget, span).decision,
            Decision::Feasible
        );
        let hold = [n(0, 2, 60, Some(0)), n(1, 3, 64, Some(0))];
        assert_eq!(
            geometry(&hold, 5, &mut budget, span).decision,
            Decision::Infeasible
        );
        let touch = [n(0, 1, 60, Some(0)), n(1, 2, 60, Some(0))];
        assert_eq!(
            geometry(&touch, 1, &mut budget, span).decision,
            Decision::Feasible
        );
        let duplicate = [n(0, 2, 60, None), n(1, 3, 60, None)];
        let left = budget.remaining;
        assert_eq!(
            geometry(&duplicate, 5, &mut budget, span).decision,
            Decision::InvalidInput
        );
        assert_eq!(budget.remaining, left);
    }

    #[test]
    fn strict_caps_and_final_witness() {
        let rows = [n(0, 2, 60, None), n(1, 3, 64, None)];
        let mut budget = TransitionBudget { remaining: 20 };
        assert_eq!(
            geometry(&rows, 1, &mut budget, span),
            Report {
                decision: Decision::StateLimit,
                attempted: 2,
                peak_states: 1,
            }
        );
        let mut budget = TransitionBudget { remaining: 1 };
        assert_eq!(
            geometry(&rows, 20, &mut budget, span),
            Report {
                decision: Decision::TransitionLimit,
                attempted: 1,
                peak_states: 1,
            }
        );
        let mut budget = TransitionBudget { remaining: 1 };
        assert_eq!(
            geometry(&[n(0, 1, 60, None)], 1, &mut budget, span),
            Report {
                decision: Decision::Feasible,
                attempted: 1,
                peak_states: 1,
            }
        );
        assert_eq!(budget.remaining, 0);
    }
}
