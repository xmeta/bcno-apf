//! Cheap necessary single-hand contradiction checks. No feasibility assertion.
use super::{span, ProofNote};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Work {
    pub(super) rows: u64,
    pub(super) pairs: u64,
    pub(super) finger_pairs: u64,
    pub(super) rejected: u64,
}
fn compatible(a: ProofNote, b: ProofNote, f: usize, g: usize) -> bool {
    let d = b.p - a.p;
    if d == 0 || f == g || d.signum() != (g as i32 - f as i32).signum() {
        return false;
    }
    span(f.min(g), f.max(g), d.abs())
}
fn possible_pair(a: ProofNote, b: ProofNote, work: &mut Work) -> bool {
    if (a.p - b.p).abs() > 15 || a.p == b.p {
        return false;
    }
    match (a.pin, b.pin) {
        (None, None) => true,
        (Some(f), Some(g)) => {
            work.finger_pairs += 1;
            compatible(a, b, f as usize, g as usize)
        }
        (Some(f), None) => (0..5).any(|g| {
            work.finger_pairs += 1;
            compatible(a, b, f as usize, g)
        }),
        (None, Some(g)) => (0..5).any(|f| {
            work.finger_pairs += 1;
            compatible(a, b, f, g as usize)
        }),
    }
}
/// Validated sorted one-hand normalized attacks only. A positive result proves
/// one local contradiction; false says nothing about global finger feasibility.
pub(super) fn impossible(notes: &[ProofNote], work: &mut Work) -> bool {
    let mut active = [usize::MAX; 5];
    let mut len = 0;
    for (i, &n) in notes.iter().enumerate() {
        work.rows += 1;
        let mut next = 0;
        for j in 0..len {
            let k = active[j];
            if notes[k].off > n.on {
                active[next] = k;
                next += 1;
            }
        }
        len = next;
        if len == 5 {
            work.rejected += 1;
            return true;
        }
        for &k in &active[..len] {
            work.pairs += 1;
            if !possible_pair(notes[k], n, work) {
                work.rejected += 1;
                return true;
            }
        }
        active[len] = i;
        len += 1;
    }
    false
}
