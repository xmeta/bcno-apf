//! Research-only necessary-condition screen; no global feasibility claim.
use super::{span, Row};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Capacity,
    LockedCapacity,
    LocalNoAssignment,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Obstruction {
    pub(super) kind: Kind,
    pub(super) tick: i32,
    pub(super) ids: [usize; 11],
    pub(super) len: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Status {
    Obstruction(Obstruction),
    NoObstruction,
    Unknown,
}
#[derive(Debug)]
pub(super) struct Screen {
    pub(super) status: Status,
    pub(super) tried: u64,
    pub(super) snapshots: u64,
}
fn cert(kind: Kind, tick: i32, a: &[usize]) -> Status {
    let mut ids = [usize::MAX; 11];
    ids[..a.len()].copy_from_slice(a);
    Status::Obstruction(Obstruction {
        kind,
        tick,
        ids,
        len: a.len(),
    })
}
// Caller has fully validated positive, ordered, unique normalized physical attacks.
// Release-only events cannot add a constraint; examine each new onset after releases.
fn walk(rows: &[Row], mut visit: impl FnMut(i32, &[usize]) -> Option<Status>) -> Option<Status> {
    let mut active = [usize::MAX; 11];
    let mut n = 0;
    let mut start = 0;
    while start < rows.len() {
        let tick = rows[start].on;
        let end = start + rows[start..].partition_point(|r| r.on == tick);
        let mut k = 0;
        for j in 0..n {
            let id = active[j];
            if rows[id].off > tick {
                active[k] = id;
                k += 1;
            }
        }
        n = k;
        for i in start..end {
            active[n] = i;
            n += 1;
            if n == 11 {
                return Some(cert(Kind::Capacity, tick, &active));
            }
        }
        if let Some(x) = visit(tick, &active[..n]) {
            return Some(x);
        }
        start = end;
    }
    None
}
fn local(rows: &[Row], active: &[usize], budget: &mut u64) -> Option<bool> {
    fn search(
        rows: &[Row],
        active: &[usize],
        at: usize,
        slots: &mut [[Option<usize>; 5]; 2],
        budget: &mut u64,
    ) -> Option<bool> {
        if at == active.len() {
            return Some(true);
        }
        let idx = active[at];
        let r = rows[idx];
        for hand in [false, true] {
            if r.lock.is_some_and(|h| h != hand) {
                continue;
            }
            let s = hand as usize;
            for f in 0..5 {
                if r.pin.is_some_and(|p| usize::from(p) != f) {
                    continue;
                }
                if *budget == 0 {
                    return None;
                }
                *budget -= 1;
                if slots[s][f].is_some() {
                    continue;
                }
                if !slots[s].iter().enumerate().all(|(g, k)| {
                    let Some(k) = *k else {
                        return true;
                    };
                    let d = (r.p - rows[k].p) * if hand { -1 } else { 1 };
                    let (i, j, delta) = if g < f { (g, f, d) } else { (f, g, -d) };
                    delta > 0 && span(i, j, delta)
                }) {
                    continue;
                }
                slots[s][f] = Some(idx);
                let r = search(rows, active, at + 1, slots, budget);
                slots[s][f] = None;
                match r {
                    Some(true) => return Some(true),
                    None => return None,
                    Some(false) => {}
                }
            }
        }
        Some(false)
    }
    let mut sorted = [0; 10];
    sorted[..active.len()].copy_from_slice(active);
    // Pins/locks first, then pitch/id, without changing the complete search.
    sorted[..active.len()].sort_unstable_by_key(|&i| {
        (
            !rows[i].lock.is_some(),
            !rows[i].pin.is_some(),
            rows[i].p,
            i,
        )
    });
    search(
        rows,
        &sorted[..active.len()],
        0,
        &mut [[None; 5]; 2],
        budget,
    )
}
pub(super) fn screen(rows: &[Row], allowance: u64) -> Screen {
    let mut snapshots = 0;
    // Cheap global/locked active-count certificates, even when local search
    // gets no allowance. No DFS trials charged; scanning cost separate.
    let cheap = walk(rows, |tick, active| {
        snapshots += 1;
        for h in [false, true] {
            let mut ids = [usize::MAX; 6];
            let mut n = 0;
            for &i in active {
                if rows[i].lock == Some(h) {
                    ids[n] = i;
                    n += 1;
                    if n == 6 {
                        return Some(cert(Kind::LockedCapacity, tick, &ids));
                    }
                }
            }
        }
        None
    });
    if let Some(status) = cheap {
        return Screen {
            status,
            tried: 0,
            snapshots,
        };
    }
    if allowance == 0 {
        return Screen {
            status: if rows.is_empty() {
                Status::NoObstruction
            } else {
                Status::Unknown
            },
            tried: 0,
            snapshots,
        };
    }
    let mut remaining = allowance;
    let answer = walk(rows, |tick, active| {
        snapshots += 1;
        match local(rows, active, &mut remaining) {
            Some(true) => None,
            Some(false) => Some(cert(Kind::LocalNoAssignment, tick, active)),
            None => Some(Status::Unknown),
        }
    })
    .unwrap_or(Status::NoObstruction);
    Screen {
        status: answer,
        tried: allowance - remaining,
        snapshots,
    }
}
